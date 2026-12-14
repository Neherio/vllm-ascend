# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Lightweight Triton kernels for Ascend A5 (950DT) small-batch decode MoE
# (N = M * top_k <= 512) with MXFP8 activations:
#   1. `fast_moe_init_routing_mxfp8`: replaces `npu_moe_init_routing_v2`
#      (~17-19 us -> ~4.4-7.9 us gather+sort, 100% bit-exact).
#   2. `pack_mxfp8_topk` + `unpack_gather_sort_mxfp8`: enables pre-AllGather
#      `bf16_mega_gate` + MXFP8 quantization + single packed BF16-view DP
#      AllGather (-54% collective payload, eliminates 2nd AllGather, ConcatD,
#      Slicex2, MoeGatingTopKHash, post-AG DynamicMxQuant, and Unpermute Cast).

from __future__ import annotations

import os
from typing import Any

import torch
import torch_npu
import triton
import triton.language as tl

_DISABLE_FAST_INIT_ROUTING = os.environ.get("VLLM_ASCEND_DISABLE_FAST_INIT_ROUTING", "0") == "1"
_DISABLE_PACKED_MXFP8_ALLGATHER = os.environ.get("VLLM_ASCEND_DISABLE_PACKED_MXFP8_ALLGATHER", "0") == "1"
_DISABLE_FAST_UNPERMUTE = os.environ.get("VLLM_ASCEND_DISABLE_FAST_UNPERMUTE", "0") == "1"
_DSV41_MODEL_CACHE: tuple[int, bool] | None = None
_DSV41_MODEL_FLAG: bool = False


def register_dsv41_model_from_current_config() -> bool:
    """Resolve and cache whether the active model is DeepSeek-V4.1.

    vLLM only binds ``get_current_vllm_config()`` inside ``set_current_vllm_config``
    (model construction / unit tests), not during forward or CUDA graph capture.
    Calling this in ``AscendMoERunner.__init__`` / ``TokenDispatcherWithAllGather.__init__``
    captures the flag once for the worker process while preserving per-config
    isolation when ``set_current_vllm_config`` is active.
    """
    global _DSV41_MODEL_CACHE, _DSV41_MODEL_FLAG
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        vllm_config = None
    if vllm_config is None:
        return _DSV41_MODEL_FLAG
    cfg_id = id(vllm_config)
    cached = _DSV41_MODEL_CACHE
    if cached is not None and cached[0] == cfg_id:
        _DSV41_MODEL_FLAG = cached[1]
        return cached[1]
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None) if model_config is not None else None
    if hf_config is None:
        result = False
    else:
        from vllm_ascend.utils import is_deepseek_v41

        result = bool(is_deepseek_v41(hf_config))
    _DSV41_MODEL_CACHE = (cfg_id, result)
    _DSV41_MODEL_FLAG = result
    return result


def is_dsv41_model() -> bool:
    """Return True only when the active vLLM model is DeepSeek-V4.1 (O(1) cached)."""
    return register_dsv41_model_from_current_config()
_MAX_FAST_PAIRS = 512
_NUM_PROGS = 48


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


def _packed_row_layout(hidden_dim: int, top_k: int) -> tuple[int, int, int, int, int]:
    """Return (H4, SF4, IDS_OFF, WTS_OFF, ROW_I32) in int32 units (64B-aligned)."""
    h4 = hidden_dim // 4
    sf4 = (hidden_dim // 32) // 4
    ids_off = h4 + sf4
    wts_off = ids_off + top_k
    raw_i32 = wts_off + top_k
    # Align to 16 int32 (64 bytes) for clean DMA & HCCL alignment
    row_i32 = ((raw_i32 + 15) // 16) * 16
    return h4, sf4, ids_off, wts_off, row_i32


@triton.jit
def _fast_moe_gather_sort_mxfp8_kernel(
    X_fp8_ptr,      # (M, H // 4) int32  (view of (M, H) float8_e4m3fn)
    X_sf_ptr,       # (M, SF // 4) int32 (view of (M, H // 32) float8_e8m0fnu)
    TopkIds_ptr,    # (N,) int32
    Out_fp8_ptr,    # (N, H // 4) int32
    Out_sf_ptr,     # (N, SF // 4) int32
    ExpIdx_ptr,     # (N,) int32   (expanded_row_idx[orig] = sorted_pos)
    ExpCnt_ptr,     # (E,) int64   (expert_tokens[e] = count)
    N_val,
    E_val,
    MAX_N: tl.constexpr,
    H4: tl.constexpr,
    SF4: tl.constexpr,
    K: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    E_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    j = tl.arange(0, MAX_N)
    j_mask = j < N_val
    ids = tl.load(TopkIds_ptr + j, mask=j_mask, other=2147483647)

    e_offs = pid * E_PER_PROG + tl.arange(0, E_PER_PROG)
    e_mask = e_offs < E_val
    cnt_vec = tl.sum((ids[None, :] == e_offs[:, None]).to(tl.int32), axis=1).to(tl.int64)
    tl.store(ExpCnt_ptr + e_offs, cnt_vec, mask=e_mask)

    h_offs = tl.arange(0, H4)
    sf_offs = tl.arange(0, SF4)
    orig = pid
    while orig < N_val:
        my_e = tl.load(TopkIds_ptr + orig)
        less = (ids < my_e) | ((ids == my_e) & (j < orig))
        pos = tl.sum((less & j_mask).to(tl.int32), axis=0)
        tl.store(ExpIdx_ptr + orig, pos)

        tok = orig // K
        row_x = tl.load(X_fp8_ptr + tok * H4 + h_offs)
        tl.store(Out_fp8_ptr + pos * H4 + h_offs, row_x)
        row_sf = tl.load(X_sf_ptr + tok * SF4 + sf_offs)
        tl.store(Out_sf_ptr + pos * SF4 + sf_offs, row_sf)

        orig += NUM_PROGS


@triton.jit
def _pack_mxfp8_topk_kernel(
    X_fp8_ptr,      # (M_loc, H4) int32
    X_sf_ptr,       # (M_loc, SF4) int32
    Ids_ptr,        # (M_loc, K) int64
    Wts_ptr,        # (M_loc, K) float32
    Out_ptr,        # (M_pad, ROW_I32) int32
    M_loc,
    H4: tl.constexpr,
    SF4: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    ROW_I32: tl.constexpr,
    IDS_OFF: tl.constexpr,
    WTS_OFF: tl.constexpr,
):
    m = tl.program_id(0)
    k_offs = tl.arange(0, K_POW2)
    k_mask = k_offs < K
    if m < M_loc:
        h_offs = tl.arange(0, H4)
        sf_offs = tl.arange(0, SF4)
        tl.store(Out_ptr + m * ROW_I32 + h_offs, tl.load(X_fp8_ptr + m * H4 + h_offs))
        tl.store(Out_ptr + m * ROW_I32 + H4 + sf_offs, tl.load(X_sf_ptr + m * SF4 + sf_offs))
        ids = tl.load(Ids_ptr + m * K + k_offs, mask=k_mask, other=0).to(tl.int32)
        tl.store(Out_ptr + m * ROW_I32 + IDS_OFF + k_offs, ids, mask=k_mask)
        wts = tl.load(Wts_ptr + m * K + k_offs, mask=k_mask, other=0.0)
        tl.store(Out_ptr + m * ROW_I32 + WTS_OFF + k_offs, wts.to(tl.int32, bitcast=True), mask=k_mask)
    else:
        # Padded rows: route to expert 0 with zero weights and zeroed activations/scales
        h_offs = tl.arange(0, H4)
        sf_offs = tl.arange(0, SF4)
        tl.store(Out_ptr + m * ROW_I32 + h_offs, tl.zeros((H4,), dtype=tl.int32))
        tl.store(Out_ptr + m * ROW_I32 + H4 + sf_offs, tl.zeros((SF4,), dtype=tl.int32))
        zeros_k = tl.zeros((K_POW2,), dtype=tl.int32)
        tl.store(Out_ptr + m * ROW_I32 + IDS_OFF + k_offs, zeros_k, mask=k_mask)
        tl.store(Out_ptr + m * ROW_I32 + WTS_OFF + k_offs, zeros_k, mask=k_mask)


@triton.jit
def _unpack_gather_sort_mxfp8_kernel(
    Packed_ptr,     # (M_glob, ROW_I32) int32
    Out_fp8_ptr,    # (N, H4) int32
    Out_sf_ptr,     # (N, SF4) int32
    Out_wts_ptr,    # (M_glob, K) bfloat16
    ExpIdx_ptr,     # (N,) int32
    ExpCnt_ptr,     # (E,) int64
    M_glob,
    N_val,
    E_val,
    MAX_N: tl.constexpr,
    H4: tl.constexpr,
    SF4: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    ROW_I32: tl.constexpr,
    IDS_OFF: tl.constexpr,
    WTS_OFF: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    E_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    j = tl.arange(0, MAX_N)
    j_mask = j < N_val
    j_tok = j // K
    j_k = j - j_tok * K
    ids = tl.load(Packed_ptr + j_tok * ROW_I32 + IDS_OFF + j_k, mask=j_mask, other=2147483647)

    # 1) Expert histogram
    e_offs = pid * E_PER_PROG + tl.arange(0, E_PER_PROG)
    e_mask = e_offs < E_val
    cnt_vec = tl.sum((ids[None, :] == e_offs[:, None]).to(tl.int32), axis=1).to(tl.int64)
    tl.store(ExpCnt_ptr + e_offs, cnt_vec, mask=e_mask)

    # 2) Unpack topk_weights directly as bfloat16 for Unpermute (zero Cast op)
    k_offs = tl.arange(0, K_POW2)
    k_mask = k_offs < K
    tok_w = pid
    while tok_w < M_glob:
        w_i32 = tl.load(Packed_ptr + tok_w * ROW_I32 + WTS_OFF + k_offs, mask=k_mask, other=0)
        w_bf16 = w_i32.to(tl.float32, bitcast=True).to(tl.bfloat16)
        tl.store(Out_wts_ptr + tok_w * K + k_offs, w_bf16, mask=k_mask)
        tok_w += NUM_PROGS

    # 3) Stable-sort rank + gather x_fp8 & x_sf directly from Packed_ptr
    h_offs = tl.arange(0, H4)
    sf_offs = tl.arange(0, SF4)
    orig = pid
    while orig < N_val:
        tok = orig // K
        kk = orig - tok * K
        my_e = tl.load(Packed_ptr + tok * ROW_I32 + IDS_OFF + kk)
        less = (ids < my_e) | ((ids == my_e) & (j < orig))
        pos = tl.sum((less & j_mask).to(tl.int32), axis=0)
        tl.store(ExpIdx_ptr + orig, pos)

        row_x = tl.load(Packed_ptr + tok * ROW_I32 + h_offs)
        tl.store(Out_fp8_ptr + pos * H4 + h_offs, row_x)
        row_sf = tl.load(Packed_ptr + tok * ROW_I32 + H4 + sf_offs)
        tl.store(Out_sf_ptr + pos * SF4 + sf_offs, row_sf)

        orig += NUM_PROGS


def can_use_fast_moe_init_routing_mxfp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    scale: torch.Tensor | None,
    active_num: int,
    expert_num: int,
    expert_tokens_num_type: int,
    expert_tokens_num_flag: bool,
    active_expert_range,
    quant_mode: int,
    act_quant_type: torch.dtype | None,
) -> bool:
    if _DISABLE_FAST_INIT_ROUTING or not is_dsv41_model():
        return False
    if not expert_tokens_num_flag or expert_tokens_num_type != 1:
        return False
    if active_expert_range is None or len(active_expert_range) != 2:
        return False
    if active_expert_range[0] != 0 or active_expert_range[1] != expert_num:
        return False
    if hidden_states.ndim != 2 or topk_ids.ndim != 2:
        return False
    if topk_ids.dtype != torch.int32:
        return False
    if not hidden_states.is_contiguous() or not topk_ids.is_contiguous():
        return False

    M, H = hidden_states.shape
    K = topk_ids.shape[1]
    N = M * K
    if N <= 0 or N > _MAX_FAST_PAIRS or active_num != N:
        return False
    if H <= 0 or (H % 128) != 0 or expert_num <= 0:
        return False

    if quant_mode == 3:
        return (
            scale is None
            and hidden_states.dtype == torch.bfloat16
            and act_quant_type in (None, torch.float8_e4m3fn)
        )
    if quant_mode == -1 and scale is not None:
        return (
            hidden_states.dtype == torch.float8_e4m3fn
            and scale.is_contiguous()
            and scale.numel() == M * (H // 32)
            and scale.element_size() == 1
        )
    return False


def fast_moe_init_routing_mxfp8(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    expert_num: int,
    quant_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, H = hidden_states.shape
    K = topk_ids.shape[1]
    N = M * K
    SF = H // 32
    H4 = H // 4
    SF4 = SF // 4

    if quant_mode == 3:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
    else:
        assert scale is not None
        x_fp8, x_sf = hidden_states, scale

    out_fp8_i32 = torch.empty((N, H4), dtype=torch.int32, device=hidden_states.device)
    out_sf_i32 = torch.empty((N, SF4), dtype=torch.int32, device=hidden_states.device)
    exp_idx = torch.empty((N,), dtype=torch.int32, device=hidden_states.device)
    exp_cnt = torch.empty((expert_num,), dtype=torch.int64, device=hidden_states.device)

    max_n = 64 if N <= 64 else (128 if N <= 128 else 512)
    e_per_prog = _next_pow2((expert_num + _NUM_PROGS - 1) // _NUM_PROGS)

    _fast_moe_gather_sort_mxfp8_kernel[(_NUM_PROGS,)](
        x_fp8.view(torch.int32),
        x_sf.view(torch.uint8).reshape(M, SF).view(torch.int32),
        topk_ids.reshape(-1),
        out_fp8_i32,
        out_sf_i32,
        exp_idx,
        exp_cnt,
        N,
        expert_num,
        MAX_N=max_n,
        H4=H4,
        SF4=SF4,
        K=K,
        NUM_PROGS=_NUM_PROGS,
        E_PER_PROG=e_per_prog,
    )

    out_fp8 = out_fp8_i32.view(torch.uint8).reshape(N, H).view(torch.float8_e4m3fn)
    out_sf = out_sf_i32.view(torch.uint8).reshape(N, SF).view(torch.float8_e8m0fnu)
    return out_fp8, exp_idx, exp_cnt, out_sf


def can_use_packed_mxfp8_allgather(
    routed_experts: Any,
    gate: torch.nn.Module | None,
    hidden_states: torch.Tensor,
    *,
    moe_comm_type: Any,
    max_tokens_across_dp: int,
    in_profile_run: bool,
) -> bool:
    """Return True when CASE=M DP-AllGather can use bf16_mega_gate + packed MXFP8 AG."""
    if _DISABLE_PACKED_MXFP8_ALLGATHER or in_profile_run or not is_dsv41_model():
        return False
    if gate is None or routed_experts is None:
        return False
    from vllm_ascend.ops.fused_moe.moe_comm_method import MoECommType
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
    from vllm_ascend.quantization.quant_type import QuantType

    if moe_comm_type is not MoECommType.ALLGATHER:
        return False
    if getattr(routed_experts, "quant_type", None) != QuantType.W4A8MXFP:
        return False
    if getattr(routed_experts, "_ascend_moe_lora_context", None) is not None:
        return False
    if getattr(routed_experts, "apply_router_weight_on_input", False):
        return False
    if getattr(routed_experts, "ascend_expert_map", None) is not None:
        return False

    moe_config = routed_experts.moe_config
    if moe_config.dp_size <= 1 or moe_config.pcp_size > 1 or moe_config.is_sequence_parallel:
        return False

    router = getattr(routed_experts, "router", None)
    if not isinstance(router, AscendFusedTopKRouter):
        return False
    num_experts = moe_config.num_experts
    top_k = moe_config.experts_per_token
    if (num_experts, top_k) not in ((384, 6), (128, 3)):
        return False
    if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        return False
    M_loc, H = hidden_states.shape
    if M_loc <= 0 or (H % 128) != 0 or max_tokens_across_dp < M_loc:
        return False
    M_glob = max_tokens_across_dp * moe_config.dp_size
    if M_glob * top_k > _MAX_FAST_PAIRS:
        return False

    weight = getattr(gate, "weight", None)
    bias = getattr(gate, "e_score_correction_bias", None)
    if (
        weight is None
        or weight.dtype != torch.bfloat16
        or weight.shape != (num_experts, H)
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
    ):
        return False
    if bias is not None and (
        bias.dtype != torch.float32
        or bias.shape != (num_experts,)
        or bias.device != hidden_states.device
        or not bias.is_contiguous()
    ):
        return False
    bias_vl = getattr(router, "bias_vl", None)
    if bias_vl is not None and (
        bias_vl.dtype != torch.float32
        or bias_vl.shape != (num_experts,)
        or bias_vl.device != hidden_states.device
        or not bias_vl.is_contiguous()
    ):
        return False
    ok = (
        router.scoring_func == "sqrtsoftplus"
        and router.renormalize
        and not router.use_grouped_topk
        and router.custom_routing_function is None
        and router.tid2eid is None
        and router.capture_fn is None
        and router.eplb_state is None
    )
    if ok and not getattr(can_use_packed_mxfp8_allgather, "_logged_hit", False):
        can_use_packed_mxfp8_allgather._logged_hit = True
        print(
            f"[PACKED_MXFP8_ALLGATHER] ENABLED M_loc={M_loc} max_dp={max_tokens_across_dp} "
            f"dp={moe_config.dp_size} bias_vl={bias_vl is not None}",
            flush=True,
        )
    return ok


def pack_mxfp8_topk(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    max_tokens_across_dp: int,
    *,
    prequantized_mx: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Quantize local hidden_states to MXFP8 (or reuse prequantized_mx) and pack with topk_ids/weights."""
    M_loc, H = hidden_states.shape
    K = topk_ids.shape[1]
    SF = H // 32
    H4, SF4, ids_off, wts_off, row_i32 = _packed_row_layout(H, K)

    if prequantized_mx is not None:
        x_fp8, x_sf = prequantized_mx
    else:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
    packed_i32 = torch.empty((max_tokens_across_dp, row_i32), dtype=torch.int32, device=hidden_states.device)
    _pack_mxfp8_topk_kernel[(max_tokens_across_dp,)](
        x_fp8.view(torch.int32),
        x_sf.view(torch.uint8).reshape(M_loc, SF).view(torch.int32),
        topk_ids,
        topk_weights,
        packed_i32,
        M_loc,
        H4=H4,
        SF4=SF4,
        K=K,
        K_POW2=_next_pow2(K),
        ROW_I32=row_i32,
        IDS_OFF=ids_off,
        WTS_OFF=wts_off,
    )
    # Return as bfloat16 view so HCCL all_gather and downstream mxfp_use_bf16 checks work natively.
    return packed_i32.view(torch.bfloat16)


def unpack_gather_sort_mxfp8(
    packed_global: torch.Tensor,
    *,
    hidden_dim: int,
    expert_num: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack DP-gathered packed buffer and produce sorted MXFP8 activations + BF16 topk_weights."""
    packed_i32 = packed_global.view(torch.int32)
    M_glob = packed_i32.shape[0]
    N = M_glob * top_k
    SF = hidden_dim // 32
    H4, SF4, ids_off, wts_off, row_i32 = _packed_row_layout(hidden_dim, top_k)

    out_fp8_i32 = torch.empty((N, H4), dtype=torch.int32, device=packed_global.device)
    out_sf_i32 = torch.empty((N, SF4), dtype=torch.int32, device=packed_global.device)
    out_wts_bf16 = torch.empty((M_glob, top_k), dtype=torch.bfloat16, device=packed_global.device)
    exp_idx = torch.empty((N,), dtype=torch.int32, device=packed_global.device)
    exp_cnt = torch.empty((expert_num,), dtype=torch.int64, device=packed_global.device)

    max_n = 64 if N <= 64 else (128 if N <= 128 else 512)
    e_per_prog = _next_pow2((expert_num + _NUM_PROGS - 1) // _NUM_PROGS)

    _unpack_gather_sort_mxfp8_kernel[(_NUM_PROGS,)](
        packed_i32,
        out_fp8_i32,
        out_sf_i32,
        out_wts_bf16,
        exp_idx,
        exp_cnt,
        M_glob,
        N,
        expert_num,
        MAX_N=max_n,
        H4=H4,
        SF4=SF4,
        K=top_k,
        K_POW2=_next_pow2(top_k),
        ROW_I32=row_i32,
        IDS_OFF=ids_off,
        WTS_OFF=wts_off,
        NUM_PROGS=_NUM_PROGS,
        E_PER_PROG=e_per_prog,
    )

    out_fp8 = out_fp8_i32.view(torch.uint8).reshape(N, hidden_dim).view(torch.float8_e4m3fn)
    out_sf = out_sf_i32.view(torch.uint8).reshape(N, SF).view(torch.float8_e8m0fnu)
    return out_fp8, exp_idx, exp_cnt, out_sf, out_wts_bf16


@triton.jit
def _fast_moe_unpermute_kernel(
    x_ptr,
    row_idx_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_k = pid_m * K
    for k in tl.static_range(K):
        src_row = tl.load(row_idx_ptr + base_k + k)
        w = tl.load(wts_ptr + base_k + k).to(tl.float32)
        v = tl.load(x_ptr + src_row * H + offs_h).to(tl.float32)
        acc += v * w
    tl.store(out_ptr + pid_m * H + offs_h, acc.to(tl.bfloat16))


def can_use_fast_moe_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor | None,
) -> bool:
    if _DISABLE_FAST_UNPERMUTE or probs is None or not is_dsv41_model():
        return False
    if (
        permuted_tokens.ndim != 2
        or sorted_indices.ndim != 1
        or probs.ndim != 2
        or permuted_tokens.dtype != torch.bfloat16
        or sorted_indices.dtype != torch.int32
        or probs.dtype != torch.bfloat16
    ):
        return False
    if not (permuted_tokens.is_contiguous() and sorted_indices.is_contiguous() and probs.is_contiguous()):
        return False
    M, K = probs.shape
    N, H = permuted_tokens.shape
    if M <= 0 or M > 64 or K <= 0 or K > 8 or N != M * K or sorted_indices.numel() != N:
        return False
    ok = (H % 2560 == 0) or (H % 1280 == 0)
    if ok and not getattr(can_use_fast_moe_unpermute, "_logged_hit", False):
        can_use_fast_moe_unpermute._logged_hit = True
        print(f"[FAST_UNPERMUTE] ENABLED M={M} K={K} H={H}", flush=True)
    return ok


def fast_moe_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    M, K = probs.shape
    H = permuted_tokens.shape[1]
    out = torch.empty((M, H), dtype=torch.bfloat16, device=permuted_tokens.device)
    if H % 5120 == 0 and M >= 32:
        bh = 5120
    elif H % 2560 == 0:
        bh = 2560
    else:
        bh = 1280
    grid = (M, H // bh)
    _fast_moe_unpermute_kernel[grid](
        permuted_tokens,
        sorted_indices,
        probs,
        out,
        H=H,
        K=K,
        BLOCK_H=bh,
    )
    return out
