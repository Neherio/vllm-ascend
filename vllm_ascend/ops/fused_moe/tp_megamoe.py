# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend 950 fused TP-MegaMoE adapter for DeepSeek-V4.1 full-TP (EP=0, TP=8, I=288).

Fuses in-kernel routing/gather, W4A8-MXFP4 routed MLP (unpadded I=288),
W8A8-MXFP8 shared MLP (I=288), weighted unpermute + shared add, and 2-shot
column-sharded UBMEM P2P AllReduce over DeepGEMM SymmBuffer, consuming
MegaMHC prequantized MXFP8 outputs and bf16_mega_gate directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist
import torch_npu
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.ops.fused_moe.tp_moe_fused_mlp import _transform_weights_i288
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import is_deepseek_v41_vllm_config

_SUPPORTED_HIDDEN = 5120
_SUPPORTED_INTER = 288
_PADDED_INTER = 320
_MAX_TOKENS = 4096
_MAX_TOPK = 16
_MAX_PAIRS = 24576
_MAX_EXPERTS = 512
_VALID_TP_SIZES = (2, 4, 8)
_SUPPORTED_CUBE_COUNTS = (32, 36)
_META_BUF_U64 = 230912
_SYMM_HEADER_BYTES = 4096
_FIXED_WS_HEADER_BYTES = (
    (2048 * 5 * 32 * 64)
    + (2048 * 5 * 64 * 2)
    + (128 * 5 * 32 * 64)
    + (128 * 5 * 64 * 2)
)


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _required_work_buf_bytes(num_tokens: int, top_k: int) -> int:
    n_pairs = num_tokens * top_k
    return (
        _FIXED_WS_HEADER_BYTES
        + _align_up(n_pairs * _SUPPORTED_HIDDEN, 512)
        + _align_up(n_pairs * (_SUPPORTED_HIDDEN // 32), 512)
        + _align_up(n_pairs * 4, 512)
        + _align_up(n_pairs * _SUPPORTED_HIDDEN * 2, 512)
        + _align_up(num_tokens * _SUPPORTED_HIDDEN * 2, 512)
    )


def _required_symm_bytes(max_tokens: int) -> int:
    sub_slot_bytes = _align_up(max_tokens * _SUPPORTED_HIDDEN * 2, 4096)
    return _SYMM_HEADER_BYTES + 4 * sub_slot_bytes


def _is_same_view(candidate: torch.Tensor, target: torch.Tensor) -> bool:
    return (
        candidate.device == target.device
        and candidate.dtype == target.dtype
        and candidate.shape == target.shape
        and candidate.stride() == target.stride()
        and candidate.data_ptr() == target.data_ptr()
    )


def _env_tp_megamoe_enabled() -> bool:
    raw = os.environ.get("VLLM_ASCEND_ENABLE_TP_MEGAMOE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


@lru_cache(maxsize=1)
def _get_flashinfer_tp_megamoe_op() -> Any:
    try:
        import flashinfer

        return getattr(getattr(flashinfer, "deepseek_v4_1", None), "tp_megamoe", None)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load_deepgemm_tp_runtime() -> Any:
    try:
        from vllm_ascend.third_party.deepgemm import load_deepgemm as load_deepgemm_runtime

        runtime = load_deepgemm_runtime()
        c_ext = getattr(runtime, "_C", None)
        if not callable(getattr(runtime, "bf16_mega_gate", None)):
            return None
        if c_ext is None or getattr(c_ext, "SymmBuffer", None) is None:
            return None
        return runtime
    except Exception:
        return None


def is_tp_megamoe_enabled(vllm_config: Any = None) -> bool:
    if not _env_tp_megamoe_enabled():
        return False
    if vllm_config is None:
        try:
            vllm_config = get_current_vllm_config_or_none()
        except Exception:
            vllm_config = None
    if not is_deepseek_v41_vllm_config(vllm_config):
        return False
    if _get_flashinfer_tp_megamoe_op() is None or _load_deepgemm_tp_runtime() is None:
        return False
    if vllm_config is not None:
        if getattr(vllm_config, "lora_config", None) is not None:
            return False
        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        if parallel_cfg is not None and getattr(parallel_cfg, "use_ubatching", False):
            return False
        try:
            if use_cann_megamoe(vllm_config):
                return False
        except Exception:
            pass
    try:
        rl_config = get_ascend_config().rl_config
        if rl_config.enabled and rl_config.sleep_mode_extra_cleanup:
            return False
    except Exception:
        pass
    return True


def _tp_megamoe_device_supported(group: Any) -> bool:
    if group is None:
        return False
    supported = getattr(group, "_tp_megamoe_device_supported", None)
    if supported is not None:
        return supported
    try:
        cores = getattr(torch.npu.get_device_properties(torch.npu.current_device()), "cube_core_num", None)
    except (AttributeError, RuntimeError):
        cores = None
    cpu_group = getattr(group, "cpu_group", None)
    world_size = getattr(group, "world_size", 1)
    if cpu_group is not None and dist.is_available() and dist.is_initialized() and world_size > 1:
        counts = [None] * world_size
        dist.all_gather_object(counts, cores, group=cpu_group)
        supported = not any(n and n > 0 and n not in _SUPPORTED_CUBE_COUNTS for n in counts)
    else:
        supported = cores is None or cores <= 0 or cores in _SUPPORTED_CUBE_COUNTS
    group._tp_megamoe_device_supported = supported
    return supported


def can_use_tp_megamoe_for_config(moe_config: Any, quant_type: QuantType) -> bool:
    if moe_config is None or quant_type != QuantType.W4A8MXFP:
        return False
    if not is_tp_megamoe_enabled():
        return False
    act = getattr(moe_config, "activation", "silu")
    act_val = str(getattr(act, "value", act)).lower()
    if act_val != "silu":
        return False
    if getattr(moe_config, "hidden_dim", 0) != _SUPPORTED_HIDDEN:
        return False
    if getattr(moe_config, "intermediate_size_per_partition", 0) != _SUPPORTED_INTER:
        return False
    num_experts = getattr(moe_config, "num_experts", 0)
    num_logical = getattr(moe_config, "num_logical_experts", num_experts)
    if not (0 < num_experts <= _MAX_EXPERTS) or num_experts != num_logical:
        return False
    topk = getattr(moe_config, "experts_per_token", 0)
    if not (0 < topk <= _MAX_TOPK):
        return False
    moe_parallel_config = getattr(moe_config, "moe_parallel_config", moe_config)
    if getattr(moe_parallel_config, "ep_size", getattr(moe_config, "ep_size", 1)) != 1:
        return False
    if getattr(moe_parallel_config, "dp_size", getattr(moe_config, "dp_size", 1)) != 1:
        return False
    if getattr(moe_parallel_config, "pcp_size", getattr(moe_config, "pcp_size", 1)) != 1:
        return False
    if (
        getattr(moe_config, "is_sequence_parallel", False)
        or getattr(moe_parallel_config, "is_sequence_parallel", False)
        or getattr(moe_parallel_config, "sp_size", 1) > 1
    ):
        return False
    tp_size = getattr(moe_parallel_config, "tp_size", getattr(moe_config, "tp_size", 1))
    if tp_size not in _VALID_TP_SIZES:
        return False
    if getattr(moe_config, "enable_eplb", False) or getattr(moe_parallel_config, "enable_eplb", False):
        return False
    tp_group = getattr(moe_config, "tp_group", None)
    if tp_group is not None and not _tp_megamoe_device_supported(tp_group):
        return False
    return True


def can_allow_unpadded_tp_megamoe_for_layer(
    layer: torch.nn.Module,
    quant_type: QuantType,
    intermediate_size_per_partition: int,
) -> bool:
    if intermediate_size_per_partition != _SUPPORTED_INTER:
        return False
    if getattr(layer, "apply_router_weight_on_input", False):
        return False
    return can_use_tp_megamoe_for_config(getattr(layer, "moe_config", None), quant_type)


def can_use_tp_megamoe_for_layer(layer: torch.nn.Module, quant_type: QuantType) -> bool:
    moe_config = getattr(layer, "moe_config", None)
    if not can_use_tp_megamoe_for_config(moe_config, quant_type):
        return False
    if getattr(layer, "apply_router_weight_on_input", False):
        return False
    router = getattr(layer, "router", None)
    if router is not None and getattr(router, "eplb_state", None) is not None:
        return False
    ref = getattr(layer, "_deepgemm_mega_moe_shared_experts", None)
    shared = ref() if ref is not None else None
    if shared is None or getattr(shared, "finegrained_tp_group", None) is not None:
        return False
    shared_layer = getattr(shared, "layer", None)
    gate_up = getattr(shared_layer, "gate_up_proj", None)
    down = getattr(shared_layer, "down_proj", None)
    if gate_up is None or down is None:
        return False
    if not hasattr(layer, "w13_weight") or not hasattr(layer, "w2_weight"):
        return False
    w13 = layer.w13_weight.data
    w2 = layer.w2_weight.data
    E = getattr(moe_config, "num_experts", 0)
    if tuple(w13.shape) != (E, 2 * _SUPPORTED_INTER, _SUPPORTED_HIDDEN // 2):
        return False
    if tuple(w2.shape) != (E, _SUPPORTED_HIDDEN, _SUPPORTED_INTER // 2):
        return False
    return True


def _extract_raw_shared_weight_and_scale(linear: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ND checkpoint-layout (out_features, in_features) FP8 weight and per-32 UE8M0 uint8 scale."""
    if getattr(linear, "_mxfp8_transformed", False):
        qm = getattr(linear, "quant_method", None)
        inner = getattr(qm, "quant_method", qm)
        restore_fn = getattr(inner, "restore_weights_for_rl_loading", None)
        if callable(restore_fn):
            restore_fn(linear)
    weight = linear.weight.data
    scale = linear.weight_scale.data
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"TP-MegaMoE shared weight must be float8_e4m3fn, got {weight.dtype}")
    rows, cols = weight.shape
    s_rows, s_cols = scale.shape
    row_repeat, row_tail = divmod(rows, s_rows)
    block_k, col_tail = divmod(cols, s_cols)
    if row_tail or col_tail or not block_k or block_k % 32:
        raise ValueError(
            f"Shared checkpoint scale {tuple(scale.shape)} does not tile weight {tuple(weight.shape)} by 32"
        )
    if scale.dtype == torch.float32:
        scale_u8 = ((scale.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    elif scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
        scale_u8 = scale.contiguous().view(torch.uint8)
    else:
        raise ValueError(f"Unsupported shared scale dtype: {scale.dtype}")
    if row_repeat > 1 or block_k > 32:
        scale_u8 = scale_u8.repeat_interleave(row_repeat, dim=0).repeat_interleave(block_k // 32, dim=1)
    return weight.contiguous(), scale_u8.contiguous()


def _transform_shared_weights_i288(
    w13_fp8: torch.Tensor,
    w13_sf_u8: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_sf_u8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack TP-sharded W8A8-MXFP8 shared expert weights (I=288, H=5120) for tp_megamoe."""
    if tuple(w13_fp8.shape) != (2 * _SUPPORTED_INTER, _SUPPORTED_HIDDEN):
        raise ValueError(f"Expected shared gate_up weight (576, 5120), got {tuple(w13_fp8.shape)}")
    if tuple(w13_sf_u8.shape) != (2 * _SUPPORTED_INTER, _SUPPORTED_HIDDEN // 32):
        raise ValueError(f"Expected shared gate_up scale (576, 160), got {tuple(w13_sf_u8.shape)}")
    if tuple(w2_fp8.shape) != (_SUPPORTED_HIDDEN, _SUPPORTED_INTER):
        raise ValueError(f"Expected shared down weight (5120, 288), got {tuple(w2_fp8.shape)}")
    if tuple(w2_sf_u8.shape) != (_SUPPORTED_HIDDEN, _SUPPORTED_INTER // 32):
        raise ValueError(f"Expected shared down scale (5120, 9), got {tuple(w2_sf_u8.shape)}")

    w13_u8 = w13_fp8.contiguous().view(torch.uint8)
    gate = w13_u8[:_SUPPORTED_INTER, :]
    up = w13_u8[_SUPPORTED_INTER:, :]
    w13_full = torch.stack(
        (gate[:256, :].reshape(4, 64, _SUPPORTED_HIDDEN), up[:256, :].reshape(4, 64, _SUPPORTED_HIDDEN)),
        dim=1,
    ).reshape(512, _SUPPORTED_HIDDEN)
    w13_tail = torch.cat((gate[256:, :], up[256:, :]), dim=0)
    shared_w13 = torch.cat((w13_full, w13_tail), dim=0).contiguous().view(torch.float8_e4m3fn)

    sf_i16 = w13_sf_u8.contiguous().view(torch.int16)
    sf_g = sf_i16[:_SUPPORTED_INTER, :]
    sf_u = sf_i16[_SUPPORTED_INTER:, :]
    sf_full = (
        torch.stack((sf_g[:256, :].reshape(4, 64, 80), sf_u[:256, :].reshape(4, 64, 80)), dim=1)
        .reshape(4, 128, 80)
        .transpose(-1, -2)
        .contiguous()
    )
    sf_tail = torch.cat((sf_g[256:, :], sf_u[256:, :]), dim=0).transpose(-1, -2).contiguous()
    shared_w13_sf = torch.cat((sf_full.reshape(-1), sf_tail.reshape(-1)), dim=0).contiguous().view(576, 80)

    w2_u8 = w2_fp8.contiguous().view(torch.uint8)
    pad_w2 = torch.zeros((_SUPPORTED_HIDDEN, _PADDED_INTER - _SUPPORTED_INTER), dtype=torch.uint8, device=w2_u8.device)
    shared_w2 = torch.cat((w2_u8, pad_w2), dim=-1).contiguous().view(torch.float8_e4m3fn)

    pad_sf = torch.full((_SUPPORTED_HIDDEN, 1), 0x7F, dtype=torch.uint8, device=w2_sf_u8.device)
    shared_w2_sf = (
        torch.cat((w2_sf_u8.contiguous(), pad_sf), dim=-1)
        .contiguous()
        .view(torch.int16)
        .reshape(20, 256, 5)
        .transpose(-1, -2)
        .contiguous()
        .reshape(20, 1280)
    )

    if shared_w13.device.type == "npu":
        shared_w13 = torch_npu.npu_format_cast(shared_w13, 2)
        shared_w13_sf = torch_npu.npu_format_cast(shared_w13_sf, 2)
        shared_w2 = torch_npu.npu_format_cast(shared_w2, 2)
        shared_w2_sf = torch_npu.npu_format_cast(shared_w2_sf, 2)
    return shared_w13, shared_w13_sf, shared_w2, shared_w2_sf


@dataclass
class _TpMegaMoESharedScratch:
    symm_handle: Any
    peer_ptrs: tuple[int, ...]
    rank_idx: int
    num_ranks: int
    kernel_max_tokens: int
    max_topk: int
    input_fp8: torch.Tensor
    input_scale: torch.Tensor
    topk_ids: torch.Tensor
    topk_ids_i64: torch.Tensor
    topk_weights: torch.Tensor
    work_buf: torch.Tensor
    meta_buf: torch.Tensor


def _ensure_tp_megamoe_scratch(
    tp_group: Any,
    device: torch.device,
    kernel_max_tokens: int,
    max_topk: int,
    deep_gemm: Any,
) -> _TpMegaMoESharedScratch:
    cache: dict[tuple[int, int], _TpMegaMoESharedScratch] | None = getattr(tp_group, "_tp_megamoe_scratch_cache", None)
    if cache is None:
        cache = {}
        setattr(tp_group, "_tp_megamoe_scratch_cache", cache)
    key = (kernel_max_tokens, max_topk)
    existing = cache.get(key)
    if existing is not None:
        return existing

    device_group = tp_group.device_group
    rank_idx = int(device_group.rank())
    num_ranks = int(device_group.size())
    symm_bytes = _required_symm_bytes(kernel_max_tokens)

    # Ensure the HCCL communicator is instantiated on device_group before querying its comm name.
    warmup = torch.zeros((1,), dtype=torch.int32, device=device)
    dist.all_reduce(warmup, group=device_group)
    torch.npu.synchronize()

    hccl_comm_name = device_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank_idx)
    symm_handle = deep_gemm._C.SymmBuffer(rank_idx, num_ranks, hccl_comm_name, symm_bytes)
    symm_handle.buffer[:_SYMM_HEADER_BYTES].zero_()
    torch.npu.synchronize()
    dist.barrier(group=tp_group.cpu_group)

    peer_ptrs = tuple(int(p) for p in symm_handle.buffer_ptrs)
    input_fp8 = torch.empty((kernel_max_tokens, _SUPPORTED_HIDDEN), dtype=torch.float8_e4m3fn, device=device)
    input_scale = torch.empty((kernel_max_tokens, _SUPPORTED_HIDDEN // 64), dtype=torch.int16, device=device)
    topk_ids = torch.empty((kernel_max_tokens, max_topk), dtype=torch.int32, device=device)
    topk_ids_i64 = torch.empty((kernel_max_tokens, max_topk), dtype=torch.int64, device=device)
    topk_weights = torch.empty((kernel_max_tokens, max_topk), dtype=torch.float32, device=device)
    work_buf = torch.empty((_required_work_buf_bytes(kernel_max_tokens, max_topk),), dtype=torch.uint8, device=device)
    meta_buf = torch.zeros((_META_BUF_U64,), dtype=torch.int64, device=device)
    torch.npu.synchronize()
    dist.barrier(group=tp_group.cpu_group)

    scratch = _TpMegaMoESharedScratch(
        symm_handle=symm_handle,
        peer_ptrs=peer_ptrs,
        rank_idx=rank_idx,
        num_ranks=num_ranks,
        kernel_max_tokens=kernel_max_tokens,
        max_topk=max_topk,
        input_fp8=input_fp8,
        input_scale=input_scale,
        topk_ids=topk_ids,
        topk_ids_i64=topk_ids_i64,
        topk_weights=topk_weights,
        work_buf=work_buf,
        meta_buf=meta_buf,
    )
    cache[key] = scratch
    logger.info(
        "[TP_MEGAMOE] SymmBuffer ready: rank=%d/%d max_tokens=%d max_topk=%d symm_mib=%.2f work_mib=%.2f",
        rank_idx,
        num_ranks,
        kernel_max_tokens,
        max_topk,
        symm_bytes / (1024 * 1024),
        work_buf.nbytes / (1024 * 1024),
    )
    return scratch


class TpMegaMoEExperts:
    """One MoE layer's packed routed+shared weights bound to TP-group SymmBuffer scratch."""

    def __init__(self, layer: torch.nn.Module):
        config = get_current_vllm_config()
        moe = layer.moe_config
        if not can_use_tp_megamoe_for_layer(layer, QuantType.W4A8MXFP):
            raise ValueError("Layer is not eligible for TpMegaMoEExperts")
        fi_op = _get_flashinfer_tp_megamoe_op()
        deep_gemm = _load_deepgemm_tp_runtime()
        if fi_op is None or deep_gemm is None:
            raise RuntimeError("TpMegaMoEExperts requires flashinfer.deepseek_v4_1.tp_megamoe and DeepGEMM-Ascend")

        self.kernel = fi_op
        self.mega_gate = deep_gemm.bf16_mega_gate
        self.hidden = _SUPPORTED_HIDDEN
        self.intermediate = _SUPPORTED_INTER
        self.num_experts = int(moe.num_experts)
        self.num_logical_experts = int(moe.num_logical_experts)
        self.topk = int(moe.experts_per_token)
        raw_clamp = float(moe.swiglu_limit or 0.0)
        self.activation_clamp = raw_clamp if raw_clamp > 0.0 else 1e30

        sched_max = int(config.scheduler_config.max_num_batched_tokens)
        max_single_tokens = min(_MAX_TOKENS, _MAX_PAIRS // max(self.topk, 6))
        self.kernel_max_tokens = min(max(sched_max, 64), max_single_tokens)
        self.scratch_max_topk = max(self.topk, 6)

        w13_nd = layer.w13_weight.data.contiguous().view(torch.uint8)
        w13_sf_u8 = layer.w13_weight_scale.data.contiguous().view(torch.uint8)
        w2_nd = layer.w2_weight.data.contiguous().view(torch.uint8)
        w2_sf_u8 = layer.w2_weight_scale.data.contiguous().view(torch.uint8)
        w13_nz, w13_sf_nz, w2_nz, w2_sf_nz = _transform_weights_i288(w13_nd, w13_sf_u8, w2_nd, w2_sf_u8)

        ref = getattr(layer, "_deepgemm_mega_moe_shared_experts", None)
        shared = ref() if ref is not None else None
        if shared is None:
            raise RuntimeError("TP-MegaMoE shared experts reference is missing or expired")
        gate_up, down = shared.layer.gate_up_proj, shared.layer.down_proj
        raw_gu_w, raw_gu_sf = _extract_raw_shared_weight_and_scale(gate_up)
        raw_dn_w, raw_dn_sf = _extract_raw_shared_weight_and_scale(down)
        sh_w13, sh_w13_sf, sh_w2, sh_w2_sf = _transform_shared_weights_i288(
            raw_gu_w, raw_gu_sf, raw_dn_w, raw_dn_sf
        )

        self.scratch = _ensure_tp_megamoe_scratch(
            moe.tp_group,
            w13_nz.device,
            self.kernel_max_tokens,
            self.scratch_max_topk,
            deep_gemm,
        )
        self.input_fp8 = self.scratch.input_fp8
        self.input_scale = self.scratch.input_scale
        if self.topk != self.scratch_max_topk:
            self.topk_ids = self.scratch.topk_ids.view(-1)[: self.kernel_max_tokens * self.topk].view(
                self.kernel_max_tokens, self.topk
            )
            self.topk_ids_i64 = self.scratch.topk_ids_i64.view(-1)[: self.kernel_max_tokens * self.topk].view(
                self.kernel_max_tokens, self.topk
            )
            self.topk_weights = self.scratch.topk_weights.view(-1)[: self.kernel_max_tokens * self.topk].view(
                self.kernel_max_tokens, self.topk
            )
        else:
            self.topk_ids = self.scratch.topk_ids
            self.topk_ids_i64 = self.scratch.topk_ids_i64
            self.topk_weights = self.scratch.topk_weights

        layer.w13_weight.data = w13_nz
        layer.w13_weight_scale.data = w13_sf_nz
        layer.w2_weight.data = w2_nz
        layer.w2_weight_scale.data = w2_sf_nz

        gate_up.weight.data = sh_w13
        gate_up.weight_scale.data = sh_w13_sf
        down.weight.data = sh_w2
        down.weight_scale.data = sh_w2_sf
        self.shared_w13 = gate_up.weight
        self.shared_w13_sf = gate_up.weight_scale
        self.shared_w2 = down.weight
        self.shared_w2_sf = down.weight_scale
        shared.megamoe_shared_weights_ready = True

        logger.info_once(
            "[TP_MEGAMOE] ENABLED E=%d K=%d H=%d I=%d TP=%d clamp=%s",
            self.num_experts,
            self.topk,
            self.hidden,
            self.intermediate,
            self.scratch.num_ranks,
            self.activation_clamp,
        )

    def supports_mega_gate(self, layer: Any, gate: Any, hidden_states: torch.Tensor, image_token_mask: Any = None) -> bool:
        if gate is None or layer.router is None:
            return False
        router = layer.router
        weight = gate.weight
        bias = gate.e_score_correction_bias
        image_bias = router.bias_vl
        return (
            (self.num_logical_experts, self.topk) in ((384, 6), (128, 3))
            and self.hidden % 128 == 0
            and weight.dtype == torch.bfloat16
            and weight.shape == (self.num_logical_experts, self.hidden)
            and weight.device == hidden_states.device
            and weight.is_contiguous()
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == self.hidden
            and 0 < hidden_states.shape[0] <= self.kernel_max_tokens
            and (
                bias is None
                or (
                    bias.dtype == torch.float32
                    and bias.is_contiguous()
                    and bias.device == hidden_states.device
                    and bias.shape == (self.num_logical_experts,)
                )
            )
            and router.scoring_func == "sqrtsoftplus"
            and router.renormalize
            and not router.use_grouped_topk
            and router.custom_routing_function is None
            and router.tid2eid is None
            and (
                image_bias is None
                or (
                    image_token_mask is not None
                    and image_token_mask.dtype == torch.bool
                    and image_token_mask.device == hidden_states.device
                    and image_token_mask.shape == hidden_states.shape[:1]
                    and image_token_mask.is_contiguous()
                    and image_bias.dtype == torch.float32
                    and image_bias.device == hidden_states.device
                    and image_bias.shape == (self.num_logical_experts,)
                    and image_bias.is_contiguous()
                )
            )
            and router.capture_fn is None
            and router.eplb_state is None
        )

    def mx_activation_output(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or not (0 < x.shape[0] <= self.kernel_max_tokens)
            or x.shape[1] != self.hidden
        ):
            return None
        count = x.shape[0]
        activation = self.input_fp8[:count]
        scale = self.input_scale[:count]
        if (
            activation.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.int16
            or activation.device != x.device
            or scale.device != x.device
            or activation.shape != x.shape
            or scale.shape != (count, self.hidden // 64)
            or not activation.is_contiguous()
            or not scale.is_contiguous()
        ):
            return None
        return activation, scale

    def _run_window(
        self,
        layer: Any,
        x_win: torch.Tensor,
        topk_weights_win: torch.Tensor | None,
        topk_ids_win: torch.Tensor | None,
        *,
        gate: Any,
        prequantized_mx: tuple[torch.Tensor, ...] | None,
        image_token_mask: torch.Tensor | None,
        out_win: torch.Tensor,
    ) -> None:
        count = x_win.shape[0]
        activation = self.input_fp8[:count]
        scale = self.input_scale[:count]
        if (
            gate is None
            or prequantized_mx is None
            or len(prequantized_mx) < 2
            or not _is_same_view(prequantized_mx[0], activation)
            or not _is_same_view(prequantized_mx[1], scale)
        ):
            quantized, mx_scale = torch_npu.npu_dynamic_mx_quant(x_win, dst_type=torch.float8_e4m3fn)
            activation.view(torch.uint8).copy_(quantized.view(torch.uint8))
            scale.view(torch.uint8).copy_(mx_scale.view(torch.uint8).reshape(count, self.hidden // 32))

        routed_ids = self.topk_ids[:count]
        routed_ids_i64 = self.topk_ids_i64[:count]
        routed_weights = self.topk_weights[:count]
        routed_scale = float(getattr(layer, "ascend_megamoe_fold_scale", 1.0))

        if gate is not None:
            image_bias = layer.router.bias_vl
            self.mega_gate(
                x_win,
                gate.weight,
                self.topk,
                False,
                0,
                layer.router.routed_scaling_factor * routed_scale,
                0,
                bias=gate.e_score_correction_bias,
                image_bias=image_bias,
                image_token_mask=image_token_mask if image_bias is not None else None,
                out=(routed_ids_i64, routed_weights),
            )
            # bf16_mega_gate requires int64 out[0], while tp_megamoe requires int32.
            # Copy in-place between pre-allocated scratch buffers so ACLGraph stays capture-safe.
            routed_ids.copy_(routed_ids_i64)
        else:
            assert topk_ids_win is not None and topk_weights_win is not None
            routed_ids.copy_(topk_ids_win)
            if routed_scale == 1.0:
                routed_weights.copy_(topk_weights_win)
            else:
                torch.mul(topk_weights_win, routed_scale, out=routed_weights)

        w2_sf_data = layer.w2_weight_scale.data
        w2_sf_3d = w2_sf_data.reshape(w2_sf_data.shape[0], 20, 1280) if w2_sf_data.ndim == 4 else w2_sf_data

        self.kernel(
            activation,
            scale,
            routed_ids,
            routed_weights,
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            w2_sf_3d,
            self.shared_w13.data,
            self.shared_w13_sf.data,
            self.shared_w2.data,
            self.shared_w2_sf.data,
            self.scratch.work_buf,
            self.scratch.meta_buf,
            peer_ptrs=self.scratch.peer_ptrs,
            rank_idx=self.scratch.rank_idx,
            num_ranks=self.scratch.num_ranks,
            max_tokens=self.scratch.kernel_max_tokens,
            activation_clamp=self.activation_clamp,
            routed_scale=1.0,
            out=out_win,
        )

    def apply(
        self,
        layer: Any,
        x: torch.Tensor,
        topk_weights: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        *,
        gate: Any = None,
        prequantized_mx: tuple[torch.Tensor, ...] | None = None,
        image_token_mask: torch.Tensor | None = None,
    ):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        out = torch.empty((count, self.hidden), dtype=torch.bfloat16, device=x.device)
        if count == 0:
            return FusedExpertsResult(routed_out=out)

        if count <= self.kernel_max_tokens:
            self._run_window(
                layer,
                x,
                topk_weights,
                topk_ids,
                gate=gate,
                prequantized_mx=prequantized_mx,
                image_token_mask=image_token_mask,
                out_win=out,
            )
            return FusedExpertsResult(routed_out=out)

        # Chunked fallback when count > kernel_max_tokens (e.g. non-chunked prefill or large profile batch).
        step = self.kernel_max_tokens
        for start in range(0, count, step):
            end = min(start + step, count)
            mask_win = image_token_mask[start:end] if image_token_mask is not None else None
            wts_win = topk_weights[start:end] if topk_weights is not None else None
            ids_win = topk_ids[start:end] if topk_ids is not None else None
            self._run_window(
                layer,
                x[start:end],
                wts_win,
                ids_win,
                gate=gate,
                prequantized_mx=None,
                image_token_mask=mask_win,
                out_win=out[start:end],
            )
        return FusedExpertsResult(routed_out=out)
