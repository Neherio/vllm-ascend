# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Ascend 950DT (dav-3510) SHMEM/UBMEM low-latency DP collective fusion for
# DeepSeek-V4.1 CASE=M (EP=0, DP<=8):
#   - P3-2 (fused): Fused MXFP8+TopK UBMEM P2P AllGather + Unpack/Sort/Gather (`symm_ag_dispatch`)
#   - P3-2 (legacy): Fused MXFP8+TopK Pack + UBMEM P2P AllGather (`symm_pack_allgather`)
#   - P3-1: Fused Unpermute + UBMEM P2P ReduceScatter (+ Shared Add) (`symm_unpermute_reduce_scatter`)
#
# Strictly gated to DeepSeek-V4.1 + EP=0 + DP in [2, 8] + non-SP + PCP=1.
# Disable toggles:
#   - VLLM_ASCEND_DISABLE_SYMM_COMM=1         (disables all P3 kernels)
#   - VLLM_ASCEND_DISABLE_SYMM_AG=1           (disables P3-2 both fused and legacy)
#   - VLLM_ASCEND_DISABLE_SYMM_AG_DISPATCH=1  (disables fused symm_ag_dispatch, falls back to P3-2+Triton)
#   - VLLM_ASCEND_ENABLE_SYMM_AG_FUSED_QUANT=1  (opt-in: enables fused bf16->MXFP8 quant inside symm_ag_dispatch; default OFF)
#   - VLLM_ASCEND_DISABLE_SYMM_RS=1           (disables P3-1 only)
#   - VLLM_ASCEND_DISABLE_SYMM_FUSED_SHARED=1 (disables early S135 + P3-1 fused_shared)

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ops.triton.moe_init_routing_triton import is_dsv41_model

logger = logging.getLogger(__name__)

DEFAULT_MAX_M_PAD = 64
_MAX_SYMM_RANKS = 8
_MAX_SYMM_HIDDEN = 5120
_MAX_SYMM_TOPK = 16
_MAX_SYMM_EXPERTS = 512
_MAX_SYMM_AG_DISP_PAIRS = 3072

_DISABLE_SYMM_COMM = os.environ.get("VLLM_ASCEND_DISABLE_SYMM_COMM", "0") == "1"
_DISABLE_SYMM_AG = _DISABLE_SYMM_COMM or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_AG", "0") == "1"
_DISABLE_SYMM_AG_DISPATCH = (
    _DISABLE_SYMM_AG or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_AG_DISPATCH", "0") == "1"
)
_ENABLE_SYMM_AG_FUSED_QUANT = (
    not _DISABLE_SYMM_AG_DISPATCH
    and os.environ.get("VLLM_ASCEND_ENABLE_SYMM_AG_FUSED_QUANT", "0") == "1"
    and os.environ.get("VLLM_ASCEND_DISABLE_SYMM_AG_FUSED_QUANT", "0") != "1"
)
_DISABLE_SYMM_AG_FUSED_QUANT = not _ENABLE_SYMM_AG_FUSED_QUANT
_DISABLE_SYMM_RS = _DISABLE_SYMM_COMM or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_RS", "0") == "1"
_DISABLE_SYMM_FUSED_SHARED = (
    _DISABLE_SYMM_RS or os.environ.get("VLLM_ASCEND_DISABLE_SYMM_FUSED_SHARED", "0") == "1"
)

_DIR = os.path.dirname(os.path.abspath(__file__))
_AG_BIN = os.path.join(_DIR, "symm_pack_allgather_kernel.o")
_AG_DISP_BIN = os.path.join(_DIR, "symm_ag_dispatch_kernel.o")
_RS_BIN = os.path.join(_DIR, "symm_unpermute_rs_add_kernel.o")

_AG_EXT: Any = None
_AG_DISP_EXT: Any = None
_RS_EXT: Any = None
_EXT_LOAD_FAILED: bool = False
_LOGGED_AG_HIT: bool = False
_LOGGED_AG_DISP_HIT: bool = False
_LOGGED_AG_DISP_BF16_HIT: bool = False
_LOGGED_RS_HIT: bool = False
_LOGGED_RS_FUSED_SHARED_HIT: bool = False


@dataclass(frozen=True)
class SymmCommContext:
    rank_idx: int
    num_ranks: int
    max_m_pad: int
    hidden: int
    top_k: int
    row_bytes: int
    handle: Any  # deep_gemm._C.SymmBuffer owner (process-lifetime lease)
    ag_peer_ptrs: list[int]
    rs_peer_ptrs: list[int]
    ag_disp_peer_ptrs: list[int] | None = None


def _load_extensions() -> tuple[Any, Any, Any] | None:
    global _AG_EXT, _AG_DISP_EXT, _RS_EXT, _EXT_LOAD_FAILED
    if _AG_EXT is not None and _RS_EXT is not None:
        return _AG_EXT, _AG_DISP_EXT, _RS_EXT
    if _EXT_LOAD_FAILED:
        return None
    try:
        from vllm_ascend.ops.fused_moe.symm_comm import (
            _symm_pack_allgather_ext as ag_ext,
            _symm_unpermute_rs_add_ext as rs_ext,
        )

        ag_ext.load_kernel(_AG_BIN)
        rs_ext.load_kernel(_RS_BIN)
        ag_disp_ext: Any = None
        if not _DISABLE_SYMM_AG_DISPATCH:
            try:
                from vllm_ascend.ops.fused_moe.symm_comm import (
                    _symm_ag_dispatch_ext as _disp_ext,
                )

                _disp_ext.load_kernel(_AG_DISP_BIN)
                ag_disp_ext = _disp_ext
            except Exception as disp_exc:
                logger.warning(
                    "DSV4.1 symm_ag_dispatch disabled (falling back to symm_pack_allgather): %s",
                    disp_exc,
                )
        _AG_EXT = ag_ext
        _AG_DISP_EXT = ag_disp_ext
        _RS_EXT = rs_ext
        return _AG_EXT, _AG_DISP_EXT, _RS_EXT
    except Exception as exc:
        _EXT_LOAD_FAILED = True
        logger.warning("DSV4.1 symm_comm disabled: failed to load Ascend C extensions: %s", exc)
        return None


def _is_static_topology_eligible(
    moe_config: Any,
    *,
    hidden: int,
    top_k: int,
) -> bool:
    if not is_dsv41_model():
        return False
    if moe_config is None:
        return False
    if (
        getattr(moe_config, "ep_size", 0) != 1
        or getattr(moe_config, "dp_size", 1) <= 1
        or getattr(moe_config, "dp_size", 0) > _MAX_SYMM_RANKS
        or getattr(moe_config, "pcp_size", 1) > 1
        or getattr(moe_config, "is_sequence_parallel", False)
    ):
        return False
    if hidden <= 0 or hidden > _MAX_SYMM_HIDDEN or (hidden % 1024) != 0:
        return False
    if top_k < 1 or top_k > _MAX_SYMM_TOPK:
        return False
    return True


def ensure_symm_comm_initialized(
    moe_config: Any,
    *,
    max_m_pad: int = DEFAULT_MAX_M_PAD,
) -> SymmCommContext | None:
    """Eagerly allocate and cache a combined UBMEM SymmBuffer for AG + RS.

    Must be called during model construction (before ACLGraph capture) in
    lockstep across all DP ranks. Returns None on ineligible configs or errors.
    """
    if _DISABLE_SYMM_AG and _DISABLE_SYMM_RS:
        return None
    hidden = int(getattr(moe_config, "hidden_dim", 0))
    top_k = int(getattr(moe_config, "experts_per_token", 0))
    if not _is_static_topology_eligible(moe_config, hidden=hidden, top_k=top_k):
        return None

    dp_group = getattr(moe_config, "dp_group", None)
    device_group = getattr(dp_group, "device_group", None) if dp_group is not None else None
    if device_group is None:
        return None

    cache: dict[tuple[int, int, int], SymmCommContext | None] = getattr(dp_group, "_dsv41_symm_comm_cache", None)
    if cache is None:
        cache = {}
        dp_group._dsv41_symm_comm_cache = cache

    key = (max_m_pad, hidden, top_k)
    if key in cache:
        return cache[key]

    exts = _load_extensions()
    if exts is None:
        cache[key] = None
        return None
    ag_ext, ag_disp_ext, rs_ext = exts

    try:
        from vllm_ascend.third_party.deep_gemm import _C as dg_C

        rank_idx = int(device_group.rank())
        num_ranks = int(device_group.size())
        if num_ranks != int(moe_config.dp_size) or num_ranks <= 1 or num_ranks > _MAX_SYMM_RANKS:
            cache[key] = None
            return None

        # Ensure the HCCL device group is initialized before UBMEM registration.
        if not getattr(dp_group, "_dsv41_symm_hccl_probed", False):
            probe = torch.ones(1, dtype=torch.float32, device=torch.device("npu"))
            dist.all_reduce(probe, group=device_group)
            torch.npu.synchronize()
            dp_group._dsv41_symm_hccl_probed = True

        ag_bytes = int(ag_ext.get_symm_ag_buffer_bytes(num_ranks, max_m_pad, hidden, top_k))
        ag_disp_bytes = (
            int(ag_disp_ext.get_symm_ag_dispatch_buffer_bytes(num_ranks, max_m_pad, hidden, top_k))
            if ag_disp_ext is not None
            else 0
        )
        ag_region_bytes = max(ag_bytes, ag_disp_bytes)
        rs_bytes = int(rs_ext.get_symm_buffer_bytes(num_ranks, max_m_pad, hidden))
        ag_aligned = ((ag_region_bytes + 4095) // 4096) * 4096
        total_bytes = ag_aligned + rs_bytes
        row_bytes = int(ag_ext.compute_row_bytes(hidden, top_k))

        hccl_comm_name = device_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank_idx)
        handle = dg_C.SymmBuffer(rank_idx, num_ranks, hccl_comm_name, total_bytes)
        torch.npu.synchronize()
        dist.barrier(device_group)

        base_ptrs = [int(p) for p in handle.buffer_ptrs]
        ctx = SymmCommContext(
            rank_idx=rank_idx,
            num_ranks=num_ranks,
            max_m_pad=max_m_pad,
            hidden=hidden,
            top_k=top_k,
            row_bytes=row_bytes,
            handle=handle,
            ag_peer_ptrs=base_ptrs,
            rs_peer_ptrs=[p + ag_aligned for p in base_ptrs],
            ag_disp_peer_ptrs=base_ptrs if ag_disp_ext is not None else None,
        )
        cache[key] = ctx
        print(
            f"[SYMM_COMM] INITIALIZED rank={rank_idx}/{num_ranks} max_m_pad={max_m_pad} "
            f"H={hidden} K={top_k} total_mib={total_bytes / (1024 * 1024):.2f} "
            f"ag_dispatch={ag_disp_ext is not None}",
            flush=True,
        )
        return ctx
    except Exception as exc:
        logger.warning("DSV4.1 symm_comm init failed, falling back to HCCL: %s", exc)
        cache[key] = None
        return None


def _lookup_symm_comm(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    m_pad: int,
    max_m_pad: int = DEFAULT_MAX_M_PAD,
) -> SymmCommContext | None:
    if m_pad <= 0 or m_pad > max_m_pad:
        return None
    if not _is_static_topology_eligible(moe_config, hidden=hidden_dim, top_k=top_k):
        return None
    dp_group = getattr(moe_config, "dp_group", None)
    if dp_group is None:
        return None
    cache = getattr(dp_group, "_dsv41_symm_comm_cache", None)
    if not cache:
        return None
    return cache.get((max_m_pad, hidden_dim, top_k))


def get_symm_comm_for_ag(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    m_pad: int,
) -> SymmCommContext | None:
    if _DISABLE_SYMM_AG or _AG_EXT is None:
        return None
    return _lookup_symm_comm(moe_config, hidden_dim=hidden_dim, top_k=top_k, m_pad=m_pad)


def get_symm_comm_for_ag_dispatch(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    num_experts: int,
    m_pad: int,
) -> SymmCommContext | None:
    if _DISABLE_SYMM_AG_DISPATCH or _AG_DISP_EXT is None:
        return None
    if num_experts <= 0 or num_experts > _MAX_SYMM_EXPERTS:
        return None
    ctx = _lookup_symm_comm(moe_config, hidden_dim=hidden_dim, top_k=top_k, m_pad=m_pad)
    if ctx is None or ctx.ag_disp_peer_ptrs is None:
        return None
    if ctx.num_ranks * m_pad * top_k > _MAX_SYMM_AG_DISP_PAIRS:
        return None
    return ctx


def is_symm_fused_shared_enabled() -> bool:
    return not _DISABLE_SYMM_FUSED_SHARED and _RS_EXT is not None


def get_symm_comm_for_rs(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    m_pad: int,
) -> SymmCommContext | None:
    if _DISABLE_SYMM_RS or _RS_EXT is None:
        return None
    return _lookup_symm_comm(moe_config, hidden_dim=hidden_dim, top_k=top_k, m_pad=m_pad)


def symm_pack_mxfp8_topk_allgather(
    ctx: SymmCommContext,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    m_pad: int,
    *,
    prequantized_mx: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Fused MXFP8+TopK pack + UBMEM P2P AllGather (P3-2)."""
    global _LOGGED_AG_HIT
    if prequantized_mx is not None:
        x_fp8, x_sf = prequantized_mx
    else:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
    if not x_fp8.is_contiguous():
        x_fp8 = x_fp8.contiguous()
    if not x_sf.is_contiguous():
        x_sf = x_sf.contiguous()
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    packed_global = torch.empty(
        (ctx.num_ranks * m_pad, ctx.row_bytes // 2),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    _AG_EXT.symm_pack_allgather(
        x_fp8,
        x_sf,
        topk_ids,
        topk_weights,
        packed_global,
        ctx.ag_peer_ptrs,
        ctx.rank_idx,
        ctx.num_ranks,
        m_pad,
        ctx.max_m_pad,
    )
    if not _LOGGED_AG_HIT:
        _LOGGED_AG_HIT = True
        print(
            f"[SYMM_PACK_ALLGATHER] ENABLED rank={ctx.rank_idx}/{ctx.num_ranks} "
            f"m_loc={hidden_states.shape[0]} m_pad={m_pad} H={ctx.hidden} K={ctx.top_k}",
            flush=True,
        )
    return packed_global


def is_symm_ag_fused_quant_enabled() -> bool:
    return not _DISABLE_SYMM_AG_FUSED_QUANT


def can_use_symm_ag_fused_quant(
    moe_config: Any,
    *,
    hidden_dim: int,
    top_k: int,
    num_experts: int,
    m_pad: int,
) -> bool:
    if _DISABLE_SYMM_AG_FUSED_QUANT or (hidden_dim % 1024) != 0:
        return False
    return (
        get_symm_comm_for_ag_dispatch(
            moe_config,
            hidden_dim=hidden_dim,
            top_k=top_k,
            num_experts=num_experts,
            m_pad=m_pad,
        )
        is not None
    )


def symm_ag_dispatch(
    ctx: SymmCommContext,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    m_pad: int,
    *,
    num_experts: int,
    prequantized_mx: tuple[torch.Tensor, torch.Tensor] | None = None,
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused (optional bf16->MXFP8) + TopK UBMEM P2P AllGather + SIMD Stable Sort + 1-Read-K-Write Gather."""
    global _LOGGED_AG_DISP_HIT, _LOGGED_AG_DISP_BF16_HIT
    assert ctx.ag_disp_peer_ptrs is not None
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    m_glob = ctx.num_ranks * m_pad
    n = m_glob * ctx.top_k
    device = hidden_states.device
    sorted_x = torch.empty((n, ctx.hidden), dtype=torch.float8_e4m3fn, device=device)
    dyn_scale = torch.empty((n, ctx.hidden // 32), dtype=torch.float8_e8m0fnu, device=device)
    expanded_row_idx = torch.empty((n,), dtype=torch.int32, device=device)
    expert_tokens = torch.empty((num_experts,), dtype=torch.int64, device=device)
    topk_weights_bf16 = torch.empty((m_glob, ctx.top_k), dtype=torch.bfloat16, device=device)

    if (
        prequantized_mx is None
        and not _DISABLE_SYMM_AG_FUSED_QUANT
        and hidden_states.dtype == torch.bfloat16
        and (ctx.hidden % 1024) == 0
    ):
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        _AG_DISP_EXT.symm_ag_dispatch_bf16(
            hidden_states,
            topk_ids,
            topk_weights,
            sorted_x,
            dyn_scale,
            expanded_row_idx,
            expert_tokens,
            topk_weights_bf16,
            ctx.ag_disp_peer_ptrs,
            ctx.rank_idx,
            ctx.num_ranks,
            m_pad,
            num_experts,
            ctx.max_m_pad,
            scale_alg,
        )
        if not _LOGGED_AG_DISP_BF16_HIT:
            _LOGGED_AG_DISP_BF16_HIT = True
            print(
                f"[SYMM_AG_DISPATCH_BF16] ENABLED rank={ctx.rank_idx}/{ctx.num_ranks} "
                f"m_loc={hidden_states.shape[0]} m_pad={m_pad} H={ctx.hidden} K={ctx.top_k} "
                f"E={num_experts} scale_alg={scale_alg}",
                flush=True,
            )
        return sorted_x, expanded_row_idx, expert_tokens, dyn_scale, topk_weights_bf16

    if prequantized_mx is not None:
        x_fp8, x_sf = prequantized_mx
    else:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            hidden_states,
            dst_type=torch.float8_e4m3fn,
            scale_alg=scale_alg,
        )
    if not x_fp8.is_contiguous():
        x_fp8 = x_fp8.contiguous()
    if not x_sf.is_contiguous():
        x_sf = x_sf.contiguous()

    _AG_DISP_EXT.symm_ag_dispatch(
        x_fp8,
        x_sf,
        topk_ids,
        topk_weights,
        sorted_x,
        dyn_scale,
        expanded_row_idx,
        expert_tokens,
        topk_weights_bf16,
        ctx.ag_disp_peer_ptrs,
        ctx.rank_idx,
        ctx.num_ranks,
        m_pad,
        num_experts,
        ctx.max_m_pad,
    )
    if not _LOGGED_AG_DISP_HIT:
        _LOGGED_AG_DISP_HIT = True
        print(
            f"[SYMM_AG_DISPATCH] ENABLED rank={ctx.rank_idx}/{ctx.num_ranks} "
            f"m_loc={hidden_states.shape[0]} m_pad={m_pad} H={ctx.hidden} K={ctx.top_k} E={num_experts}",
            flush=True,
        )
    return sorted_x, expanded_row_idx, expert_tokens, dyn_scale, topk_weights_bf16


def symm_unpermute_reduce_scatter(
    ctx: SymmCommContext,
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    *,
    m_pad: int,
    m_loc: int,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Unpermute + UBMEM P2P ReduceScatter (+ optional Shared Add) (P3-1)."""
    global _LOGGED_RS_HIT, _LOGGED_RS_FUSED_SHARED_HIT
    if not permuted_tokens.is_contiguous():
        permuted_tokens = permuted_tokens.contiguous()
    if not sorted_indices.is_contiguous():
        sorted_indices = sorted_indices.contiguous()
    if not probs.is_contiguous():
        probs = probs.contiguous()
    if shared_out is not None and not shared_out.is_contiguous():
        shared_out = shared_out.contiguous()

    output = torch.empty((m_loc, ctx.hidden), dtype=torch.bfloat16, device=permuted_tokens.device)
    _RS_EXT.symm_unpermute_reduce_scatter_add(
        permuted_tokens,
        sorted_indices,
        probs,
        shared_out,
        output,
        ctx.rs_peer_ptrs,
        ctx.rank_idx,
        ctx.num_ranks,
        m_pad,
        ctx.max_m_pad,
    )
    fused_shared = shared_out is not None
    if (fused_shared and not _LOGGED_RS_FUSED_SHARED_HIT) or (not fused_shared and not _LOGGED_RS_HIT):
        if fused_shared:
            _LOGGED_RS_FUSED_SHARED_HIT = True
        else:
            _LOGGED_RS_HIT = True
        print(
            f"[SYMM_UNPERMUTE_RS] ENABLED rank={ctx.rank_idx}/{ctx.num_ranks} "
            f"m_loc={m_loc} m_pad={m_pad} H={ctx.hidden} K={ctx.top_k} fused_shared={fused_shared}",
            flush=True,
        )
    return output
