# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Generic FlashInfer single-operator W4A8-MXFP4 TP-MoE backend on Ascend 950.

Fuses DynamicMXQuant + UB routing/permute + GMM1 + (Clipped)SwiGLU + MXQuant
+ GMM2 + weighted unpermute + optional 2-shot UBMEM AllReduce into a single
``flashinfer.tp_moe`` kernel call for pure tensor-parallel MoE (EP=1, DP=1).

Selection is strictly capability- and shape-driven with zero model-specific
assumptions. When symmetric UBMEM buffers are unavailable (or when the batch
exceeds ``symm_max_tokens``, e.g. during Prefill), the backend runs local
full-fusion (``peer_ptrs=None``) in chunked slices and leaves the final
AllReduce to vLLM's standard HCCL path.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend import envs
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput

MIN_HIDDEN_SIZE = 256
MAX_HIDDEN_SIZE = 8192
HIDDEN_ALIGN = 256
MIN_INTER_SIZE = 32
MAX_INTER_SIZE = 2048
INTER_ALIGN = 32
MIN_EXPERTS = 1
MAX_EXPERTS = 1024
MIN_TOP_K = 1
MAX_TOP_K = 32
MAX_PAIRS_PER_CALL = 16384
SYMM_SUPPORTED_TP_SIZES = (2, 4, 8)
DEFAULT_SYMM_MAX_TOKENS = 256
MAX_SYMM_MAX_TOKENS = 512

# Per-(device, num_n1_blocks) persistent scratch buffers shared across layers
# executing sequentially on the same NPU stream.
_SCRATCH_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}

# Per-(tp_group_id, symm_max_tokens, hidden_size) UBMEM symmetric buffers.
_SYMM_BUFFER_CACHE: dict[tuple[int, int, int], tuple[Any, list[int]]] = {}


def _load_flashinfer_tp_moe():
    """Return ``(tp_moe_fn, min_workspace_bytes, min_symm_buffer_bytes)`` or None."""
    try:
        import flashinfer
        from flashinfer.operators.fused_moe.tp_moe.operator import (
            min_symm_buffer_bytes,
            min_workspace_bytes,
        )
    except Exception:
        return None
    op = getattr(flashinfer, "tp_moe", None)
    if not callable(op):
        return None
    return op, min_workspace_bytes, min_symm_buffer_bytes


def is_flashinfer_tp_moe_available() -> bool:
    """Return True when the ``flashinfer.tp_moe`` operator is importable."""
    return _load_flashinfer_tp_moe() is not None


def _try_get_vllm_config():
    try:
        return get_current_vllm_config()
    except Exception:
        return None


def _try_get_ascend_config():
    try:
        return get_ascend_config()
    except Exception:
        return None


def _activation_is_silu(activation: Any) -> bool:
    val = getattr(activation, "value", activation)
    return val == "silu"


def can_use_tp_fused_moe_shape(layer: torch.nn.Module, intermediate_size_per_partition: int) -> bool:
    """Generic capability & shape check usable before checkpoint weights load.

    Used both by ``validate_weight_shapes`` (to relax the legacy ``I % 64 == 0``
    check to ``I % 32 == 0`` on Ascend 950) and as the first stage of
    ``should_use_tp_fused_moe``.
    """
    if not envs.VLLM_ASCEND_ENABLE_TP_FUSED_MOE:
        return False
    if not is_950():
        return False
    if not is_flashinfer_tp_moe_available():
        return False

    moe_config = getattr(layer, "moe_config", None)
    if moe_config is None:
        return False

    if getattr(moe_config, "ep_size", 1) != 1:
        return False
    if getattr(moe_config, "dp_size", 1) != 1:
        return False
    if getattr(moe_config, "pcp_size", 1) != 1:
        return False
    if getattr(moe_config, "is_sequence_parallel", False):
        return False
    if getattr(moe_config, "deepgemm_mega_moe", False):
        return False
    if getattr(moe_config, "enable_eplb", False):
        return False
    if getattr(moe_config, "is_lora_enabled", False):
        return False
    if getattr(layer, "_ascend_moe_lora_context", None) is not None:
        return False
    if getattr(layer, "apply_router_weight_on_input", False):
        return False

    activation = getattr(moe_config, "activation", getattr(layer, "activation", MoEActivation.SILU))
    if not _activation_is_silu(activation):
        return False

    in_dtype = getattr(moe_config, "in_dtype", None)
    if in_dtype is not None and in_dtype != torch.bfloat16:
        return False

    vllm_config = _try_get_vllm_config()
    if vllm_config is not None:
        if getattr(vllm_config, "lora_config", None) is not None:
            return False
        parallel_config = getattr(vllm_config, "parallel_config", None)
        if parallel_config is not None and getattr(parallel_config, "enable_eplb", False):
            return False

    if (
        intermediate_size_per_partition < MIN_INTER_SIZE
        or intermediate_size_per_partition > MAX_INTER_SIZE
        or intermediate_size_per_partition % INTER_ALIGN != 0
    ):
        return False

    hidden_size = getattr(moe_config, "hidden_dim", None) or getattr(layer, "hidden_size", None)
    if hidden_size is not None and (
        hidden_size < MIN_HIDDEN_SIZE or hidden_size > MAX_HIDDEN_SIZE or hidden_size % HIDDEN_ALIGN != 0
    ):
        return False

    num_experts = getattr(moe_config, "num_local_experts", None) or getattr(moe_config, "num_experts", None)
    if num_experts is not None and (num_experts < MIN_EXPERTS or num_experts > MAX_EXPERTS):
        return False

    top_k = getattr(moe_config, "experts_per_token", None) or getattr(layer, "top_k", None)
    if top_k is not None and (top_k < MIN_TOP_K or top_k > MAX_TOP_K):
        return False

    return True


def should_use_tp_fused_moe(layer: torch.nn.Module) -> bool:
    """Return True when ``layer`` should be converted to ``TpFusedMoEExperts``."""
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    w13_sf = getattr(layer, "w13_weight_scale", None)
    w2_sf = getattr(layer, "w2_weight_scale", None)
    if w13 is None or w2 is None or w13_sf is None or w2_sf is None:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or w13_sf.ndim != 3 or w2_sf.ndim != 3:
        return False
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        return False
    if w13_sf.dtype != torch.uint8 or w2_sf.dtype != torch.uint8:
        return False

    num_experts, two_inter, half_hidden = w13.shape
    if two_inter % 2 != 0:
        return False
    inter = two_inter // 2
    hidden = half_hidden * 2

    if tuple(w2.shape) != (num_experts, hidden, inter // 2):
        return False
    if tuple(w13_sf.shape) != (num_experts, two_inter, hidden // 32):
        return False
    if tuple(w2_sf.shape) != (num_experts, hidden, inter // 32):
        return False

    if (
        hidden < MIN_HIDDEN_SIZE
        or hidden > MAX_HIDDEN_SIZE
        or hidden % HIDDEN_ALIGN != 0
        or num_experts < MIN_EXPERTS
        or num_experts > MAX_EXPERTS
    ):
        return False

    return can_use_tp_fused_moe_shape(layer, inter)


def _scale_fp4_weight_sf_plus6_u8(sf_u8: torch.Tensor) -> torch.Tensor:
    """Shift UE8M0 scale exponents by +6 (saturated for NaN=255) for A5 FP4 MMA."""
    exp = sf_u8.view(torch.uint8)
    return torch.where(exp == 255, exp, exp + 6)


def transform_w4a8_mxfp4_weights_k32_nz(
    w13_nd: torch.Tensor,
    w13_sf_nd: torch.Tensor,
    w2_nd: torch.Tensor,
    w2_sf_nd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack checkpoint ND W4A8-MXFP4 weights and UE8M0 scales into K32-NZ layout.

    Supports arbitrary ``H % 256 == 0`` (``256 <= H <= 8192``) and
    ``I % 32 == 0`` (``32 <= I <= 2048``), including odd-K32 half-tails
    (``I % 64 == 32``) via ``0x7F`` scale padding.
    """
    num_experts, two_inter, half_hidden = w13_nd.shape
    inter = two_inter // 2
    hidden = half_hidden * 2
    if hidden % HIDDEN_ALIGN != 0 or inter % INTER_ALIGN != 0:
        raise ValueError(
            f"K32-NZ weight packing requires H % {HIDDEN_ALIGN} == 0 and "
            f"I % {INTER_ALIGN} == 0, got H={hidden}, I={inter}."
        )

    hg = hidden // 64
    full_n1 = inter // 64
    has_half = (inter % 64) == 32
    num_n1_blocks = (inter + 63) // 64
    num_n2_blocks = hidden // 256
    k2_groups = inter // 32

    gate = w13_nd[:, :inter, :]
    up = w13_nd[:, inter:, :]
    w13_parts = []
    if full_n1 > 0:
        g_full = gate[:, : full_n1 * 64, :].reshape(num_experts, full_n1, 64, half_hidden)
        u_full = up[:, : full_n1 * 64, :].reshape(num_experts, full_n1, 64, half_hidden)
        w13_full = (
            torch.stack((g_full, u_full), dim=2)
            .reshape(num_experts, full_n1, 128, half_hidden // 16, 16)
            .transpose(-3, -2)
            .contiguous()
        )
        w13_parts.append(w13_full.reshape(num_experts, -1))
    if has_half:
        w13_tail = (
            torch.cat((gate[:, full_n1 * 64 :, :], up[:, full_n1 * 64 :, :]), dim=1)
            .reshape(num_experts, 64, half_hidden // 16, 16)
            .transpose(-3, -2)
            .contiguous()
        )
        w13_parts.append(w13_tail.reshape(num_experts, -1))
    w13_nz = torch.cat(w13_parts, dim=1).contiguous().view(num_experts, two_inter, half_hidden)

    w13_sf_i16 = _scale_fp4_weight_sf_plus6_u8(w13_sf_nd).contiguous().view(torch.int16)
    sf_g = w13_sf_i16[:, :inter, :]
    sf_u = w13_sf_i16[:, inter:, :]
    sf_parts = []
    if full_n1 > 0:
        sf_full = (
            torch.stack(
                (
                    sf_g[:, : full_n1 * 64, :].reshape(num_experts, full_n1, 64, hg),
                    sf_u[:, : full_n1 * 64, :].reshape(num_experts, full_n1, 64, hg),
                ),
                dim=2,
            )
            .reshape(num_experts, full_n1, 128, hg)
            .transpose(-1, -2)
            .contiguous()
        )
        sf_parts.append(sf_full.reshape(num_experts, -1))
    if has_half:
        sf_tail = (
            torch.cat((sf_g[:, full_n1 * 64 :, :], sf_u[:, full_n1 * 64 :, :]), dim=1)
            .transpose(-1, -2)
            .contiguous()
        )
        sf_parts.append(sf_tail.reshape(num_experts, -1))
    w13_sf_nz = torch.cat(sf_parts, dim=1).contiguous().view(num_experts, two_inter, hg)

    w2_nz = (
        w2_nd.reshape(num_experts, num_n2_blocks, 256, k2_groups, 16)
        .transpose(-3, -2)
        .contiguous()
        .view(num_experts, hidden, inter // 2)
    )

    w2_sf_p6 = _scale_fp4_weight_sf_plus6_u8(w2_sf_nd)
    if has_half:
        pad_byte = torch.full((num_experts, hidden, 1), 0x7F, dtype=torch.uint8, device=w2_sf_nd.device)
        w2_sf_u8 = torch.cat((w2_sf_p6, pad_byte), dim=-1).contiguous()
    else:
        w2_sf_u8 = w2_sf_p6.contiguous()
    w2_sf_nz = (
        w2_sf_u8.view(torch.int16)
        .reshape(num_experts, num_n2_blocks, 256, num_n1_blocks)
        .transpose(-1, -2)
        .contiguous()
        .reshape(num_experts, num_n2_blocks, num_n1_blocks * 256)
    )
    if w13_nz.device.type == "npu":
        import torch_npu

        # Intermediate 5D contiguous ops on NPU can inherit ACL_FORMAT_NCDHW;
        # flashinfer.tp_moe requires explicit ACL_FORMAT_ND (format=2).
        w13_nz = torch_npu.npu_format_cast(w13_nz, 2)
        w13_sf_nz = torch_npu.npu_format_cast(w13_sf_nz, 2)
        w2_nz = torch_npu.npu_format_cast(w2_nz, 2)
        w2_sf_nz = torch_npu.npu_format_cast(w2_sf_nz, 2)
    return w13_nz, w13_sf_nz, w2_nz, w2_sf_nz


def _resolve_symm_max_tokens() -> int:
    vllm_config = _try_get_vllm_config()
    if vllm_config is not None:
        scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
        max_batched = getattr(scheduler_cfg, "max_num_batched_tokens", None)
        if isinstance(max_batched, int) and max_batched > 0:
            return min(max_batched, DEFAULT_SYMM_MAX_TOKENS, MAX_SYMM_MAX_TOKENS)
    return DEFAULT_SYMM_MAX_TOKENS


def _get_or_create_symm_buffer(
    tp_group: Any,
    hidden_size: int,
    symm_max_tokens: int,
    min_symm_buffer_bytes_fn: Any,
) -> tuple[Any, list[int]] | None:
    """Lazily allocate a shared UBMEM symmetric buffer across the TP group."""
    tp_size = tp_group.world_size
    if tp_size not in SYMM_SUPPORTED_TP_SIZES:
        return None
    if hidden_size % (128 * tp_size) != 0:
        return None

    ascend_config = _try_get_ascend_config()
    if ascend_config is not None:
        rl_config = getattr(ascend_config, "rl_config", None)
        if rl_config is not None and getattr(rl_config, "enabled", False) and getattr(
            rl_config, "sleep_mode_extra_cleanup", False
        ):
            logger.info_once(
                "Disabling TP-Fused-MoE UBMEM symmetric buffer under RL sleep_mode_extra_cleanup; "
                "using local full-fusion with standard HCCL AllReduce."
            )
            return None

    cache_key = (id(tp_group), symm_max_tokens, hidden_size)
    cached = _SYMM_BUFFER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        from deep_gemm._C import SymmBuffer
    except Exception:
        logger.info_once(
            "deep_gemm._C.SymmBuffer is not available; TP-Fused-MoE will run local "
            "full-fusion (peer_ptrs=None) with standard HCCL AllReduce."
        )
        return None

    try:
        device_group = tp_group.device_group
        rank_idx = tp_group.rank_in_group
        backend = device_group._get_backend(torch.device("npu"))
        hccl_comm_name = backend.get_hccl_comm_name(rank_idx)
        num_bytes = int(min_symm_buffer_bytes_fn(symm_max_tokens, hidden_size))
        symm = SymmBuffer(rank_idx, tp_size, hccl_comm_name, num_bytes)
        symm.buffer.zero_()
        dist.barrier(group=device_group)
        peer_ptrs = [int(p) for p in symm.buffer_ptrs]
    except Exception as exc:
        logger.warning_once(
            "Failed to initialize TP-Fused-MoE UBMEM SymmBuffer (%s); "
            "falling back to local full-fusion with standard HCCL AllReduce.",
            exc,
        )
        return None

    _SYMM_BUFFER_CACHE[cache_key] = (symm, peer_ptrs)
    return symm, peer_ptrs


def _get_or_grow_scratch(
    device: torch.device,
    num_n1_blocks: int,
    needed_bytes: int,
) -> torch.Tensor:
    key = (device, num_n1_blocks)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None or buf.numel() < needed_bytes:
        buf = torch.zeros(needed_bytes, dtype=torch.uint8, device=device)
        _SCRATCH_CACHE[key] = buf
    return buf


class TpFusedMoEExperts:
    """Per-layer adapter executing generic ``flashinfer.tp_moe`` on Ascend 950."""

    def __init__(self, layer: torch.nn.Module):
        loaded = _load_flashinfer_tp_moe()
        if loaded is None:
            raise RuntimeError("flashinfer.tp_moe is required to initialize TpFusedMoEExperts.")
        self._tp_moe_op, self._min_workspace_bytes, self._min_symm_buffer_bytes = loaded

        w13 = layer.w13_weight.data
        w13_sf = layer.w13_weight_scale.data
        w2 = layer.w2_weight.data
        w2_sf = layer.w2_weight_scale.data

        self.num_experts = int(w13.shape[0])
        self.inter_size = int(w13.shape[1] // 2)
        self.hidden_size = int(w2.shape[1])
        self.num_n1_blocks = (self.inter_size + 63) // 64
        self.device = w13.device

        moe_config = getattr(layer, "moe_config", None)
        self.top_k = int(getattr(moe_config, "experts_per_token", None) or getattr(layer, "top_k", 8))
        self.activation_clamp = float(getattr(moe_config, "swiglu_limit", 0.0) or 0.0)

        w13_nz, w13_sf_nz, w2_nz, w2_sf_nz = transform_w4a8_mxfp4_weights_k32_nz(w13, w13_sf, w2, w2_sf)
        layer.w13_weight.data = w13_nz
        layer.w13_weight_scale.data = w13_sf_nz
        layer.w2_weight.data = w2_nz
        layer.w2_weight_scale.data = w2_sf_nz
        self.w13 = layer.w13_weight
        self.w13_sf = layer.w13_weight_scale
        self.w2 = layer.w2_weight
        self.w2_sf = layer.w2_weight_scale

        self.symm_max_tokens = _resolve_symm_max_tokens()
        self._symm_handle: Any = None
        self.peer_ptrs: list[int] | None = None
        self.rank_idx: int = 0

        try:
            tp_group = get_tp_group()
        except Exception:
            tp_group = None

        if tp_group is not None and getattr(tp_group, "world_size", 1) in SYMM_SUPPORTED_TP_SIZES:
            symm_entry = _get_or_create_symm_buffer(
                tp_group,
                self.hidden_size,
                self.symm_max_tokens,
                self._min_symm_buffer_bytes,
            )
            if symm_entry is not None:
                self._symm_handle, self.peer_ptrs = symm_entry
                self.rank_idx = int(tp_group.rank_in_group)

        # Pre-allocate scratch for Decode so ACLGraph capture performs zero allocations.
        init_tokens = min(max(self.symm_max_tokens, 64), max(1, MAX_PAIRS_PER_CALL // max(self.top_k, 1)))
        init_bytes = int(
            self._min_workspace_bytes(init_tokens, self.top_k, self.hidden_size, self.inter_size, self.num_experts)
        )
        _get_or_grow_scratch(self.device, self.num_n1_blocks, init_bytes)

        logger.info_once(
            "Enabled generic FlashInfer TP-Fused-MoE (H=%d, I=%d, E=%d, K=%d, clamp=%.2f, ubmem_ar=%s, symm_max_m=%d).",
            self.hidden_size,
            self.inter_size,
            self.num_experts,
            self.top_k,
            self.activation_clamp,
            self.has_symm_buffer,
            self.symm_max_tokens,
        )

    @property
    def has_symm_buffer(self) -> bool:
        return self.peer_ptrs is not None

    def uses_symm_allreduce(self, num_tokens: int | None) -> bool:
        """Return True iff a call with ``num_tokens`` reduces output via UBMEM."""
        if not self.has_symm_buffer or num_tokens is None:
            return False
        return 1 <= num_tokens <= self.symm_max_tokens

    def _run_chunk(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        use_symm: bool,
    ) -> torch.Tensor:
        num_tokens = int(x.shape[0])
        top_k = int(topk_ids.shape[1])
        ws_bytes = int(
            self._min_workspace_bytes(num_tokens, top_k, self.hidden_size, self.inter_size, self.num_experts)
        )
        scratch = _get_or_grow_scratch(x.device, self.num_n1_blocks, ws_bytes)
        return self._tp_moe_op(
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13=self.w13,
            w13_sf=self.w13_sf,
            w2=self.w2,
            w2_sf=self.w2_sf,
            scratch=scratch,
            shared_out=None,
            activation_clamp=self.activation_clamp,
            peer_ptrs=self.peer_ptrs if use_symm else None,
            rank_idx=self.rank_idx if use_symm else 0,
            symm_max_tokens=self.symm_max_tokens if use_symm else 0,
        )

    def apply(self, fused_experts_input: MoEFusedExpertsInput):
        """Execute fused TP-MoE for ``AllGatherCommImpl.fused_experts``."""
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        x = fused_experts_input.hidden_states
        num_tokens = int(x.shape[0])
        if num_tokens == 0:
            return FusedExpertsResult(routed_out=torch.empty_like(x, dtype=torch.bfloat16))

        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        x = x.contiguous()

        topk_ids = fused_experts_input.topk_ids
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.to(torch.int32)
        topk_ids = topk_ids.contiguous()

        topk_weights = fused_experts_input.topk_weights
        if topk_weights.dtype != torch.float32:
            topk_weights = topk_weights.to(torch.float32)
        topk_weights = topk_weights.contiguous()

        top_k = int(topk_ids.shape[1])
        if self.uses_symm_allreduce(num_tokens):
            out = self._run_chunk(x, topk_ids, topk_weights, use_symm=True)
            return FusedExpertsResult(routed_out=out)

        chunk_m = max(1, MAX_PAIRS_PER_CALL // max(top_k, 1))
        if num_tokens <= chunk_m:
            out = self._run_chunk(x, topk_ids, topk_weights, use_symm=False)
            return FusedExpertsResult(routed_out=out)

        out = torch.empty((num_tokens, self.hidden_size), dtype=torch.bfloat16, device=x.device)
        for start in range(0, num_tokens, chunk_m):
            end = min(start + chunk_m, num_tokens)
            out[start:end] = self._run_chunk(
                x[start:end].contiguous(),
                topk_ids[start:end].contiguous(),
                topk_weights[start:end].contiguous(),
                use_symm=False,
            )
        return FusedExpertsResult(routed_out=out)
