"""Native FlashMLA packed rows on the r148 cache page view."""

from functools import lru_cache

import torch

from vllm_ascend.models.deepseek_v41.flashmla_native.native_vendor import (
    cache_common,
    fused_store_tl,
    load_paged_kv_cache_tl,
    store_kv_cache_tl,
)

V41_FORMAT = cache_common.V41_FORMAT
V41_FP4_FORMAT = cache_common.V41_FP4_FORMAT
fp4_cache_kernel_kwargs = cache_common.fp4_cache_kernel_kwargs
split_kv_cache = cache_common.split_kv_cache


def idle_dp_step():
    from vllm_ascend.worker.v2.attn_utils import ring_state_update_skipped

    return ring_state_update_skipped()


def layout(cache):
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[-2] != 1:
        raise ValueError("FlashMLA cache must be [pages, rows, 1, bytes] in uint8")
    if cache.shape[-1] == V41_FORMAT.bytes_per_token:
        return V41_FORMAT
    if cache.shape[-1] == V41_FP4_FORMAT.bytes_per_token:
        return V41_FP4_FORMAT
    raise ValueError(f"Unsupported FlashMLA row width: {cache.shape[-1]}")


def write(cache, slots, values):
    if values.shape[0] == 0 or idle_dp_step():
        return
    fmt = layout(cache)
    store_kv_cache_tl(fmt, cache.shape[1])(
        values.reshape(-1, fmt.num_elements).contiguous(),
        cache[:, :, 0, :],
        slots.to(torch.int32).contiguous(),
    )


@lru_cache(None)
def _norm_rope_writer(fmt, page_rows, eps, positions_dtype, return_norm):
    return fused_store_tl(
        1,
        512,
        do_norm=True,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=64,
        rope_offset=448,
        positions_dtype={torch.int32: "int32", torch.int64: "int64"}[positions_dtype],
        is_neox=False,
        conjugate=False,
        do_hadamard=False,
        hadamard_scale=1.0,
        cast_fmt=fmt.quantized_dtype,
        num_per_channels=fmt.elements_per_sf,
        round_sf=fmt.sf_format != "e4m3",
        sf_format=fmt.sf_format,
        return_bf16=return_norm,
        bf16_stage="norm" if return_norm else "transform",
        return_quant=False,
        cache_layout=fmt,
        block_size=page_rows,
    )


def fused_norm_rope_write(cache, slots, values, weight, eps, positions, rope_table, *, return_norm=False):
    """Publish native FP8/FP4 KV directly from the strided projection or pooled rows."""
    fmt = layout(cache)
    rows = values.shape[0]
    if slots.dtype != torch.int32 or slots.shape != (rows,) or not slots.is_contiguous():
        raise ValueError("DeepInfer KV store requires one contiguous INT32 slot per input row")
    if positions.shape != (rows,) or not positions.is_contiguous():
        raise ValueError("DeepInfer KV store requires one contiguous position per input row")
    out = values.new_empty((rows, 512)) if return_norm else None
    if rows:
        launch = _norm_rope_writer(fmt, cache.shape[1], eps, positions.dtype, return_norm)
        launch(values, weight, positions, rope_table, None, out, None, None, cache[:, :, 0, :], slots)
    return out


@lru_cache(None)
def warmup_fused_norm_rope_write(width, page_rows, eps, positions_dtype, *, return_norm=False, max_rows=None):
    """Compile the vendor's row-count schedules before FULL capture on this worker."""
    device = torch.device("npu", torch.npu.current_device())
    page = torch.empty((1, page_rows, 1, width), dtype=torch.uint8, device=device)
    weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    table = torch.zeros((1, 64), dtype=torch.float32, device=device)
    schedules = (1, 512, 8192) if width == V41_FP4_FORMAT.bytes_per_token else (1, 512)
    for rows in schedules:
        if max_rows is not None and rows > max_rows:
            break
        slots = torch.full((rows,), -1, dtype=torch.int32, device=device)
        pos = torch.zeros(rows, dtype=positions_dtype, device=device)
        x = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
        fused_norm_rope_write(page, slots, x, weight, eps, pos, table, return_norm=return_norm)
    torch.npu.synchronize()


def gather(cache, segments, output):
    """Each segment is (physical block, first row, exclusive end, output row)."""
    if segments.shape[0] == 0:
        return
    fmt = layout(cache)
    page_rows, parts = split_kv_cache(cache, fmt)
    kwargs = fp4_cache_kernel_kwargs(parts) if fmt is V41_FP4_FORMAT else {}
    load_paged_kv_cache_tl(fmt, page_rows, **kwargs)(
        segments,
        output,
        output,
        parts.quantized_data,
        parts.sf_data,
    )
