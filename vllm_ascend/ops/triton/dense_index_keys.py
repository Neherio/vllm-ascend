# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normalize index keys, apply partial RoPE and write pages for dense decode."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.quantize_mxfp4_indexer import _ceil_e8m0_scale_byte, _fp4_e2m1_code


@triton.jit(do_not_specialize=["num_rows"])
def _write_dense_index_keys_kernel(
    keys,
    norm_weight,
    cos,
    sin,
    slots,
    keys_page,
    scales_page,
    blocked_page,
    query_scales,
    head_weights,
    dense_scales,
    dense_weights,
    num_rows,
    keys_page_stride,
    scales_page_stride,
    blocked_page_stride,
    ROWS: tl.constexpr,
    BLOCKED: tl.constexpr,
    EPS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    in_batch = rows < num_rows
    channels = tl.arange(0, 128)
    x = tl.load(keys + rows[:, None] * 128 + channels[None, :], mask=in_batch[:, None], other=0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / 128.0 + EPS)
    weight = tl.load(norm_weight + channels).to(tl.float32)
    # Preserve both BF16 boundaries of CANN RMSNorm followed by interleaved RoPE.
    value = (x * inv_rms[:, None] * weight[None, :]).to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(value, (ROWS, 64, 2)))
    rotated = tl.reshape(tl.join(-odd, even), (ROWS, 128))
    rotary = channels[None, :] >= 64
    pos = rows[:, None] * 64 + channels[None, :] % 64
    c = tl.load(cos + pos, mask=in_batch[:, None] & rotary, other=1.0).to(tl.float32)
    s = tl.load(sin + pos, mask=in_batch[:, None] & rotary, other=0.0).to(tl.float32)
    value = tl.where(rotary, value * c + rotated * s, value).to(tl.bfloat16).to(tl.float32)

    groups = tl.reshape(value, (ROWS, 4, 32))
    scale = tl.maximum(tl.max(tl.abs(groups), axis=2), 6.0 * 2.0**-126) / 6.0
    exponent = _ceil_e8m0_scale_byte(scale)
    exact_scale = (exponent << 23).to(tl.float32, bitcast=True)
    codes = tl.reshape(_fp4_e2m1_code(groups / exact_scale[:, :, None]), (ROWS, 64, 2))
    lo, hi = tl.split(codes)
    packed = (lo & 15) | ((hi & 15) << 4)
    page = tl.load(slots + rows * 2, mask=in_batch, other=-1).to(tl.int64)
    slot = tl.load(slots + rows * 2 + 1, mask=in_batch, other=-1).to(tl.int64)
    valid = in_batch & (page >= 0) & (slot >= 0)
    byte = tl.arange(0, 64)
    group = tl.arange(0, 4)
    tl.store(
        keys_page + page[:, None] * keys_page_stride + slot[:, None] * 64 + byte[None, :], packed, mask=valid[:, None]
    )
    tl.store(
        scales_page + page[:, None] * scales_page_stride + slot[:, None] * 4 + group[None, :],
        exponent,
        mask=valid[:, None],
    )
    if BLOCKED:
        base = blocked_page + page[:, None] * blocked_page_stride
        data_offset = (byte[None, :] // 32) * 2048 + slot[:, None] * 32 + byte[None, :] % 32
        scale_offset = (
            (slot[:, None] // 16) * 64 + (group[None, :] // 2) * 32 + (slot[:, None] % 16) * 2 + group[None, :] % 2
        )
        tl.store(base + data_offset, packed, mask=valid[:, None])
        tl.store(base + 4096 + scale_offset, exponent, mask=valid[:, None])

    # Padding in K does not imply padding in Q on a C2 completion step.
    head = rows[:, None] * 32 + tl.arange(0, 32)[None, :]
    pair = tl.load(query_scales + head, mask=in_batch[:, None], other=0)
    tl.store(dense_scales + head, pair.to(tl.int16), mask=in_batch[:, None])
    tl.store(dense_scales + num_rows * 32 + head, (pair >> 16).to(tl.int16), mask=in_batch[:, None])
    weights = tl.load(head_weights + head, mask=in_batch[:, None], other=0)
    tl.store(dense_weights + head, weights.to(tl.bfloat16), mask=in_batch[:, None])


def try_write_dense_index_keys(projected, norm_weight, eps, cos, sin, slots, cache, dense_query, blocked):
    keys_page, scales_page = cache
    query_scales, weights = dense_query
    rows = projected.shape[0]
    if (
        projected.shape != (rows, 128)
        or projected.dtype != torch.bfloat16
        or not projected.is_contiguous()
        or norm_weight.shape != (128,)
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
        or cos.shape != sin.shape
        or cos.shape[0] != rows
        or cos.numel() != rows * 64
        or not cos.is_contiguous()
        or not sin.is_contiguous()
        or cos.dtype != sin.dtype
        or cos.dtype not in (torch.bfloat16, torch.float32)
        or slots.shape != (rows, 2)
        or not slots.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
        or weights.shape != (rows, 32)
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or query_scales.shape not in ((rows, 32, 4), (rows, 32, 2, 2))
        or query_scales.dtype != torch.uint8
        or not query_scales.is_contiguous()
        or query_scales.storage_offset() % 4
        or keys_page.dtype != torch.uint8
        or scales_page.dtype != torch.uint8
        or keys_page.shape[-2:] != (1, 64)
        or scales_page.shape[-2:] != (1, 4)
        or keys_page.stride(1) != 64
        or scales_page.stride(1) != 4
        or keys_page.stride(-1) != 1
        or scales_page.stride(-1) != 1
    ):
        return None
    if blocked is not None and (
        keys_page.shape[1] != 64
        or blocked.shape != (keys_page.shape[0], 64, 1, 68)
        or blocked.dtype != torch.uint8
        or blocked.stride()[1:] != (68, 68, 1)
    ):
        return None

    out_scales = torch.empty_strided((rows * 32, 2), (1, rows * 32), dtype=torch.int16, device=projected.device)
    out_weights = torch.empty_like(weights, dtype=torch.bfloat16)
    tile = 2 if rows <= 128 else 4 if rows <= 256 else 8
    if rows:
        _write_dense_index_keys_kernel[(triton.cdiv(rows, tile),)](
            projected,
            norm_weight,
            cos,
            sin,
            slots,
            keys_page,
            scales_page,
            blocked,
            query_scales.view(-1, 4).view(torch.int32),
            weights,
            out_scales,
            out_weights,
            rows,
            keys_page.stride(0),
            scales_page.stride(0),
            blocked.stride(0) if blocked is not None else 0,
            ROWS=tile,
            BLOCKED=blocked is not None,
            EPS=eps,
        )
    return out_scales, out_weights
