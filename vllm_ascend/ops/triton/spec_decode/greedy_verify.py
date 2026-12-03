# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _TL_RAND_MIN


@triton.jit
def _greedy_target_maxima(
    logits_ptr,
    cu_logits_ptr,
    maxima_ptr,
    token_ids_ptr,
    row_stride,
    vocab_size,
    VERIFY_BLOCKS: tl.constexpr,
    BONUS_BLOCKS: tl.constexpr,
    STEPS: tl.constexpr,
):
    req = tl.program_id(0)
    task = tl.program_id(1)
    start = tl.load(cu_logits_ptr + req).to(tl.int64)
    bonus = tl.load(cu_logits_ptr + req + 1).to(tl.int64) - 1
    if task < STEPS * VERIFY_BLOCKS:
        row = start + task // VERIFY_BLOCKS
        if row < bonus:
            block = task % VERIFY_BLOCKS
            cols = block * 8192 + tl.arange(0, 8192)
            values = tl.load(logits_ptr + row * row_stride + cols, mask=cols < vocab_size, other=-float("inf")).to(
                tl.float32
            )
            value, token = tl.max(values, 0, return_indices=True)
            tl.store(maxima_ptr + row * BONUS_BLOCKS + block, value)
            tl.store(token_ids_ptr + row * BONUS_BLOCKS + block, block * 8192 + token)
    else:
        block = task - STEPS * VERIFY_BLOCKS
        cols = block * 1024 + tl.arange(0, 1024)
        values = tl.load(logits_ptr + bonus * row_stride + cols, mask=cols < vocab_size, other=-float("inf")).to(
            tl.float32
        )
        value, token = tl.max(values, 0, return_indices=True)
        value = tl.where(value != value, -float("inf"), value)
        tl.store(maxima_ptr + bonus * BONUS_BLOCKS + block, value)
        tl.store(token_ids_ptr + bonus * BONUS_BLOCKS + block, block * 1024 + token)


@triton.jit
def _greedy_verify_prefix(
    maxima_ptr,
    token_ids_ptr,
    cu_logits_ptr,
    draft_ptr,
    request_ids_ptr,
    seeds_ptr,
    positions_ptr,
    rates_ptr,
    sampled_ptr,
    counts_ptr,
    verify_blocks,
    num_blocks,
    OUTPUT_WIDTH: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    SYNTHETIC: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(cu_logits_ptr + req).to(tl.int64)
    end = tl.load(cu_logits_ptr + req + 1).to(tl.int64)
    blocks = tl.arange(0, PADDED_BLOCKS)
    if SYNTHETIC:
        seed = tl.load(seeds_ptr + tl.load(request_ids_ptr + req).to(tl.int64))
    count = tl.full((), 0, tl.int32)
    accepting = True
    for i in range(end - start):
        if accepting:
            row = start + i
            bonus = row + 1 == end
            maxima = tl.load(
                maxima_ptr + row * num_blocks + blocks,
                mask=blocks < tl.where(bonus, num_blocks, verify_blocks),
                other=-float("inf"),
            )
            block = tl.argmax(maxima, axis=0)
            token = tl.load(token_ids_ptr + row * num_blocks + block)
            draft = tl.load(draft_ptr + row + 1, mask=not bonus, other=-1)
            if SYNTHETIC:
                rate = tl.load(rates_ptr + i, mask=not bonus, other=0.0)
                pos = tl.load(positions_ptr + row).to(tl.int32)
                uniform = tl.max(tl.rand(tl.randint(seed, pos), tl.arange(0, 1)).to(tl.float32), axis=0)
                accepting = (not bonus) & (tl.maximum(uniform, _TL_RAND_MIN) < rate) & (draft >= 0)
                token = tl.where(accepting, draft, token)
            else:
                accepting = (not bonus) & (token == draft)
            tl.store(sampled_ptr + req * OUTPUT_WIDTH + i, token)
            count += 1
    tl.store(counts_ptr + req, count)


def greedy_verify(
    logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_logits: torch.Tensor,
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    seeds: torch.Tensor,
    num_steps: int,
    rates: torch.Tensor | None,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the accepted draft prefix followed by the target correction or bonus."""
    num_logits = logits.shape[0]
    num_reqs = cu_logits.numel() - 1
    verify_blocks = triton.cdiv(vocab_size, 8192)
    num_blocks = triton.cdiv(vocab_size, 1024)
    maxima = logits.new_empty((num_logits, num_blocks), dtype=torch.float32)
    token_ids = torch.empty_like(maxima, dtype=torch.int32)
    sampled = draft_sampled.new_empty((num_reqs, num_steps + 1), dtype=torch.int64)
    counts = draft_sampled.new_empty((num_reqs,), dtype=torch.int32)
    _greedy_target_maxima[(num_reqs, num_steps * verify_blocks + num_blocks)](
        logits,
        cu_logits,
        maxima,
        token_ids,
        logits.stride(0),
        vocab_size,
        VERIFY_BLOCKS=verify_blocks,
        BONUS_BLOCKS=num_blocks,
        STEPS=num_steps,
        has_auto_blockify_blacklist_op=True,
    )
    _greedy_verify_prefix[(num_reqs,)](
        maxima,
        token_ids,
        cu_logits,
        draft_sampled,
        request_ids,
        seeds,
        positions,
        rates,
        sampled,
        counts,
        verify_blocks,
        num_blocks,
        OUTPUT_WIDTH=num_steps + 1,
        PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        SYNTHETIC=rates is not None,
        num_warps=1,
    )
    return sampled, counts
