# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _prepare_dspark_decode_batch_kernel(
    ids,
    positions,
    seq_lens,
    mapping,
    starts,
    computed,
    last_ids,
    prompt_lens,
    drafts,
    cu_logits,
    expanded,
    local_pos,
    logits_idx,
    max_reqs,
    draft_stride,
    POSITION_TILE: tl.constexpr,
    COMBINE_TILE: tl.constexpr,
    BONUS: tl.constexpr,
):
    req = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req == num_reqs:
        for start in tl.range(num_reqs, max_reqs, 256):
            tail = start + tl.arange(0, 256)
            tl.store(seq_lens + tail, 0, tail < max_reqs)
        return

    owner = tl.load(mapping + req)
    first = tl.load(starts + req)
    end = tl.load(starts + req + 1)
    base = tl.load(computed + owner)
    length = base + end - first
    tl.store(seq_lens + req, length)
    for start in tl.range(first, end, POSITION_TILE):
        rows = start + tl.arange(0, POSITION_TILE)
        tl.store(positions + rows, base + (rows - first), rows < end)

    out_start = tl.load(cu_logits + req)
    count = tl.load(cu_logits + req + 1) - out_start
    logits_start = end - count
    lanes = tl.arange(0, COMBINE_TILE)
    valid = lanes < count
    tl.store(expanded + out_start + lanes, owner, valid)
    tl.store(local_pos + out_start + lanes, lanes, valid)
    tl.store(logits_idx + out_start + lanes, logits_start + lanes, valid)
    # A PD prompt tail may share the decode graph. Preserve any prompt IDs
    # already staged by prepare_prefill_inputs, including the anchor slot.
    prompt = tl.load(prompt_lens + owner)
    if length > prompt:
        if BONUS == 1:
            if length - count >= prompt:
                tl.store(ids + logits_start, tl.load(last_ids + owner))
        num_draft = count - BONUS
        active = lanes < num_draft
        token = tl.load(drafts + owner * draft_stride + lanes, active, other=0)
        tl.store(ids + end - num_draft + lanes, token, active)


def prepare_dspark_decode_batch(
    ids,
    positions,
    seq_lens,
    mapping,
    starts,
    computed,
    last_ids,
    prompt_lens,
    drafts,
    cu_logits,
    num_logits,
    num_bonus,
):
    """Build DSpark decode input IDs, positions, lengths and sampler rows from the same request mapping."""
    assert num_bonus in (0, 1)
    expanded = mapping.new_empty(num_logits)
    local_pos = mapping.new_empty(num_logits, dtype=torch.int32)
    logits_idx = mapping.new_empty(num_logits, dtype=torch.int64)
    _prepare_dspark_decode_batch_kernel[(mapping.numel() + 1,)](
        ids,
        positions,
        seq_lens,
        mapping,
        starts,
        computed,
        last_ids,
        prompt_lens,
        drafts,
        cu_logits,
        expanded,
        local_pos,
        logits_idx,
        seq_lens.numel(),
        drafts.stride(0),
        POSITION_TILE=64,
        COMBINE_TILE=triton.next_power_of_2(drafts.size(-1) + num_bonus),
        BONUS=num_bonus,
    )
    return expanded, local_pos, logits_idx
