# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton


@triton.jit
def _collapse_four_hc_kernel(x, mix, out, HIDDEN: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offsets = row * (4 * HIDDEN) + cols
    terms = ()
    for lane in tl.static_range(4):
        weight = tl.load(mix + row * 4 + lane)
        value = tl.load(x + offsets + lane * HIDDEN, cols < HIDDEN, other=0)
        terms += (value.to(tl.float32) * weight,)
    # Match the A5 ReduceSum tree after the original FP32 multiplication.
    total = (terms[0] + terms[2]) + (terms[1] + terms[3])
    tl.store(out + row * HIDDEN + cols, total, cols < HIDDEN)


def collapse_four_hc(x, mix):
    rows, _, hidden = x.shape
    out = x.new_empty((rows, hidden))
    tile = 1024
    _collapse_four_hc_kernel[(rows, triton.cdiv(hidden, tile))](x, mix, out, hidden, tile, enable_fp_fusion=False)
    return out
