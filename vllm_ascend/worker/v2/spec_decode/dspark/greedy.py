# SPDX-License-Identifier: Apache-2.0
from vllm.triton_utils import tl, triton


@triton.jit
def _argmax_markov_partial(
    logits,
    bias,
    values,
    indices,
    vocab: tl.constexpr,
    logits_stride: tl.constexpr,
    bias_stride: tl.constexpr,
    splits: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    cols = part * block + tl.arange(0, block)
    x = tl.load(logits + row.to(tl.int64) * logits_stride + cols, cols < vocab, 0)
    b = tl.load(bias + row.to(tl.int64) * bias_stride + cols, cols < vocab, 0)
    # Match torch.add's output rounding before comparing BF16 values for ties.
    score = (x.to(tl.float32) + b.to(tl.float32)).to(logits.dtype.element_ty).to(tl.float32)
    score = tl.where((cols < vocab) & (score == score), score, float("-inf"))
    pos = row * splits + part
    tl.store(values + pos, tl.max(score, axis=0))
    tl.store(indices + pos, part * block + tl.argmax(score, axis=0))
