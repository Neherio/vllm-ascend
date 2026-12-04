# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch_npu

from vllm_ascend.ops.triton.dense_index_keys import try_write_dense_index_keys
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache
from vllm_ascend.utils import enable_custom_op


def make_pages(rows, block):
    count = (rows + block - 1) // block + 1
    stride = block * 68 + 512
    storage = torch.full((count, stride), 119, dtype=torch.uint8, device="npu")
    key = storage.as_strided((count, block, 1, 64), (stride, 64, 64, 1))
    scale = storage.as_strided((count, block, 1, 4), (stride, 4, 4, 1), block * 64)
    blocked = torch.full((count, block, 1, 68), 199, dtype=torch.uint8, device="npu") if block == 64 else None
    return storage, (key, scale), blocked


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("rows", [1, 33, 256, 513])
@pytest.mark.parametrize("cos_dtype", [torch.bfloat16, torch.float32])
def test_dense_index_keys_match_cann_and_existing_writer(rows, block, cos_dtype):
    assert enable_custom_op()
    g = torch.Generator().manual_seed(20 + rows + block)
    x = torch.randn(rows, 128, generator=g).bfloat16()
    x[::5] *= 2**-10
    x[1::9] = 0
    x = x.npu()
    weight = (1 + 0.25 * torch.randn(128, generator=g)).bfloat16().npu()
    phase = torch.randn(rows, 32, generator=g).repeat_interleave(2, dim=1)
    cos = phase.cos().to(cos_dtype).reshape(rows, 1, 1, 64).npu()
    sin = phase.sin().to(cos_dtype).reshape(rows, 1, 1, 64).npu()
    locations = torch.randperm(rows, generator=g)
    slots = torch.stack((locations // block, locations % block), dim=-1).int()
    slots[1::7] = -1
    slots = slots.npu()
    sf = torch.randint(1, 220, (rows, 32, 4), generator=g, dtype=torch.uint8).npu()
    if cos_dtype == torch.bfloat16:
        sf = sf.view(rows, 32, 2, 2)
    heads = torch.randn(rows, 32, generator=g).npu()
    old, old_pages, old_blocked = make_pages(rows, block)
    new, new_pages, new_blocked = make_pages(rows, block)

    y = torch_npu.npu_rms_norm(x, weight, 1e-6)[0]
    torch.ops._C_ascend.inplace_partial_rotary_mul(
        y.view(rows, 1, 1, 128), cos, sin, rotary_mode="interleave", partial_slice=[64, 128]
    )
    expected = write_mxfp4_indexer_cache(y, slots, *old_pages, dense_query=(sf, heads), blocked=old_blocked)
    result = try_write_dense_index_keys(x, weight, 1e-6, cos, sin, slots, new_pages, (sf, heads), new_blocked)
    assert result is not None
    assert torch.equal(old, new)
    if block == 64:
        assert torch.equal(old_blocked, new_blocked)
    for want, got in zip(expected, result):
        assert want.stride() == got.stride() and torch.equal(want, got)
