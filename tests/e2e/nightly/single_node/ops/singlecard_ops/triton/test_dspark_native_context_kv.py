# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.dspark_context_kv import _gather_context_rope_kernel


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 native DSpark writer")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_draft_rotary_rows_match_original_bf16_coefficients_on_replay(dtype):
    generator = torch.Generator().manual_seed(123)
    table = torch.randn((131077, 64), generator=generator).npu()
    positions = torch.tensor([131071, 0, 3, -1, 45, 45, 128, 66, 7], dtype=dtype, device="npu")
    rows = positions.numel()
    coeffs = table.new_empty((rows, 64))
    local_positions = positions.new_empty(rows, dtype=torch.int32)

    def gather():
        _gather_context_rope_kernel[(2,)](table, positions, coeffs, local_positions, rows, table.size(0), 8)

    gather()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        gather()
    for shift in (0, 3):
        positions.add_(shift)
        graph.replay()
        torch.testing.assert_close(coeffs.cpu(), table[positions.long()].bfloat16().float().cpu(), rtol=0, atol=0)
        torch.testing.assert_close(local_positions.cpu(), torch.arange(rows, dtype=torch.int32))
