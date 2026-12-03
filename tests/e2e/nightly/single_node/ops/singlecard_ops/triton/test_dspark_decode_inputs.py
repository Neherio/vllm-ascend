# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, expand_idx_mapping, prepare_pos_seq_lens

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.spec_decode.dspark_decode_inputs import prepare_dspark_decode_batch


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 DSpark decode inputs")
@pytest.mark.parametrize("num_bonus", [0, 1])
def test_ragged_decode_inputs_match_upstream_on_graph_replay(num_bonus):
    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    mapping = i32([2, 0, 4])
    computed = i32([131071, 0, 19, 0, 61])
    # Some request rows include a prompt tail, others are entirely decode.
    prompts = i32([131071, 0, 20, 0, 100])
    start = i32([0, 2, 6, 9])
    cu = i32([0, 2, 5, 6])
    drafts = torch.arange(25, dtype=torch.int32, device="npu").view(5, 5)[:, :3]
    anchors = i32([20, 21, 22, 23, 24])

    def buffers():
        return i32([-11] * 12), torch.full((12,), -12, dtype=torch.int64, device="npu"), i32([-13] * 8)

    original = buffers()
    candidate = buffers()
    graph = torch.npu.NPUGraph()
    args = (mapping, start, computed, anchors, prompts, drafts, cu, 6, num_bonus)
    prepare_dspark_decode_batch(*candidate, *args)
    with torch.npu.graph(graph):
        actual = prepare_dspark_decode_batch(*candidate, *args)
    for ends, owners in [([0, 2, 6, 9], [2, 0, 4]), ([0, 3, 7, 9], [0, 4, 2])]:
        start.copy_(i32(ends))
        mapping.copy_(i32(owners))
        for dest in (candidate, original):
            for tensor, sentinel in zip(dest, (-11, -12, -13)):
                tensor.fill_(sentinel)
        ids, pos, seq = original
        expanded, local = expand_idx_mapping(mapping, 6, cu, 4)
        prepare_pos_seq_lens(mapping, start, computed, pos, seq)
        indices = combine_sampled_and_draft_tokens(ids, mapping, anchors, start, seq, prompts, drafts, cu, 6, num_bonus)
        graph.replay()
        for ref, out in zip((*original, expanded, local, indices), (*candidate, *actual)):
            torch.testing.assert_close(out.cpu(), ref.cpu(), atol=0, rtol=0)
