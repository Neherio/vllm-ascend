# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkDecoderLayer
from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer


@pytest.mark.skipif(not is_950(), reason="A5 reduction order")
@pytest.mark.parametrize("rows", [1, 24, 192, 768])
def test_draft_hc_collapse_matches_original_on_replay(rows):
    rng = torch.Generator().manual_seed(4242 + rows)
    x = torch.randn((rows, 4, 5120), generator=rng).bfloat16().npu()
    mix = torch.randn((rows, 4), generator=rng).npu()
    DeepseekV41DSparkDecoderLayer.hc_collapse(x, mix)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = DeepseekV41DSparkDecoderLayer.hc_collapse(x, mix)
    for weights in (mix.sigmoid(), -mix, torch.zeros_like(mix)):
        mix.copy_(weights)
        graph.replay()
        ref = DeepseekV41DecoderLayer.hc_collapse(x, mix)
        torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=0, atol=0)
