# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_c2_indexer import build_mqa_rows


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("requests", [8, 32])
def test_mqa_pages_follow_request_while_visibility_follows_token(ratio, requests):
    tokens, columns = requests * 3 + 8, 1029
    page_rows = 128 // ratio
    starts = torch.empty(requests + 1, dtype=torch.int32, device="npu")
    used = torch.empty(requests, dtype=torch.int32, device="npu")
    pages = torch.empty((requests, columns + 3), dtype=torch.int32, device="npu")[:, :columns]
    positions = torch.empty(tokens, dtype=torch.int64, device="npu")
    slots = torch.empty_like(positions)
    lengths = torch.empty(tokens, dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(
        num_reqs=requests, max_query_len=8, block_table=pages, query_start_loc=starts, cache_seq_lens=used
    )

    def update(step):
        widths = torch.tensor(([0, 7, 2, 3] if step == 0 else [5, 0, 3, 4]) * (requests // 4))
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), widths.cumsum(0, dtype=torch.int32)))
        ends = torch.tensor([0, 1, 27, columns * page_rows - 3] * (requests // 4)).roll(step)
        table = torch.arange(requests * columns, dtype=torch.int32).view(requests, columns) + step
        pos = torch.zeros(tokens, dtype=torch.int64)
        for owner, width in enumerate(widths.tolist()):
            pos[offsets[owner] : offsets[owner + 1]] = ends[owner] * ratio - width + torch.arange(width)
        slot = torch.arange(tokens)
        slot[(slot + step) % 7 == 2] = -1
        for dst, src in ((starts, offsets), (used, ends), (pages, table), (slots, slot), (positions, pos)):
            dst.copy_(src)
        return offsets, ends, table, pos, slot

    update(0)
    build_mqa_rows(positions, slots, metadata, 512, lengths, ratio, page_rows)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        visible, owners, expanded = build_mqa_rows(positions, slots, metadata, 512, lengths, ratio, page_rows)

    for step in (0, 1):
        offsets, ends, table, pos, slot = update(step)
        graph.replay()
        bounds = torch.zeros(tokens, dtype=torch.int32)
        expected_owners = requests + torch.arange(tokens, dtype=torch.int32)
        actual_pages = expanded.cpu()
        for owner in range(requests):
            count = (int(ends[owner]) + page_rows - 1) // page_rows
            for row in range(int(offsets[owner]), int(offsets[owner + 1])):
                bound = min(int(ends[owner]), max(0, (int(pos[row]) + 1) // ratio)) if slot[row] >= 0 else 0
                if bound:
                    bounds[row] = bound
                    expected_owners[row] = owner
                    assert torch.equal(actual_pages[row, :count], table[owner, :count])
        assert torch.equal(owners.cpu(), expected_owners)
        assert torch.equal(visible.cpu(), bounds)
        assert torch.equal(lengths.cpu(), bounds.clamp(max=512))
