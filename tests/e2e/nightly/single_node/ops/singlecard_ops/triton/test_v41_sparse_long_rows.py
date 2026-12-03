# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_builder_indices import shared_long_rows


def _inputs(block_size, replay, page_columns=1024):
    gen = torch.Generator().manual_seed(948 + replay)
    requests, rows, width, blocks, page_size = 64, 256, 512, 4096 if block_size == 8 else 2048, 128
    lengths = ([4] * 64, [0, 3, 1, 4] * 16, [1, 2, 4, 2] * 16)[replay]
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    owner = torch.searchsorted(starts[1:], torch.arange(rows, dtype=torch.int32), right=True).clamp(max=requests - 1)
    seq_lens = torch.randint(1, 131073, (requests,), dtype=torch.int32, generator=gen)
    seq_lens[::11] = 0

    max_blocks = page_columns * page_size // block_size
    candidates = torch.randint(-1, max_blocks + 3, (rows, blocks), dtype=torch.int32, generator=gen)
    candidates[:, :3] = torch.tensor([-1, 0, max_blocks - 1])
    compact = torch.randint(0, blocks * block_size, (rows, width), dtype=torch.int32, generator=gen)
    compact[:, :8] = torch.tensor([-8, -1, 0, block_size, 3 * block_size - 1, blocks * block_size, 32769, 1])
    limit = torch.randint(1, width + 60, (rows,), dtype=torch.int32, generator=gen)
    live = (torch.arange(rows) < starts[-1]) & (seq_lens[owner] > 0)
    limit[~live] = 0
    owners = torch.where(live, owner, requests + torch.arange(rows)).int()
    # Backing rows have padding and physical page 0 marks a hole.
    stride = page_columns + 1
    pages = torch.randperm(requests * stride, generator=gen).view(requests, stride).int() + 1
    pages[:, ::17] = 0
    pages[:, 1::31] = -1
    physical_pages = pages[:, :page_columns]
    slot = torch.div(compact.long(), block_size, rounding_mode="floor")
    block = candidates.gather(1, slot.clamp(0, blocks - 1))
    valid = (compact >= 0) & (slot < blocks) & (block >= 0)
    logical = torch.where(valid, block * block_size + compact.remainder(block_size), -1)
    column = torch.div(logical.long(), page_size, rounding_mode="floor")
    page = physical_pages[owner[:, None], column.clamp(0, page_columns - 1)]
    valid = (
        live[:, None] & (torch.arange(width) < limit[:, None]) & (logical >= 0) & (column < page_columns) & (page > 0)
    )
    physical = torch.where(valid, page * page_size + logical.remainder(page_size), -1)
    return (compact, candidates, starts, seq_lens, pages, owners, limit), (logical, physical)


@pytest.mark.parametrize("use_owner", [True, False])
@pytest.mark.parametrize("block_size,page_columns", [(8, 1088), (16, 1088), (8, 4097)])
def test_restore_and_map_sparse_long_rows_full_replay(block_size, page_columns, use_owner):
    host, expected = _inputs(block_size, 0, page_columns)
    device = tuple(t.to("npu") for t in host)
    compact, candidates, starts, seq_lens, pages, owners, limit = device
    metadata = SimpleNamespace(block_table=pages[:, :page_columns], query_start_loc=starts, seq_lens=seq_lens)
    logical = torch.empty_like(compact)
    scope = ({}, 24, "long.20")

    def produce():
        logical.copy_(compact)
        physical = shared_long_rows(
            logical,
            limit,
            metadata,
            128,
            logical.shape[0],
            scope,
            candidates=candidates,
            block_size=block_size,
            owners=owners if use_owner else None,
        )
        assert shared_long_rows(logical, limit, metadata, 128, logical.shape[0], scope) is physical
        return physical

    def check(physical, expected):
        torch.testing.assert_close(logical.cpu(), expected[0], rtol=0, atol=0)
        torch.testing.assert_close(physical.cpu(), expected[1], rtol=0, atol=0)

    check(produce(), expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        physical = produce()
    for replay in (1, 2):
        host, expected = _inputs(block_size, replay, page_columns)
        for destination, source in zip(device, host, strict=True):
            destination.copy_(source)
        graph.replay()
        torch.npu.synchronize()
        check(physical, expected)


def test_sparse_map_addresses_allocated_shared_and_private_pages():
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(12, False, 128)
    allocated = [b.block_id for b in pool.get_new_blocks(4)]
    common, suffix_a, suffix_b, tail_b = allocated
    pages = torch.tensor([[common, suffix_a, 0], [common, suffix_b, tail_b]], dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(
        block_table=pages,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([256, 384], dtype=torch.int32, device="npu"),
    )
    candidates = torch.tensor([0, 16, 32], dtype=torch.int32, device="npu").repeat(4, 1)
    logical = torch.tensor([0, 1, 8, 9, 16, 17, -1, 24], dtype=torch.int32, device="npu").repeat(4, 1)
    physical = shared_long_rows(
        logical, None, metadata, 128, 4, ({}, 24, "long.20"), candidates=candidates, block_size=8
    )
    wanted_logical = torch.tensor([0, 1, 128, 129, 256, 257, -1, -1], dtype=torch.int32)
    torch.testing.assert_close(logical.cpu(), wanted_logical.repeat(4, 1))
    expected = torch.full((4, 64), -1, dtype=torch.int32)
    for row in range(4):
        ids = [common, suffix_a] if row < 2 else [common, suffix_b, tail_b]
        for i, page in enumerate(ids):
            expected[row, 2 * i : 2 * i + 2] = torch.tensor([128 * page, 128 * page + 1])
    torch.testing.assert_close(physical.cpu(), expected)
