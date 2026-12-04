# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows, fold_visible_index_pages
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache


@pytest.mark.parametrize("with_query", [False, True])
def test_folded_writer_matches_two_pass_graph_replay(with_query):
    """The source owner must publish the same raw and folded bytes on each replay."""
    tokens, rows, pages, heads = 32, 128, 3, 32
    torch.manual_seed(42)
    device = "npu"
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    sf = torch.randint(0, 256, (tokens, heads, 4), dtype=torch.uint8, device=device)
    weights = torch.randn(tokens, heads, device=device)
    query = (sf, weights) if with_query else None
    slots = torch.empty((tokens, 2), dtype=torch.int32, device=device)
    token = torch.arange(tokens, dtype=torch.int32)
    pages_host = (token // 8) % pages

    def allocate_planes():
        # Distinct page paddings catch accidental reuse of the raw plane stride.
        key = torch.full((pages, rows + 16, 1, 64), 165, device=device, dtype=torch.uint8)[:, :rows]
        scale = torch.full((pages, rows + 32, 1, 4), 165, device=device, dtype=torch.uint8)[:, :rows]
        folded = torch.full((pages, rows // 8 + 1, 1, 544), 165, device=device, dtype=torch.uint8)[:, : rows // 8]
        return key, scale, folded

    actual, expected = allocate_planes(), allocate_planes()

    def write():
        return write_mxfp4_indexer_cache(x, slots, *actual[:2], dense_query=query, folded=actual[2])

    slots.fill_(-1)
    write()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = write()
    for offset in (0, rows - 4):
        addresses = torch.stack((pages_host, (token + offset) % rows), dim=1)
        addresses[::7] = -1
        slots.copy_(addresses)
        x.neg_()
        graph.replay()
        reference = write_mxfp4_indexer_cache(x, slots, *expected[:2], dense_query=query)
        fold_indexer_cache_rows(expected[:2], expected[2], slots)
        for got, want in zip(actual, expected):
            assert torch.equal(got, want)
        if with_query:
            assert outputs[0].stride() == reference[0].stride()
            assert torch.equal(outputs[0], reference[0])
            assert torch.equal(outputs[1], reference[1])


def test_refresh_visible_groups_from_allocated_index_pages():
    from vllm.v1.core.block_pool import BlockPool

    capacity, rows, requests, columns = 15, 128, 5, 4
    pool = BlockPool(capacity, False, rows)
    ids = [b.block_id for b in pool.get_new_blocks(8)]
    pages = torch.tensor(
        [
            [ids[0], ids[1], ids[2], ids[3]],
            [ids[0], ids[4], ids[2], ids[5]],
            [0, -1, capacity, ids[6]],
            [ids[2], ids[0], ids[4], ids[3]],
            [ids[7], ids[1], ids[2], ids[0]],
        ],
        dtype=torch.int32,
    )
    torch.manual_seed(79)
    device = "npu"
    key = torch.randint(0, 256, (capacity, rows + 3, 1, 128), dtype=torch.uint8, device=device)[:, :rows, :, ::2]
    scale = torch.randint(0, 256, (capacity, rows + 5, 1, 8), dtype=torch.uint8, device=device)[:, :rows, :, ::2]
    backing = torch.full((capacity, rows // 8 + 1, 1, 544), 165, dtype=torch.uint8, device=device)
    folded = backing[:, : rows // 8]
    table = torch.empty(requests * 2, columns * 2, dtype=torch.int32, device=device)[::2, ::2]
    lens = torch.empty(requests * 2, dtype=torch.int32, device=device)[::2]
    lens.zero_()
    table.copy_(pages)
    fold_visible_index_pages((key, scale), folded, table, lens)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fold_visible_index_pages((key, scale), folded, table, lens)
    for order, lengths in (
        (pages, [1, 129, 512, 145, -1]),
        (pages.flip((0, 1)), [9, 0, 390, 511, 700]),
        (pages, [0] * requests),
    ):
        key.bitwise_not_()
        scale.bitwise_not_()
        backing.fill_(165)
        lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        table.copy_(order)
        graph.replay()
        torch.npu.synchronize()
        raw_key, raw_scale = key.cpu(), scale.cpu()
        expected = torch.full(backing.shape, 165, dtype=torch.uint8)
        for row, length in zip(order.tolist(), lengths):
            for col, page in enumerate(row):
                visible = min(rows, max(0, length - col * rows))
                if 0 < page < capacity and visible:
                    groups = (visible + 7) // 8
                    k = raw_key[page, : groups * 8].reshape(groups, 512)
                    sf = raw_scale[page, : groups * 8].reshape(groups, 32)
                    expected[page, :groups, 0] = torch.cat((k, sf), dim=-1)
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_blocked_c2_writer_replays_with_split_prefill_view(slot_dtype):
    """Replay changed slots and compare all bytes, including unused rows and ring padding."""
    pages, rows, tokens = 4, 64, 128
    device = "npu"
    torch.manual_seed(4911)
    arena = torch.full((pages * (131072 + 4352),), 93, dtype=torch.uint8, device=device)
    key = arena.as_strided((pages, rows, 1, 64), (131072, 64, 64, 1), 18432)
    scale = arena.as_strided((pages, rows, 1, 4), (131072, 4, 4, 1), 18432 + 4096)
    dense = arena[pages * 131072 :].view(pages, rows, 1, 68)
    ref_key, ref_scale = torch.full_like(key, 93), torch.full_like(scale, 93)
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    slots = torch.full((tokens, 2), -1, dtype=slot_dtype, device=device)
    write_mxfp4_indexer_cache(x, slots, key, scale, blocked=dense)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write_mxfp4_indexer_cache(x, slots, key, scale, blocked=dense)

    seq = torch.arange(tokens, dtype=slot_dtype)
    for shift in (0, 55, 24):
        address = torch.stack(((seq // rows + shift) % pages, (seq + shift) % rows), dim=1)
        address[::7] = -1
        slots.copy_(address)
        x.neg_()
        graph.replay()
        write_mxfp4_indexer_cache(x, slots, ref_key, ref_scale)
        # Compose the two layout contracts independently of the fused writer.
        expected = torch.full_like(arena, 93)
        expected.as_strided(key.shape, key.stride(), key.storage_offset()).copy_(ref_key)
        expected.as_strided(scale.shape, scale.stride(), scale.storage_offset()).copy_(ref_scale)
        blocked_keys = ref_key.view(pages, rows, 2, 32).transpose(1, 2).reshape(pages, 4096)
        blocked_scales = ref_scale.view(pages, 4, 16, 2, 2).transpose(2, 3).reshape(pages, 256)
        expected[pages * 131072 :].view(pages, 4352).copy_(torch.cat((blocked_keys, blocked_scales), dim=1))
        assert torch.equal(arena, expected)
