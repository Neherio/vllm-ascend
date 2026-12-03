# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41.flashmla_native import flashmla_builder_indices as remap
from vllm_ascend.models.deepseek_v41.flashmla_native import flashmla_c1_indexer as c1
from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_c2_indexer import prepare_mqa_sources
from vllm_ascend.models.deepseek_v41.model import DeepseekV41SharedAttentionState


@pytest.mark.parametrize("native,prebuild", [(True, True), (True, False), (False, True), (False, False)])
def test_c1_sparse_dispatch_uses_long_reader_instead_of_local_dense_plan(monkeypatch, native, prebuild):
    layers = (20, 24, 28, 32, 36)
    prefix = "model.layers.{}.self_attn"
    key_name = prefix.format(20) + ".indexer.k_cache"
    long_name = prefix.format(20) + ".long_kv_cache"
    positions = torch.tensor([15, 23], dtype=torch.int32)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    lengths = torch.tensor([24], dtype=torch.int32)
    pages = torch.tensor([[1]], dtype=torch.int32)
    index = NS(
        global_metadata=None,
        num_reqs=1,
        num_input_tokens=2,
        query_start_loc=starts,
        cache_seq_lens=lengths,
        block_table=pages,
        compress_ratio=1,
        storage_block_size=128,
    )
    long = NS(query_start_loc=starts, seq_lens=lengths, block_table=pages)
    meta = {key_name: index, long_name: long}
    for layer in layers:
        meta[prefix.format(layer) + ".swa_cache"] = NS(
            positions=positions,
            flat_slot_mapping=positions,
            flashmla_decode_rows=() if prebuild else None,
            flashmla_long_topk=8,
            flashmla_mqa_plans=None,
        )
    # Only an actual index K owner registers a cache with the metadata builder.
    prepare = prepare_mqa_sources(meta, 13, heads=4, topk=8)
    assert (prepare is not None) is prebuild
    assert all(meta[prefix.format(layer) + ".swa_cache"].flashmla_mqa_plans is None for layer in layers[1:])

    allocation = torch.empty(2 * 128 * 68, dtype=torch.uint8)
    key = allocation.as_strided((2, 128, 1, 64), (8704, 64, 64, 1))
    scale = allocation.as_strided((2, 128, 1, 4), (8704, 4, 4, 1), 8192)
    context = NS(
        cudagraph_runtime_mode=dsa_v41.CUDAGraphMode.FULL,
        no_compile_layers={key_name: NS(kv_cache=(key, scale)), long_name: NS(kv_cache=torch.empty(2, 128, 1, 288))},
    )
    monkeypatch.setattr(dsa_v41, "get_forward_context", lambda: context)
    wait = Mock()
    monkeypatch.setattr(dsa_v41, "wait_for_device_metadata", wait)
    shared = DeepseekV41SharedAttentionState(
        torch.empty(2, 8, dtype=torch.int32),
        torch.empty(2, 1, 16, dtype=torch.int32),
        topk_lengths=torch.empty(2, dtype=torch.int32),
    )
    swa_page = torch.empty(1, 128, 1, 528 if native else 512, dtype=torch.uint8)
    attn = NS(shared_state=shared, dsa_attn=NS(swa_cache_layer=NS(kv_cache=swa_page)), indexer=NS(mqa_context=128))
    query = torch.zeros(2, 4, 64, dtype=torch.int8)
    projected = NS(
        quantized_query=query,
        query_scale=torch.zeros(2, 4, 4, dtype=torch.uint8),
        weights=torch.ones(2, 4),
        quantize_done=None,
        dense_mqa_inputs=None,
    )
    owners = torch.zeros(2, dtype=torch.int32)
    visible = torch.tensor([16, 24], dtype=torch.int32)
    compact = torch.tensor([16, 2], dtype=torch.int32)
    dense_scores = torch.empty(2, 128)
    monkeypatch.setattr(c1, "paged_logits", Mock(return_value=(dense_scores, visible, owners, pages)))
    monkeypatch.setattr(c1, "_make_candidates", Mock(return_value=compact))
    monkeypatch.setattr(c1, "_topk", Mock())
    monkeypatch.setitem(sys.modules, "deep_select", NS(get_stride_requirement=lambda: (1, 4)))
    vendor = Mock()
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.deepgemm", NS(load_deepgemm=lambda: vendor))
    restore = Mock()
    monkeypatch.setitem(sys.modules, "candidate_blocks", NS(restore_candidate_indices_inplace_tl=lambda *a: restore))
    mapping = Mock(
        side_effect=lambda indices, limit, meta, *args, **kwargs: torch.full_like(indices, meta.block_table[0, 0])
    )
    monkeypatch.setattr(remap, "map_long_rows", mapping)
    monkeypatch.setattr(
        dsa_v41,
        "get_ascend_config",
        lambda: NS(
            multistream_dsv4_dsa_overlap=False, enable_deepgemm_wo_projection=False, enable_deepgemm_mqa_indexer=True
        ),
    )

    previous = None
    for step in range(2):
        shared.reset()
        pages.fill_(step + 1)  # FULL replay uses the same tensor addresses with new row contents.
        for layer in layers:
            role = NS(
                has_long_context=True,
                compress_ratio=1,
                is_kv_source=layer == 20,
                is_index_source=True,
                is_candidate_source=layer == 20,
                layer_idx=layer,
                index_source_layer=layer,
            )
            impl = dsa_v41.AscendDSAV41Impl(prefix.format(layer), role, NS(candidate_block_size=8), long_name, key_name)
            bundle = impl._get_layer_metadata(meta)
            out = impl._select_sparse_indices(attn, positions, bundle, prepared_indexer=projected)
            if layer == 20:
                assert not shared.flashmla_long_indices
                continue
            if native:
                assert len(shared.flashmla_long_indices) == 1
                assert mapping.call_args.kwargs["owners"] is owners
                assert shared.flashmla_index_lengths is compact
                physical = remap.shared_long_rows(out, compact, long, 128, 2, impl._long_index_scope(shared))
                assert physical is next(iter(shared.flashmla_long_indices.values()))
                assert physical is not previous and torch.all(physical == step + 1)
                previous = physical
            else:
                assert not shared.flashmla_long_indices
                assert shared.flashmla_index_lengths is None
            if not native or not prebuild:
                # PP without a prebuilt plan transmits this fixed-address buffer.
                assert torch.equal(shared.topk_lengths, torch.tensor([8, 2], dtype=torch.int32))
    assert wait.call_count == 2 * int(prebuild)
    assert mapping.call_count == (8 if native else 0)
    assert restore.call_count == (0 if native else 8)
    assert vendor.get_paged_sparse_mqa_logits_metadata.call_count == 2  # Once per candidate producer and forward.
