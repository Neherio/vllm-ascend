# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl, DeepseekV41PreparedIndexer


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("decode,idle", [(True, False), (False, False), (True, True)])
def test_long_writer_leaves_token_aligned_index_and_state_contract(monkeypatch, ratio, decode, idle):
    rows = 4
    x = torch.ones(rows, 512, dtype=torch.bfloat16)
    raw = torch.full_like(x, 2)
    side = torch.full_like(x, 3)
    cos = torch.ones(rows, 1, 1, 64)
    sin = -cos
    rope_table = torch.zeros(512, 64)
    positions = torch.tensor([63, 64, 65, 66])
    pair_start = torch.tensor([62, 0, 64, 0])
    slots = torch.tensor([32, -1, 63, -1], dtype=torch.int32)
    index_slots = slots.clone()
    long_page = torch.zeros(3, 128 // ratio, 1, 288, dtype=torch.uint8)
    pool = Mock(side_effect=lambda *a, normalize=True, **kw: side if normalize else raw)
    wkv = Mock(return_value=raw)
    norm = NS(weight=torch.ones(512, dtype=torch.bfloat16), variance_epsilon=1e-6)
    compressor = Mock(return_value=side, wkv=wkv, wgate=Mock(return_value=raw.float()), pool_projected=pool)
    compressor.c2_projection_rows = ()
    compressor.norm = norm
    index_pack = object()
    index = Mock(return_value=index_pack)
    attn = NS(
        head_dim=512,
        compressor=compressor,
        fused_long_writer_ready=True,
        indexer=NS(update_keys=index),
        long_kv_cache=NS(kv_cache=long_page),
        rotary_emb=NS(flashmla_fused_table=rope_table),
    )
    state = NS(c2_metadata_group_id=None, c2_source_cos=cos, c2_source_sin=sin, c2_source_positions=pair_start)
    meta = NS(
        positions=positions,
        swa=NS(),
        compressor=NS(cache=NS(flat_slot_mapping=slots), state=state),
        indexer=NS(cache=NS(slot_mapping=index_slots, num_reqs=1)),
    )
    prepared = DeepseekV41PreparedIndexer(query=x, weights=x, quantized_query=x, query_scale=x)
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.role = NS(compress_ratio=ratio, uses_candidate_filter=False)
    impl.enable_deepgemm_mqa_indexer = True
    monkeypatch.setattr(impl, "_quantize_indexer_query", Mock())
    monkeypatch.setattr(impl, "_mqa_decode_batch", lambda *args: decode)
    legacy_rotary = Mock()
    monkeypatch.setattr(AscendDSAV41Impl, "_apply_rotary", legacy_rotary)
    fused = Mock(return_value=side)
    old_write = Mock()
    native = NS(fused_norm_rope_write=fused, write=old_write, idle_dp_step=lambda: idle)
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.deepseek_v41.flashmla_native.native_kv", native)

    impl._compress_and_write_caches(attn, x, cos, sin, meta, meta, prepared_indexer=prepared)

    active = decode and not idle
    assert fused.call_count == int(active)
    assert old_write.call_count == legacy_rotary.call_count == int(not active)
    if ratio == 1:
        assert wkv.call_count == int(active)
        assert compressor.call_count == int(not active)
    else:
        assert pool.call_count == 1 and pool.call_args.kwargs["normalize"] is not active
        assert pool.call_args.args[2] is state
    if active:
        args = fused.call_args.args
        assert args[0] is long_page and args[2] is raw and args[3] is norm.weight
        assert args[4] == norm.variance_epsilon and args[6] is rope_table
        assert torch.equal(args[1], slots)
        assert torch.equal(args[5], positions if ratio == 1 else pair_start)
        assert fused.call_args.kwargs == {"return_norm": True}
    assert index.call_count == 1 and index.call_args.args[0] is side
    assert torch.equal(index.call_args.args[1], index_slots)
    if decode:
        assert index.call_args.kwargs["dense_query"] == (prepared.query_scale, prepared.weights)
        assert prepared.dense_mqa_inputs is index_pack
    else:
        assert index.call_args.kwargs == {}


def test_writer_warmup_uses_bound_page_layout_and_position_dtype(monkeypatch):
    from vllm_ascend.models.deepseek_v41 import model

    module_name = "vllm_ascend.models.deepseek_v41.flashmla_native"
    warmed = set()
    recorder = lambda width, page, eps, dtype, **kw: warmed.add(
        (width, page, dtype, kw.get("return_norm", False), kw["max_rows"])
    )
    monkeypatch.setitem(sys.modules, module_name + ".native_kv", NS(warmup_fused_norm_rope_write=recorder))
    # Warmup imports the original SWA base type; replace it for a CPU-only model.
    factory = type("TestAttention", (), {})
    monkeypatch.setattr(model, "DeepseekV41SWAAttention", factory)
    warmup_name = module_name + ".writer_warmup"
    monkeypatch.setitem(sys.modules, warmup_name, None)
    sys.modules.pop(warmup_name)
    warm = importlib.import_module(warmup_name)
    monkeypatch.setattr(warm, "DeepseekV41SWAAttention", factory)
    monkeypatch.setattr(warm, "warmup_fused_norm_rope_write", recorder)

    def layer(ratio, width):
        attn = factory()
        attn.rotary_emb = NS(flashmla_fused_table=None)
        attn.dsa_attn = NS(swa_cache_layer=NS(kv_cache=torch.empty(1, 128, 1, 528, dtype=torch.uint8)))
        attn.kv_norm = NS(variance_epsilon=1e-20)
        attn.compressor = NS(norm=attn.kv_norm)
        attn.role = NS(compress_ratio=ratio)
        attn.long_kv_cache = NS(kv_cache=torch.empty(1, 128 // ratio, 1, width, dtype=torch.uint8))
        return attn

    c2, c1, legacy = layer(2, 288), layer(1, 288), layer(2, 320)
    warm.prepare_decode_writers(NS(modules=lambda: [c2, c1, legacy]), torch.int32, 256)
    assert c1.fused_long_writer_ready and c2.fused_long_writer_ready
    assert not getattr(legacy, "fused_long_writer_ready", False)
    assert warmed == {
        (528, 128, torch.int32, False, 256),
        (288, 64, torch.int64, True, 256),
        (288, 128, torch.int32, True, 256),
    }
