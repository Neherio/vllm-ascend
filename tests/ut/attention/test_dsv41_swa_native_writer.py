# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl


@pytest.mark.parametrize(
    "enabled,native_rows,pcp", [(True, True, False), (False, True, False), (True, False, False), (True, True, True)]
)
def test_swa_writer_requires_native_decode_rows(enabled, native_rows, pcp):
    attn = NS(native_swa_decode_writer=enabled)
    metadata = NS(
        global_metadata=object() if pcp else None,
        flashmla_decode_rows=() if native_rows else None,
        flashmla_write_slots=torch.tensor([-1], dtype=torch.int32),
    )
    assert AscendDSAV41Impl._native_decode_swa(attn, metadata) == (enabled and native_rows and not pcp)


@pytest.mark.parametrize("idle", [False, True])
def test_self_attention_publishes_strided_rows_and_builder_safe_positions(monkeypatch, idle):
    projected = torch.empty(4, 1792, dtype=torch.bfloat16)[:, 1280:]
    pos = torch.arange(8, dtype=torch.int32)
    norm = NS(weight=torch.empty(512, dtype=torch.bfloat16), variance_epsilon=1e-6)
    table = torch.empty(8, 64)
    slots = torch.tensor([127, 128, -1, 3, 0, 0, 0, 0], dtype=torch.int32)
    attn = NS(
        dsa_attn=NS(swa_cache_layer=NS(kv_cache=object())), kv_norm=norm, rotary_emb=NS(flashmla_fused_table=table)
    )
    metadata = NS(flashmla_write_slots=slots, flashmla_decode_rows=(None, pos, None, None))
    writer = Mock()
    module = NS(fused_norm_rope_write=writer, idle_dp_step=lambda: idle)
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.deepseek_v41.flashmla_native.native_kv", module)
    AscendDSAV41Impl._write_projected_swa(attn, metadata, projected)
    if idle:
        writer.assert_not_called()
        return
    cache, indices, values, gamma, eps, positions, rope = writer.call_args.args
    assert cache is attn.dsa_attn.swa_cache_layer.kv_cache and rope is table
    assert values is projected and values.stride() == (1792, 1)
    assert gamma is norm.weight and eps == norm.variance_epsilon
    assert torch.equal(indices, slots[:4]) and indices.data_ptr() == slots.data_ptr()
    assert torch.equal(positions, pos[:4]) and positions.data_ptr() == pos.data_ptr()
