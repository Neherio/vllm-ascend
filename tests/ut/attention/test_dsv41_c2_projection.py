# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.models.deepseek_v41.c2_projection import warmup_c2_projection


@pytest.mark.parametrize("capacity,expected", [(64, []), (511, [128, 256]), (4096, [128, 256, 512, 1024])])
def test_precompile_only_reachable_rows(monkeypatch, tmp_path, capacity, expected):
    dg = Mock()
    dg._C.get_dry_run.return_value = False
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("vllm_ascend.ops.deepgemm.load_deepgemm", lambda: dg)
    monkeypatch.setattr(torch.npu, "device", lambda _: nullcontext())
    warmup_c2_projection.cache_clear()
    try:
        for _ in range(2):
            assert warmup_c2_projection(torch.device("cpu"), capacity) == tuple(expected)
        calls = [call.args for call in dg.bf16_gemm_nt.call_args_list]
        assert [x.shape[0] for x, _, _ in calls] == expected
        for x, w, out in calls:
            assert x.device.type == w.device.type == out.device.type == "meta"
            assert w.shape == (1024, 5120) and x.shape[1] == 5120
            assert x.dtype == w.dtype == torch.bfloat16 and out.dtype == torch.float32
        assert [c.args for c in dg._C.set_dry_run.call_args_list] == ([(True,), (False,)] if expected else [])
    finally:
        warmup_c2_projection.cache_clear()


@pytest.mark.parametrize("m", [0, 64, 127, 128, 255, 256, 512, 513, 1024, 1025])
@pytest.mark.parametrize("has_weight,dtype", [(True, torch.bfloat16), (False, torch.bfloat16), (True, torch.float32)])
def test_regular_c2_dispatch_and_output_order(monkeypatch, m, has_weight, dtype):
    fused_expected = has_weight and dtype == torch.bfloat16 and m in (128, 256, 512, 1024)
    x = torch.zeros(m, 4, dtype=dtype)
    weight = object() if has_weight else None
    scores = torch.ones(m, 512)
    kv = torch.zeros_like(scores)
    calls = []

    def project(value, w):
        assert value is x and w is weight
        calls.append("fused")
        return torch.cat((scores, kv), dim=-1)

    def reference(value, name, out):
        assert value.dtype == torch.float32
        calls.append(name)
        return out

    def pool(k, s, *args, **kwargs):
        torch.testing.assert_close(k, kv)
        torch.testing.assert_close(s, scores)
        calls.append("pool")
        return k

    monkeypatch.setattr(dsa_v41, "c2_project", project)
    impl = object.__new__(dsa_v41.AscendDSAV41Impl)
    impl.role = SimpleNamespace(compress_ratio=2)
    impl._quantize_indexer_query = lambda *args: calls.append("quant")
    impl._write_compressed_caches = lambda *args: calls.append("write")
    state = SimpleNamespace(c2_metadata_group_id=None, c2_source_cos=object(), c2_source_sin=object())
    meta = SimpleNamespace(compressor=SimpleNamespace(state=state))
    compressor = SimpleNamespace(
        decode_weight=weight,
        c2_projection_rows=(128, 256, 512, 1024) if has_weight else (),
        wkv=lambda v: reference(v, "kv", kv),
        wgate=lambda v: reference(v, "score", scores),
        pool_projected=pool,
    )
    impl._compress_and_write_caches(SimpleNamespace(compressor=compressor), x, None, None, meta, meta)
    expected = ["fused"] if fused_expected else ["kv", "score"]
    assert calls == (["quant", *expected, "pool", "write"] if m else [])


def test_reinitializing_with_a_smaller_token_budget_clears_dispatch(monkeypatch):
    from vllm_ascend.models.deepseek_v41 import c2_projection
    from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
    from vllm_ascend.ops.triton.compressor import compressor_triton

    module = SimpleNamespace(use_packed_c2=True, refresh_packed_c2=Mock())
    monkeypatch.setattr(compressor_triton, "_cube_core_num", lambda: 32)
    monkeypatch.setattr(c2_projection, "warmup_c2_projection", lambda d, n: (128, 256) if n >= 256 else ())
    DeepseekV41Compressor.prepare_ring_compressor(module, 256, torch.device("cpu"))
    assert module.c2_projection_rows == (128, 256)
    DeepseekV41Compressor.prepare_ring_compressor(module, 64, torch.device("cpu"))
    assert module.c2_projection_rows == ()
    module.refresh_packed_c2.assert_called_once()
