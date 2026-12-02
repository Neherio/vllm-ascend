# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_ascend.attention.deepgemm_wo_projection import _quantize_with_inverse_rope


def test_epilogue_accepts_only_supported_rope_tables(monkeypatch):
    load = Mock(return_value=None)
    monkeypatch.setitem(sys.modules, "dsv41_dsl_kernels", SimpleNamespace(load=load))
    rows = 96
    x = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
    table = torch.empty((rows, 1, 1, 64), dtype=torch.float32)
    assert _quantize_with_inverse_rope(x, table.bfloat16(), table) is None
    assert _quantize_with_inverse_rope(x, table[:1], table) is None
    load.assert_not_called()
    assert _quantize_with_inverse_rope(x, table, table) is None
    load.assert_called_once_with("epilogue_rope_quant", rows)


def test_epilogue_writes_the_layout_consumed_by_wo(monkeypatch):
    rows = 96
    x = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
    table = torch.empty((rows, 1, 1, 64), dtype=torch.float32)

    def write(context, cos, sin, payload, words):
        assert context.shape == (rows, 32768) and context.data_ptr() == x.data_ptr()
        assert cos.shape == sin.shape == (rows, 64)
        assert cos.data_ptr() == sin.data_ptr() == table.data_ptr()
        payload.zero_()
        words.copy_(torch.arange(512, dtype=torch.int16).unsqueeze(1))

    monkeypatch.setitem(sys.modules, "dsv41_dsl_kernels", SimpleNamespace(load=lambda *_: write))
    payload, words = _quantize_with_inverse_rope(x, table, table)
    assert payload.shape == (rows, 8, 4096) and payload.dtype == torch.float8_e4m3fn
    assert words.shape == (rows, 8, 64) and words.stride() == (1, 64 * rows, rows)
    assert torch.equal(words[-1].flatten(), torch.arange(512, dtype=torch.int16))
