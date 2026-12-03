# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.front_qkv_handoff import normalize_q_for_projection, normalize_strided_kv


@pytest.mark.parametrize("needs_bf16", [False, True])
def test_q_norm_preserves_input_pitch_and_cann_scale_bytes(monkeypatch, needs_bf16):
    rows, width, kv_width = 3, 1280, 512
    mixed = torch.empty(rows, width + kv_width, dtype=torch.bfloat16)
    q = mixed[:, :width]
    weight = torch.ones(width)
    packed = torch.arange(rows * width // 64, dtype=torch.int16).view(rows, -1)
    values = torch.empty(rows, width, dtype=torch.float8_e4m3fn)
    bf16 = torch.empty_like(q) if needs_bf16 else None

    def fused(x, gamma, eps, **kwargs):
        assert x.data_ptr() == mixed.data_ptr() and x.stride() == (1792, 1)
        assert gamma is weight and eps == 1e-6
        assert kwargs == dict(
            fmt="e4m3", num_per_channels=32, round_sf=True, use_packed_ue8m0=True, with_out_bf16=needs_bf16
        )
        return (values, packed), bf16, None, x

    module = ModuleType("tile_kernels.quant")
    module.norm_forward_and_per_token_cast = fused
    monkeypatch.setitem(sys.modules, "tile_kernels.quant", module)
    actual, scale, normalized = normalize_q_for_projection(
        q, SimpleNamespace(weight=weight, variance_epsilon=1e-6), return_bf16=needs_bf16
    )
    assert actual is values and normalized is bf16
    assert scale.shape == (rows, 20, 2) and scale.data_ptr() == packed.data_ptr()
    assert torch.equal(scale.flatten(), packed.view(torch.uint8).flatten())


@pytest.mark.parametrize("width,offset", [(1792, 1280), (1536, 512), (1536, 1024)])
def test_draft_and_main_kv_norm_read_the_original_slice(monkeypatch, width, offset):
    mixed = torch.arange(3 * width).reshape(3, width).to(torch.bfloat16)
    kv = mixed[:, offset : offset + 512]
    gamma = torch.ones(512)

    def norm_forward(x, weight, eps):
        assert x.data_ptr() == kv.data_ptr() and x.stride() == (width, 1)
        assert x.storage_offset() == offset and eps == 1e-6
        return x.contiguous(), None, x

    module = ModuleType("tile_kernels.quant")
    module.norm_forward = norm_forward
    monkeypatch.setitem(sys.modules, "tile_kernels.quant", module)
    out = normalize_strided_kv(kv, gamma, 1e-6)
    assert out.is_contiguous() and torch.equal(out, kv)
