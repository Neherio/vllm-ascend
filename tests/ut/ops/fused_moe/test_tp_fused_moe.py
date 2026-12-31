# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops import register_custom_ops as rco
from vllm_ascend.ops.fused_moe import moe_comm_method as comm
from vllm_ascend.ops.fused_moe import tp_fused_moe as tfm
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod


def _make_layer(
    *,
    num_experts: int = 8,
    hidden: int = 5120,
    inter: int = 288,
    top_k: int = 8,
    ep_size: int = 1,
    dp_size: int = 1,
    pcp_size: int = 1,
    is_sequence_parallel: bool = False,
    deepgemm_mega_moe: bool = False,
    enable_eplb: bool = False,
    is_lora_enabled: bool = False,
    activation=MoEActivation.SILU,
    apply_router_weight_on_input: bool = False,
    swiglu_limit: float = 0.0,
    in_dtype: torch.dtype = torch.bfloat16,
    with_weights: bool = True,
):
    moe_config = SimpleNamespace(
        ep_size=ep_size,
        dp_size=dp_size,
        pcp_size=pcp_size,
        is_sequence_parallel=is_sequence_parallel,
        deepgemm_mega_moe=deepgemm_mega_moe,
        enable_eplb=enable_eplb,
        is_lora_enabled=is_lora_enabled,
        activation=activation,
        hidden_dim=hidden,
        num_local_experts=num_experts,
        num_experts=num_experts,
        experts_per_token=top_k,
        swiglu_limit=swiglu_limit,
        in_dtype=in_dtype,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.hidden_size = hidden
    layer.top_k = top_k
    layer.apply_router_weight_on_input = apply_router_weight_on_input
    if with_weights:
        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.randint(100, 140, (num_experts, 2 * inter, hidden // 32), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.randint(100, 140, (num_experts, hidden, inter // 32), dtype=torch.uint8),
            requires_grad=False,
        )
    return layer


@pytest.mark.parametrize(
    "num_experts,hidden,inter",
    [
        (4, 2048, 96),   # Qwen3-30B-A3B TP8 (half-tail)
        (4, 6144, 256),  # GLM-5 TP8 (full blocks)
        (4, 7168, 256),  # DeepSeek-V3/R1 TP8 (full blocks)
        (4, 5120, 288),  # DeepSeek-V4.1 TP8 (half-tail)
        (2, 4096, 512),  # LargeI TP4
        (2, 256, 32),    # Minimal valid boundary (single half-tail)
    ],
)
def test_transform_w4a8_mxfp4_weights_k32_nz_shapes_and_padding(num_experts, hidden, inter):
    w13 = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    w13_sf = torch.full((num_experts, 2 * inter, hidden // 32), 120, dtype=torch.uint8)
    w13_sf[0, 0, 0] = 255  # NaN sentinel must stay 255
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8)
    w2_sf = torch.full((num_experts, hidden, inter // 32), 118, dtype=torch.uint8)

    w13_nz, w13_sf_nz, w2_nz, w2_sf_nz = tfm.transform_w4a8_mxfp4_weights_k32_nz(w13, w13_sf, w2, w2_sf)

    num_n1_blocks = (inter + 63) // 64
    num_n2_blocks = hidden // 256
    assert w13_nz.shape == (num_experts, 2 * inter, hidden // 2)
    assert w13_nz.dtype == torch.uint8 and w13_nz.is_contiguous()
    assert w13_sf_nz.shape == (num_experts, 2 * inter, hidden // 64)
    assert w13_sf_nz.dtype == torch.int16 and w13_sf_nz.is_contiguous()
    assert w2_nz.shape == (num_experts, hidden, inter // 2)
    assert w2_nz.dtype == torch.uint8 and w2_nz.is_contiguous()
    assert w2_sf_nz.shape == (num_experts, num_n2_blocks, num_n1_blocks * 256)
    assert w2_sf_nz.dtype == torch.int16 and w2_sf_nz.is_contiguous()

    # Check +6 shift and 255 saturation
    w13_sf_bytes = w13_sf_nz.view(torch.uint8)
    assert (w13_sf_bytes == 255).sum().item() == 1
    assert (w13_sf_bytes == 126).sum().item() == w13_sf_bytes.numel() - 1

    # Check odd-K32 0x7F padding in w2_sf_nz
    w2_sf_bytes = w2_sf_nz.view(torch.uint8)
    if (inter % 64) == 32:
        assert (w2_sf_bytes == 0x7F).sum().item() == num_experts * hidden
        assert (w2_sf_bytes == 124).sum().item() == num_experts * hidden * (inter // 32)
    else:
        assert (w2_sf_bytes == 124).all().item()


def test_transform_rejects_unaligned_shapes():
    w13 = torch.zeros((2, 60, 128), dtype=torch.uint8)
    w13_sf = torch.zeros((2, 60, 8), dtype=torch.uint8)
    w2 = torch.zeros((2, 256, 15), dtype=torch.uint8)
    w2_sf = torch.zeros((2, 256, 1), dtype=torch.uint8)
    with pytest.raises(ValueError):
        tfm.transform_w4a8_mxfp4_weights_k32_nz(w13, w13_sf, w2, w2_sf)


def test_capability_gating_positive_and_negative(monkeypatch):
    monkeypatch.setattr(tfm, "is_950", lambda: True)
    monkeypatch.setattr(tfm, "is_flashinfer_tp_moe_available", lambda: True)
    monkeypatch.setattr(tfm, "_try_get_vllm_config", lambda: None)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TP_FUSED_MOE", "1")

    layer = _make_layer(num_experts=8, hidden=5120, inter=288, top_k=8)
    assert tfm.can_use_tp_fused_moe_shape(layer, 288)
    assert tfm.should_use_tp_fused_moe(layer)

    # Env disable
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TP_FUSED_MOE", "0")
    assert not tfm.can_use_tp_fused_moe_shape(layer, 288)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TP_FUSED_MOE", "1")

    # Non-950 device
    monkeypatch.setattr(tfm, "is_950", lambda: False)
    assert not tfm.can_use_tp_fused_moe_shape(layer, 288)
    monkeypatch.setattr(tfm, "is_950", lambda: True)

    # Missing flashinfer.tp_moe
    monkeypatch.setattr(tfm, "is_flashinfer_tp_moe_available", lambda: False)
    assert not tfm.can_use_tp_fused_moe_shape(layer, 288)
    monkeypatch.setattr(tfm, "is_flashinfer_tp_moe_available", lambda: True)

    # Negative topology / feature guards
    for overrides in [
        {"ep_size": 8},
        {"dp_size": 2},
        {"pcp_size": 2},
        {"is_sequence_parallel": True},
        {"deepgemm_mega_moe": True},
        {"enable_eplb": True},
        {"is_lora_enabled": True},
        {"activation": MoEActivation.SITU},
        {"apply_router_weight_on_input": True},
        {"in_dtype": torch.float16},
        {"hidden": 5000},
        {"inter": 48},
        {"inter": 2080},
        {"num_experts": 1025},
        {"top_k": 33},
    ]:
        bad_layer = _make_layer(with_weights=False, **overrides)
        assert not tfm.can_use_tp_fused_moe_shape(bad_layer, overrides.get("inter", 288)), f"failed guard {overrides}"


def test_validate_weight_shapes_relaxes_mod32_only_when_supported(monkeypatch):
    method = AscendW4A8MXFPDynamicFusedMoEMethod.__new__(AscendW4A8MXFPDynamicFusedMoEMethod)
    method.group_size = 32
    layer = _make_layer(with_weights=False, hidden=5120, inter=288)

    monkeypatch.setattr(tfm, "is_950", lambda: True)
    monkeypatch.setattr(tfm, "is_flashinfer_tp_moe_available", lambda: True)
    monkeypatch.setattr(tfm, "_try_get_vllm_config", lambda: None)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TP_FUSED_MOE", "1")
    method.validate_weight_shapes(layer, 288)  # Must succeed on Ascend 950 with TP-Fused-MoE

    monkeypatch.setattr(tfm, "is_950", lambda: False)
    with pytest.raises(ValueError, match="divisible by 64"):
        method.validate_weight_shapes(layer, 288)


def test_tp_fused_moe_decode_ubmem_prefill_chunked_and_reduction_ownership(monkeypatch):
    tfm._SCRATCH_CACHE.clear()
    tfm._SYMM_BUFFER_CACHE.clear()

    calls = []

    def fake_tp_moe(**kwargs):
        calls.append(kwargs)
        return torch.full_like(kwargs["x"], 1.0)

    monkeypatch.setattr(
        tfm,
        "_load_flashinfer_tp_moe",
        lambda: (fake_tp_moe, lambda m, k, h, i, e: max(1024, m * k * 64), lambda m, h: 2048 + 4 * m * h * 2),
    )
    monkeypatch.setattr(tfm, "_try_get_vllm_config", lambda: None)
    monkeypatch.setattr(tfm, "_try_get_ascend_config", lambda: None)
    fake_tp_group = SimpleNamespace(world_size=8, rank_in_group=3)
    monkeypatch.setattr(tfm, "get_tp_group", lambda: fake_tp_group)
    fake_ptrs = [0x1000 + r * 0x100 for r in range(8)]
    monkeypatch.setattr(tfm, "_get_or_create_symm_buffer", lambda *a, **kw: (object(), fake_ptrs))

    layer = _make_layer(num_experts=8, hidden=2048, inter=96, top_k=8, swiglu_limit=10.0)
    backend = tfm.TpFusedMoEExperts(layer)
    layer._tp_fused_moe = backend

    assert backend.has_symm_buffer
    assert backend.uses_symm_allreduce(8)
    assert backend.uses_symm_allreduce(256)
    assert not backend.uses_symm_allreduce(257)
    assert not backend.uses_symm_allreduce(0)

    # 1. Decode M=8 via AllGatherCommImpl.fused_experts -> UBMEM path
    monkeypatch.setattr(comm, "TokenDispatcherWithAllGather", Mock)
    monkeypatch.setattr(comm, "PrepareAndFinalizeWithAllGather", Mock)
    ag_comm = comm.AllGatherCommImpl(layer.moe_config)
    x_dec = torch.randn(8, 2048, dtype=torch.bfloat16)
    ids_dec = torch.randint(0, 8, (8, 8), dtype=torch.int64)
    w_dec = torch.rand(8, 8, dtype=torch.bfloat16)
    res_dec = ag_comm.fused_experts(SimpleNamespace(layer=layer, hidden_states=x_dec, topk_ids=ids_dec, topk_weights=w_dec))
    assert res_dec.routed_out.shape == (8, 2048)
    assert len(calls) == 1
    assert calls[0]["peer_ptrs"] == fake_ptrs
    assert calls[0]["rank_idx"] == 3
    assert calls[0]["symm_max_tokens"] == 256
    assert calls[0]["activation_clamp"] == 10.0
    assert calls[0]["topk_ids"].dtype == torch.int32
    assert calls[0]["topk_weights"].dtype == torch.float32

    # 2. Prefill M=2500 with K=8 (pairs=20000 > 16384 -> chunk_m=2048 -> 2 chunks: 2048 + 452, local mode)
    calls.clear()
    x_pre = torch.randn(2500, 2048, dtype=torch.bfloat16)
    ids_pre = torch.randint(0, 8, (2500, 8), dtype=torch.int32)
    w_pre = torch.rand(2500, 8, dtype=torch.float32)
    res_pre = ag_comm.fused_experts(SimpleNamespace(layer=layer, hidden_states=x_pre, topk_ids=ids_pre, topk_weights=w_pre))
    assert res_pre.routed_out.shape == (2500, 2048)
    assert len(calls) == 2
    assert [c["x"].shape[0] for c in calls] == [2048, 452]
    assert all(c["peer_ptrs"] is None for c in calls)
    assert all(c["symm_max_tokens"] == 0 for c in calls)

    # 3. Empty batch M=0
    calls.clear()
    x_empty = torch.empty(0, 2048, dtype=torch.bfloat16)
    res_empty = ag_comm.fused_experts(
        SimpleNamespace(
            layer=layer,
            hidden_states=x_empty,
            topk_ids=torch.empty(0, 8, dtype=torch.int32),
            topk_weights=torch.empty(0, 8, dtype=torch.float32),
        )
    )
    assert res_empty.routed_out.shape == (0, 2048)
    assert len(calls) == 0

    # 4. Verify register_custom_ops reduction ownership for Decode vs Prefill
    runner = SimpleNamespace(moe_config=layer.moe_config, routed_experts=layer)
    monkeypatch.setattr(rco, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={"moe.0": runner}))
    monkeypatch.setattr(rco, "get_moe_comm_type_for_layer", lambda ctx, name: MoECommType.ALLGATHER)
    ar_calls = []
    monkeypatch.setattr(rco, "_tensor_model_parallel_all_reduce_inplace", lambda t: ar_calls.append(t.shape[0]))

    # Decode M=8: routed already reduced -> skip final AR, DO reduce shared_output
    rco._maybe_all_reduce_tensor_model_parallel_impl(torch.zeros(8, 2048), "moe.0")
    assert ar_calls == []
    rco._maybe_all_reduce_shared_expert_impl(torch.zeros(8, 2048), "moe.0")
    assert ar_calls == [8]

    # Prefill M=512 (> 256): routed NOT reduced -> skip shared AR, DO reduce final sum
    ar_calls.clear()
    rco._maybe_all_reduce_shared_expert_impl(torch.zeros(512, 2048), "moe.0")
    assert ar_calls == []
    rco._maybe_all_reduce_tensor_model_parallel_impl(torch.zeros(512, 2048), "moe.0")
    assert ar_calls == [512]


def test_tp_fused_moe_graceful_fallback_without_symm_buffer(monkeypatch):
    tfm._SCRATCH_CACHE.clear()
    tfm._SYMM_BUFFER_CACHE.clear()
    calls = []

    def fake_tp_moe(**kwargs):
        calls.append(kwargs)
        return torch.zeros_like(kwargs["x"])

    monkeypatch.setattr(
        tfm,
        "_load_flashinfer_tp_moe",
        lambda: (fake_tp_moe, lambda m, k, h, i, e: 4096, lambda m, h: 4096),
    )
    monkeypatch.setattr(tfm, "_try_get_vllm_config", lambda: None)
    monkeypatch.setattr(tfm, "_try_get_ascend_config", lambda: None)
    monkeypatch.setattr(tfm, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=0))
    monkeypatch.setattr(tfm, "_get_or_create_symm_buffer", lambda *a, **kw: None)

    layer = _make_layer(num_experts=4, hidden=2048, inter=96, top_k=4)
    backend = tfm.TpFusedMoEExperts(layer)
    assert not backend.has_symm_buffer
    assert not backend.uses_symm_allreduce(8)

    res = backend.apply(
        SimpleNamespace(
            layer=layer,
            hidden_states=torch.zeros(8, 2048, dtype=torch.bfloat16),
            topk_ids=torch.zeros(8, 4, dtype=torch.int32),
            topk_weights=torch.ones(8, 4, dtype=torch.float32),
        )
    )
    assert res.routed_out.shape == (8, 2048)
    assert len(calls) == 1
    assert calls[0]["peer_ptrs"] is None
