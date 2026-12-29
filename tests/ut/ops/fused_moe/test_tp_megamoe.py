# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ops.fused_moe import tp_megamoe as tm
from vllm_ascend.quantization.quant_type import QuantType


def _make_moe_config(**overrides):
    parallel = SimpleNamespace(
        ep_size=overrides.pop("ep_size", 1),
        dp_size=overrides.pop("dp_size", 1),
        pcp_size=overrides.pop("pcp_size", 1),
        tp_size=overrides.pop("tp_size", 8),
        sp_size=overrides.pop("sp_size", 1),
        is_sequence_parallel=overrides.pop("is_sequence_parallel", False),
        enable_eplb=overrides.pop("enable_eplb", False),
    )
    defaults = dict(
        hidden_dim=5120,
        intermediate_size_per_partition=288,
        num_experts=384,
        num_logical_experts=384,
        experts_per_token=6,
        activation="silu",
        swiglu_limit=10.0,
        moe_parallel_config=parallel,
        tp_group=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestTpMegaMoE(unittest.TestCase):
    def test_transform_shared_weights_i288_layout(self):
        w13 = torch.arange(576 * 5120, dtype=torch.int64).remainder(127).to(torch.uint8).view(576, 5120)
        w13_fp8 = w13.view(torch.float8_e4m3fn)
        w13_sf = torch.arange(576 * 160, dtype=torch.int64).remainder(200).to(torch.uint8).view(576, 160)
        w2 = torch.arange(5120 * 288, dtype=torch.int64).remainder(127).to(torch.uint8).view(5120, 288)
        w2_fp8 = w2.view(torch.float8_e4m3fn)
        w2_sf = torch.full((5120, 9), 125, dtype=torch.uint8)

        sh_w13, sh_w13_sf, sh_w2, sh_w2_sf = tm._transform_shared_weights_i288(w13_fp8, w13_sf, w2_fp8, w2_sf)
        self.assertEqual(tuple(sh_w13.shape), (576, 5120))
        self.assertEqual(sh_w13.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(sh_w13_sf.shape), (576, 80))
        self.assertEqual(sh_w13_sf.dtype, torch.int16)
        self.assertEqual(tuple(sh_w2.shape), (5120, 320))
        self.assertEqual(sh_w2.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(sh_w2_sf.shape), (20, 1280))
        self.assertEqual(sh_w2_sf.dtype, torch.int16)

        # Verify [64 gate; 64 up] block interleaving and [32 gate; 32 up] tail block
        sh_w13_u8 = sh_w13.view(torch.uint8)
        self.assertTrue(torch.equal(sh_w13_u8[0:64], w13[0:64]))
        self.assertTrue(torch.equal(sh_w13_u8[64:128], w13[288:352]))
        self.assertTrue(torch.equal(sh_w13_u8[512:544], w13[256:288]))
        self.assertTrue(torch.equal(sh_w13_u8[544:576], w13[544:576]))

        # Verify right zero-padding on shared_w2 [288:320]
        sh_w2_u8 = sh_w2.view(torch.uint8)
        self.assertTrue(torch.equal(sh_w2_u8[:, :288], w2))
        self.assertEqual(int(sh_w2_u8[:, 288:].abs().sum().item()), 0)

        # Verify 10th scale column is neutral 0x7F
        restored_sf = sh_w2_sf.reshape(20, 5, 256).transpose(-1, -2).contiguous().view(torch.uint8).reshape(5120, 10)
        self.assertTrue(torch.equal(restored_sf[:, :9], w2_sf))
        self.assertTrue(torch.all(restored_sf[:, 9] == 0x7F))

    def test_can_use_tp_megamoe_gating(self):
        with (
            patch.object(tm, "is_deepseek_v41_vllm_config", return_value=True),
            patch.object(tm, "_get_flashinfer_tp_megamoe_op", return_value=object()),
            patch.object(tm, "_load_deepgemm_tp_runtime", return_value=object()),
            patch.dict(os.environ, {"VLLM_ASCEND_ENABLE_TP_MEGAMOE": "1"}, clear=False),
        ):
            self.assertTrue(tm.can_use_tp_megamoe_for_config(_make_moe_config(), QuantType.W4A8MXFP))
            self.assertTrue(
                tm.can_use_tp_megamoe_for_config(
                    _make_moe_config(num_experts=128, num_logical_experts=128, experts_per_token=3),
                    QuantType.W4A8MXFP,
                )
            )
            self.assertFalse(tm.can_use_tp_megamoe_for_config(_make_moe_config(tp_size=1), QuantType.W4A8MXFP))
            self.assertFalse(tm.can_use_tp_megamoe_for_config(_make_moe_config(ep_size=8), QuantType.W4A8MXFP))
            self.assertFalse(tm.can_use_tp_megamoe_for_config(_make_moe_config(dp_size=2), QuantType.W4A8MXFP))
            self.assertFalse(
                tm.can_use_tp_megamoe_for_config(_make_moe_config(is_sequence_parallel=True), QuantType.W4A8MXFP)
            )
            self.assertFalse(
                tm.can_use_tp_megamoe_for_config(
                    _make_moe_config(intermediate_size_per_partition=512), QuantType.W4A8MXFP
                )
            )

        with (
            patch.object(tm, "is_deepseek_v41_vllm_config", return_value=True),
            patch.object(tm, "_get_flashinfer_tp_megamoe_op", return_value=object()),
            patch.object(tm, "_load_deepgemm_tp_runtime", return_value=object()),
            patch.dict(os.environ, {"VLLM_ASCEND_ENABLE_TP_MEGAMOE": "0"}, clear=False),
        ):
            self.assertFalse(tm.can_use_tp_megamoe_for_config(_make_moe_config(), QuantType.W4A8MXFP))

    def test_tp_megamoe_experts_zero_copy_and_fallback_apply(self):
        import weakref

        class _WeakBox(SimpleNamespace):
            pass

        calls = {"mega_gate": 0, "kernel": 0, "quant": 0}

        def fake_mega_gate(x, w, topk, *args, out=None, **kwargs):
            calls["mega_gate"] += 1
            ids_out, wts_out = out
            self.assertEqual(ids_out.dtype, torch.int64)
            ids_out.fill_(2)
            wts_out.fill_(0.25)

        def fake_kernel(
            x_fp8,
            x_sf,
            routed_ids,
            routed_wts,
            w13,
            w13_sf,
            w2,
            w2_sf,
            sh_w13,
            sh_w13_sf,
            sh_w2,
            sh_w2_sf,
            work_buf,
            meta_buf,
            *,
            peer_ptrs,
            rank_idx,
            num_ranks,
            max_tokens,
            activation_clamp,
            routed_scale,
            out,
        ):
            calls["kernel"] += 1
            self.assertEqual(routed_ids.dtype, torch.int32)
            self.assertEqual(peer_ptrs, (101, 102, 103, 104, 105, 106, 107, 108))
            self.assertEqual(rank_idx, 3)
            self.assertEqual(num_ranks, 8)
            self.assertEqual(routed_scale, 1.0)
            out.fill_(7.5)
            return out

        def fake_quant(x, dst_type=None):
            calls["quant"] += 1
            m, h = x.shape
            q = torch.zeros((m, h), dtype=torch.uint8).view(torch.float8_e4m3fn)
            sf = torch.full((m, h // 32), 127, dtype=torch.uint8)
            return q, sf

        fake_dg = SimpleNamespace(bf16_mega_gate=fake_mega_gate, _C=SimpleNamespace(SymmBuffer=object))
        fake_scratch = tm._TpMegaMoESharedScratch(
            symm_handle=object(),
            peer_ptrs=(101, 102, 103, 104, 105, 106, 107, 108),
            rank_idx=3,
            num_ranks=8,
            kernel_max_tokens=64,
            max_topk=6,
            input_fp8=torch.zeros((64, 5120), dtype=torch.uint8).view(torch.float8_e4m3fn),
            input_scale=torch.zeros((64, 80), dtype=torch.int16),
            topk_ids=torch.zeros((64, 6), dtype=torch.int32),
            topk_ids_i64=torch.zeros((64, 6), dtype=torch.int64),
            topk_weights=torch.zeros((64, 6), dtype=torch.float32),
            work_buf=torch.zeros((tm._required_work_buf_bytes(64, 6),), dtype=torch.uint8),
            meta_buf=torch.zeros((tm._META_BUF_U64,), dtype=torch.int64),
        )

        shared_obj = _WeakBox(
            finegrained_tp_group=None,
            megamoe_shared_weights_ready=False,
            layer=SimpleNamespace(
                gate_up_proj=SimpleNamespace(
                    weight=SimpleNamespace(data=torch.zeros((576, 5120), dtype=torch.uint8).view(torch.float8_e4m3fn)),
                    weight_scale=SimpleNamespace(data=torch.full((576, 160), 127, dtype=torch.uint8)),
                ),
                down_proj=SimpleNamespace(
                    weight=SimpleNamespace(data=torch.zeros((5120, 288), dtype=torch.uint8).view(torch.float8_e4m3fn)),
                    weight_scale=SimpleNamespace(data=torch.full((5120, 9), 127, dtype=torch.uint8)),
                ),
            ),
        )
        router = SimpleNamespace(
            eplb_state=None,
            bias_vl=None,
            scoring_func="sqrtsoftplus",
            renormalize=True,
            use_grouped_topk=False,
            custom_routing_function=None,
            tid2eid=None,
            capture_fn=None,
            routed_scaling_factor=1.5,
        )
        layer = SimpleNamespace(
            moe_config=_make_moe_config(num_experts=128, num_logical_experts=128, experts_per_token=3),
            apply_router_weight_on_input=False,
            router=router,
            w13_weight=SimpleNamespace(data=torch.zeros((128, 576, 2560), dtype=torch.uint8)),
            w13_weight_scale=SimpleNamespace(data=torch.full((128, 576, 160), 125, dtype=torch.uint8)),
            w2_weight=SimpleNamespace(data=torch.zeros((128, 5120, 144), dtype=torch.uint8)),
            w2_weight_scale=SimpleNamespace(data=torch.full((128, 5120, 9), 125, dtype=torch.uint8)),
            _deepgemm_mega_moe_shared_experts=weakref.ref(shared_obj),
        )
        fake_vllm_cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
            lora_config=None,
            parallel_config=SimpleNamespace(use_ubatching=False),
        )

        with (
            patch.object(tm, "is_deepseek_v41_vllm_config", return_value=True),
            patch.object(tm, "_get_flashinfer_tp_megamoe_op", return_value=fake_kernel),
            patch.object(tm, "_load_deepgemm_tp_runtime", return_value=fake_dg),
            patch.object(tm, "get_current_vllm_config", return_value=fake_vllm_cfg),
            patch.object(tm, "_ensure_tp_megamoe_scratch", return_value=fake_scratch),
            patch.object(tm.torch_npu, "npu_dynamic_mx_quant", side_effect=fake_quant),
        ):
            experts = tm.TpMegaMoEExperts(layer)
            self.assertTrue(shared_obj.megamoe_shared_weights_ready)
            self.assertTrue(experts.topk_ids.is_contiguous())
            self.assertEqual(tuple(experts.topk_ids.shape), (64, 3))

            gate = SimpleNamespace(
                weight=torch.zeros((128, 5120), dtype=torch.bfloat16),
                e_score_correction_bias=torch.zeros((128,), dtype=torch.float32),
            )
            x6 = torch.zeros((6, 5120), dtype=torch.bfloat16)
            self.assertTrue(experts.supports_mega_gate(layer, gate, x6))
            mx = experts.mx_activation_output(x6)
            self.assertIsNotNone(mx)

            # 1) Prequantized MegaMHC + mega_gate fast path: 0 quant calls!
            res = experts.apply(layer, x6, None, None, gate=gate, prequantized_mx=mx)
            self.assertEqual(calls["quant"], 0)
            self.assertEqual(calls["mega_gate"], 1)
            self.assertEqual(calls["kernel"], 1)
            self.assertTrue(torch.all(res.routed_out == 7.5))

            # 2) Non-mega_gate path (e.g. in_profile_run) + >64 chunked window:
            x100 = torch.zeros((100, 5120), dtype=torch.bfloat16)
            ids100 = torch.zeros((100, 3), dtype=torch.int32)
            wts100 = torch.ones((100, 3), dtype=torch.float32)
            res2 = experts.apply(layer, x100, wts100, ids100, gate=None)
            self.assertEqual(calls["quant"], 2)  # 64 + 36
            self.assertEqual(calls["kernel"], 3)
            self.assertEqual(tuple(res2.routed_out.shape), (100, 5120))
            self.assertTrue(torch.all(res2.routed_out == 7.5))


    def test_mega_gate_int64_to_int32_static_bridge(self):
        import weakref

        class _WeakBox(SimpleNamespace):
            pass

        seen_gate_ids = []
        seen_kernel_ids = []

        def fake_mega_gate(x, w, topk, *args, out=None, **kwargs):
            ids_out, wts_out = out
            self.assertEqual(ids_out.dtype, torch.int64)
            seen_gate_ids.append((ids_out.data_ptr(), ids_out.shape, ids_out.dtype))
            sample = torch.tensor([[3, 7, -1, 12, 0, 5]], dtype=torch.int64)[:, :topk]
            ids_out.copy_(sample.expand_as(ids_out))
            wts_out.fill_(0.5)

        def fake_kernel(
            x_fp8,
            x_sf,
            routed_ids,
            routed_wts,
            *args,
            out,
            **kwargs,
        ):
            self.assertEqual(routed_ids.dtype, torch.int32)
            seen_kernel_ids.append((routed_ids.data_ptr(), routed_ids.clone()))
            out.fill_(1.0)
            return out

        fake_dg = SimpleNamespace(bf16_mega_gate=fake_mega_gate, _C=SimpleNamespace(SymmBuffer=object))
        fake_scratch = tm._TpMegaMoESharedScratch(
            symm_handle=object(),
            peer_ptrs=(101, 102, 103, 104, 105, 106, 107, 108),
            rank_idx=0,
            num_ranks=8,
            kernel_max_tokens=64,
            max_topk=6,
            input_fp8=torch.zeros((64, 5120), dtype=torch.uint8).view(torch.float8_e4m3fn),
            input_scale=torch.zeros((64, 80), dtype=torch.int16),
            topk_ids=torch.zeros((64, 6), dtype=torch.int32),
            topk_ids_i64=torch.zeros((64, 6), dtype=torch.int64),
            topk_weights=torch.zeros((64, 6), dtype=torch.float32),
            work_buf=torch.zeros((tm._required_work_buf_bytes(64, 6),), dtype=torch.uint8),
            meta_buf=torch.zeros((tm._META_BUF_U64,), dtype=torch.int64),
        )
        def _make_shared_obj():
            return _WeakBox(
                finegrained_tp_group=None,
                megamoe_shared_weights_ready=False,
                layer=SimpleNamespace(
                    gate_up_proj=SimpleNamespace(
                        weight=SimpleNamespace(
                            data=torch.zeros((576, 5120), dtype=torch.uint8).view(torch.float8_e4m3fn)
                        ),
                        weight_scale=SimpleNamespace(data=torch.full((576, 160), 127, dtype=torch.uint8)),
                    ),
                    down_proj=SimpleNamespace(
                        weight=SimpleNamespace(
                            data=torch.zeros((5120, 288), dtype=torch.uint8).view(torch.float8_e4m3fn)
                        ),
                        weight_scale=SimpleNamespace(data=torch.full((5120, 9), 127, dtype=torch.uint8)),
                    ),
                ),
            )

        router = SimpleNamespace(
            eplb_state=None,
            bias_vl=None,
            scoring_func="sqrtsoftplus",
            renormalize=True,
            use_grouped_topk=False,
            custom_routing_function=None,
            tid2eid=None,
            capture_fn=None,
            routed_scaling_factor=1.5,
        )
        fake_vllm_cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
            lora_config=None,
            parallel_config=SimpleNamespace(use_ubatching=False),
        )

        for topk in (6, 3):
            seen_gate_ids.clear()
            seen_kernel_ids.clear()
            shared_obj = _make_shared_obj()
            num_experts = 384 if topk == 6 else 128
            layer = SimpleNamespace(
                moe_config=_make_moe_config(
                    num_experts=num_experts, num_logical_experts=num_experts, experts_per_token=topk
                ),
                apply_router_weight_on_input=False,
                router=router,
                w13_weight=SimpleNamespace(data=torch.zeros((num_experts, 576, 2560), dtype=torch.uint8)),
                w13_weight_scale=SimpleNamespace(data=torch.full((num_experts, 576, 160), 125, dtype=torch.uint8)),
                w2_weight=SimpleNamespace(data=torch.zeros((num_experts, 5120, 144), dtype=torch.uint8)),
                w2_weight_scale=SimpleNamespace(data=torch.full((num_experts, 5120, 9), 125, dtype=torch.uint8)),
                _deepgemm_mega_moe_shared_experts=weakref.ref(shared_obj),
            )
            with (
                patch.object(tm, "is_deepseek_v41_vllm_config", return_value=True),
                patch.object(tm, "_get_flashinfer_tp_megamoe_op", return_value=fake_kernel),
                patch.object(tm, "_load_deepgemm_tp_runtime", return_value=fake_dg),
                patch.object(tm, "get_current_vllm_config", return_value=fake_vllm_cfg),
                patch.object(tm, "_ensure_tp_megamoe_scratch", return_value=fake_scratch),
            ):
                experts = tm.TpMegaMoEExperts(layer)
                self.assertEqual(experts.topk_ids.dtype, torch.int32)
                self.assertEqual(experts.topk_ids_i64.dtype, torch.int64)
                self.assertEqual(tuple(experts.topk_ids_i64.shape), (64, topk))
                gate = SimpleNamespace(
                    weight=torch.zeros((num_experts, 5120), dtype=torch.bfloat16),
                    e_score_correction_bias=torch.zeros((num_experts,), dtype=torch.float32),
                )
                x4 = torch.zeros((4, 5120), dtype=torch.bfloat16)
                mx = experts.mx_activation_output(x4)
                experts.apply(layer, x4, None, None, gate=gate, prequantized_mx=mx)
                experts.apply(layer, x4, None, None, gate=gate, prequantized_mx=mx)

                self.assertEqual(seen_gate_ids[0][0], experts.topk_ids_i64.data_ptr())
                self.assertEqual(seen_gate_ids[1][0], experts.topk_ids_i64.data_ptr())
                self.assertEqual(seen_kernel_ids[0][0], experts.topk_ids.data_ptr())
                self.assertEqual(seen_kernel_ids[1][0], experts.topk_ids.data_ptr())
                expected = torch.tensor([[3, 7, -1, 12, 0, 5]], dtype=torch.int32)[:, :topk].expand(4, topk)
                self.assertTrue(torch.equal(seen_kernel_ids[0][1], expected))

    def test_shared_experts_skips_multistream_validation_when_tp_megamoe(self):
        from vllm_ascend.ops.fused_moe import shared_experts as se

        shared_layer = SimpleNamespace(
            gate_up_proj=SimpleNamespace(input_size=5120, bias=None, quant_method=None),
            down_proj=SimpleNamespace(bias=None, quant_method=None),
            act_fn=se.SiluAndMul.__new__(se.SiluAndMul),
            expert_gate=None,
        )
        moe_cfg = _make_moe_config(
            in_dtype=torch.bfloat16,
            swiglu_limit=0.0,
            swiglu_alpha=None,
            swiglu_beta=None,
            is_sequence_parallel=False,
            tp_megamoe=True,
        )
        moe_cfg.is_sequence_parallel = False
        calls = []

        class _FakeRoutedQuantMethod:
            def process_weights_after_loading(self, layer):
                calls.append("routed_processed")

        routed_qm = _FakeRoutedQuantMethod()
        ascend_cfg = SimpleNamespace(
            multistream_overlap_shared_expert=True,
            enable_shared_expert_dp=False,
            megamoe_shared_expert_fusion=False,
        )
        with (
            patch.object(se, "get_ascend_config", return_value=ascend_cfg),
            patch.object(se, "shared_expert_tp_enable", return_value=False),
        ):
            shared = se.AscendSharedExperts(
                layer=shared_layer,
                moe_config=moe_cfg,
                quant_type=QuantType.W4A8MXFP,
                quant_method=routed_qm,
            )

        self.assertFalse(shared.multistream_overlap)
        with patch.object(shared, "validate_consistency", side_effect=AssertionError("should not validate")):
            routed_qm.process_weights_after_loading(SimpleNamespace())
        self.assertEqual(calls, ["routed_processed"])

        shared.megamoe_shared_weights_ready = True
        shared.validate_consistency()


    def test_tp_megamoe_skips_duplicate_final_all_reduce(self):
        from vllm_ascend.ascend_forward_context import MoECommType
        from vllm_ascend.ops import register_custom_ops as custom_ops
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner

        moe_cfg = _make_moe_config(is_sequence_parallel=False, tp_size=8)
        moe_cfg.is_sequence_parallel = False
        moe_cfg.tp_group = SimpleNamespace(world_size=8)

        runner = AscendMoERunner.__new__(AscendMoERunner)
        torch.nn.Module.__init__(runner)
        runner.layer_name = "layer.2.mlp.experts"
        runner.moe_config = moe_cfg
        runner.routed_output_transform = None
        runner.ascend_shared_experts = None
        runner.routed_experts = SimpleNamespace(_tp_megamoe=object())

        self.assertTrue(runner._fused_output_is_reduced)
        self.assertFalse(runner._needs_final_output_reduction())

        ctx = SimpleNamespace(
            additional_kwargs={"moe_comm_type": MoECommType.ALLGATHER},
            no_compile_layers={runner.layer_name: runner},
        )
        states = torch.full((2, 4), 3.0)
        with (
            patch.object(custom_ops, "get_forward_context", return_value=ctx),
            patch.object(custom_ops, "_EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
            patch.object(custom_ops, "get_moe_comm_type_for_layer", return_value=MoECommType.ALLGATHER),
            patch.object(custom_ops, "_tensor_model_parallel_all_reduce_inplace", side_effect=AssertionError("duplicate AR")),
        ):
            self.assertTrue(custom_ops._routed_output_is_reduced(runner.layer_name))
            custom_ops._maybe_all_reduce_tensor_model_parallel_impl(states, runner.layer_name)
        self.assertTrue(torch.all(states == 3.0))


if __name__ == "__main__":
    unittest.main()
