# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
from __future__ import annotations

import atexit
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoEConfig

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.moe_mlp import unified_apply_mlp
from vllm_ascend.ops.fused_moe.moe_runtime_args import (
    MoEFusedExpertsInput,
    MoEMlpComputeInput,
    MoEPrepareOutput,
    build_mlp_compute_input,
    build_token_dispatch_input,
)
from vllm_ascend.ops.fused_moe.prepare_finalize import (
    PrepareAndFinalize,
    PrepareAndFinalizeWithAll2All,
    PrepareAndFinalizeWithAllGather,
    PrepareAndFinalizeWithMC2,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    MoETokenDispatcher,
    TokenDispatcherWithAll2AllV,
    TokenDispatcherWithAllGather,
    TokenDispatcherWithMC2,
)
from vllm_ascend.quantization.quant_type import QuantType

_MoECommMethods: dict[MoECommType | None, MoECommMethod] = {}


# ---------------------------------------------------------------------------
# Prefill topk_ids profiling collector (co-activation / expert-affinity study).
#
# Opt-in via environment variables; a strict no-op otherwise.  Each EP rank
# records the *logical* router selection (topk_ids, before any log2phy/cycle
# remap) of the prefill tokens it owns, then flushes them to a per-rank .npz
# once a token budget is reached (or at process exit).  Layers fire in order
# within each prefill step, so `call_index % num_moe_layers` recovers the layer
# id in the offline analysis; ranks own disjoint tokens, so concatenating the
# per-rank files reconstructs the full prefill token set.
#
#   SAVE_MOE_TOPK_IDS=1                 enable collection
#   SAVE_MOE_TOPK_IDS_PATH=<dir>        output dir (default /tmp)
#   SAVE_MOE_TOPK_IDS_MAX_TOKENS=<n>    per-rank token budget (default 2_000_000)
#   SAVE_MOE_TOPK_IDS_FLUSH_EVERY=<n>   flush to disk every n tokens (default 50_000)
#
# The file is overwritten on every flush, so it always contains all data
# collected so far; a partial file appears within a few prefill requests even if
# the budget is never reached or the process is killed without a clean exit.
#
# NOTE: the .cpu() syncs below are on the prefill hot path.  They are gated
# behind SAVE_MOE_TOPK_IDS and are only meant for a one-off profiling run, never
# for TTFT/TPOT measurement.
# ---------------------------------------------------------------------------
_TOPK_COLLECT = {
    "enabled": False,
    "stopped": False,
    "path": "/tmp",
    "max_tokens": 2_000_000,
    "flush_every": 50_000,
    "next_flush": 50_000,
    "ep_rank": -1,
    "total_tokens": 0,
    "call_index": 0,
    "top_k": 0,
    "num_experts": 0,
    "topk_rows": [],  # list of cpu int32 [n_tokens, top_k]
    "call_rows": [],  # list of cpu int32 [n_tokens]  (prefill-call id)
}


def _init_topk_collector() -> None:
    state = _TOPK_COLLECT
    state["enabled"] = os.environ.get("SAVE_MOE_TOPK_IDS", "") == "1"
    if not state["enabled"]:
        return
    state["path"] = os.environ.get("SAVE_MOE_TOPK_IDS_PATH", "/tmp")
    try:
        state["max_tokens"] = int(os.environ.get("SAVE_MOE_TOPK_IDS_MAX_TOKENS", "2000000"))
    except ValueError:
        pass
    try:
        state["flush_every"] = int(os.environ.get("SAVE_MOE_TOPK_IDS_FLUSH_EVERY", "50000"))
    except ValueError:
        pass
    state["next_flush"] = state["flush_every"]
    os.makedirs(state["path"], exist_ok=True)
    logger.info(
        "[MoE topk collect] ENABLED: path=%s max_tokens=%d flush_every=%d",
        state["path"],
        state["max_tokens"],
        state["flush_every"],
    )
    atexit.register(_flush_topk_collector)


def _flush_topk_collector() -> None:
    state = _TOPK_COLLECT
    if not state["topk_rows"]:
        return
    total_tokens = state["total_tokens"]
    topk = np.concatenate(state["topk_rows"], axis=0).astype(np.int32)
    call = np.concatenate(state["call_rows"], axis=0).astype(np.int32)
    out_path = os.path.join(state["path"], f"moe_topk_ids_rank{state['ep_rank']}.npz")
    np.savez(
        out_path,
        topk_ids=topk,
        call_index=call,
        top_k=state["top_k"],
        num_experts=state["num_experts"],
        ep_rank=state["ep_rank"],
        total_tokens=total_tokens,
    )
    logger.info(
        "[MoE topk collect] rank%d: flushed %d tokens -> %s",
        state["ep_rank"],
        total_tokens,
        out_path,
    )


def _maybe_collect_prefill_topk_ids(topk_ids: torch.Tensor, num_experts: int, ep_rank: int) -> None:
    state = _TOPK_COLLECT
    if not state["enabled"] or state["stopped"]:
        return
    # Only real prefill serving steps: skip the profile/dummy runs that also see
    # large token counts, and skip decode (realtime_dispatch_status == prefill).
    if _EXTRA_CTX.in_profile_run or not _EXTRA_CTX.realtime_dispatch_status:
        return
    n = int(topk_ids.shape[0])
    if n == 0:
        return
    state["ep_rank"] = ep_rank
    if state["num_experts"] == 0:
        state["num_experts"] = int(num_experts)
        state["top_k"] = int(topk_ids.shape[1])
        logger.info(
            "[MoE topk collect] first prefill captured: top_k=%d num_experts=%d",
            state["top_k"],
            state["num_experts"],
        )
    state["topk_rows"].append(topk_ids.to(torch.int32).cpu().numpy())
    state["call_rows"].append(np.full(n, state["call_index"], dtype=np.int32))
    state["call_index"] += 1
    state["total_tokens"] += n
    if state["total_tokens"] >= state["next_flush"]:
        _flush_topk_collector()
        state["next_flush"] = state["total_tokens"] + state["flush_every"]
    if state["total_tokens"] >= state["max_tokens"]:
        state["stopped"] = True
        logger.info(
            "[MoE topk collect] reached max_tokens=%d, stopping collection",
            state["max_tokens"],
        )


_init_topk_collector()


def get_moe_comm_method(moe_comm_type: MoECommType | None) -> MoECommMethod | None:
    return _MoECommMethods.get(moe_comm_type)


def setup_moe_comm_method(moe_config):
    if moe_config.ep_size > 1:
        _MoECommMethods[MoECommType.ALLTOALL] = AlltoAllCommImpl(moe_config)
        _MoECommMethods[MoECommType.ALLGATHER] = AllGatherCommImpl(moe_config)
        _MoECommMethods[MoECommType.MC2] = MC2CommImpl(moe_config)
        _MoECommMethods[MoECommType.FUSED_MC2] = FusedMC2CommImpl(moe_config)
    else:
        _MoECommMethods[MoECommType.ALLGATHER] = AllGatherCommImpl(moe_config)


def set_gmmswigluquant_method():
    from vllm_ascend.ascend_config import get_ascend_config

    ascend_config = get_ascend_config()
    return ascend_config.ascend_fusion_config.fusion_ops_gmmswigluquant


@dataclass
class FusedExpertsResult:
    routed_out: torch.Tensor
    # This field is for shared experts and should be set by the MoE
    # communication method that supports shared experts in parallel with routed
    # experts.
    before_dispatch_evt: torch.npu.Event | None = None
    before_gmm2_evt: torch.npu.Event | None = None
    before_combine_evt: torch.npu.Event | None = None
    # For dynamic_eplb
    group_list_type: int = 1
    expert_tokens: torch.Tensor | None = None
    swiglu_limit: float = 0.0


class MoECommMethod(ABC):
    """Base class for MoE communication methods."""

    def __init__(self, moe_config: FusedMoEConfig):
        self.moe_config = moe_config

        self.token_dispatcher = self._get_token_dispatcher()
        self.prepare_finalize = self._get_prepare_finalize()
        self.use_fusion_ops = set_gmmswigluquant_method()

    def prepare(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        enable_shared_expert_dp: bool = False,
        replace_allreduce: bool = False,
        quant_type: QuantType = QuantType.NONE,
    ) -> MoEPrepareOutput:
        return self.prepare_finalize.prepare(
            hidden_states,
            router_logits,
            enable_shared_expert_dp,
            replace_allreduce,
            quant_type,
        )

    def finalize(
        self,
        hidden_states: torch.Tensor,
        reduce_results: bool,
        padded_hidden_states_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        hidden_states = self.prepare_finalize.finalize(hidden_states, reduce_results, padded_hidden_states_shape)
        return hidden_states

    def fused_experts(
        self,
        fused_experts_input: MoEFusedExpertsInput,
    ):
        # Check constraints
        assert fused_experts_input.hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int8,
            torch.float8_e4m3fn,
            torch.uint8,
        ], f"Unsupported hidden_states dtype: {fused_experts_input.hidden_states.dtype}"

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        assert moe_comm_method is not None, "Missing communication context"

        before_dispatch_evt = torch.npu.current_stream().record_event()
        routed_topk_ids = self._remap_topk_ids(fused_experts_input)

        token_dispatch_input = build_token_dispatch_input(
            fused_experts_input=fused_experts_input,
            topk_ids=routed_topk_ids,
        )
        token_dispatch_output = self.token_dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        mlp_compute_input = build_mlp_compute_input(
            fused_experts_input=fused_experts_input,
            token_dispatch_output=token_dispatch_output,
            use_fusion_ops=self.use_fusion_ops,
        )

        mlp_output, before_gmm2_evt = self._apply_mlp(mlp_compute_input)

        before_combine_evt = torch.npu.current_stream().record_event()
        routed_out = self.token_dispatcher.token_combine(
            hidden_states=mlp_output,
            combine_metadata=token_dispatch_output.combine_metadata,
        )

        return FusedExpertsResult(
            routed_out=routed_out,
            before_dispatch_evt=before_dispatch_evt,
            before_gmm2_evt=before_gmm2_evt,
            before_combine_evt=before_combine_evt,
            group_list_type=token_dispatch_output.group_list_type,
            expert_tokens=token_dispatch_output.group_list,
            swiglu_limit=fused_experts_input.swiglu_limit,
        )

    def _remap_topk_ids(self, fused_experts_input: MoEFusedExpertsInput) -> torch.Tensor:
        """Map logical expert ids to global physical slots before dispatch.

        Two modes:
        - Static (original): ``log2phy[topk_ids]``, a fixed 1-D round-robin map.
        - Predictive (Scheme B), prefill only: when ``dispatch_cycle`` is
          present *and* the current window is a prefill step, gather through the
          cycle baked at EPLB algorithm time from the predicted load, so the
          remap is a pure gather with zero per-step collective.  Decode keeps
          the static path (zero extra collective) since it is the
          latency-sensitive phase.
        """
        routing = fused_experts_input.routing
        topk_ids = fused_experts_input.topk_ids

        # Co-activation profiling: record the logical topk_ids on prefill before
        # any remap (gated behind SAVE_MOE_TOPK_IDS, no-op otherwise).
        _maybe_collect_prefill_topk_ids(topk_ids, self.moe_config.num_experts, self.token_dispatcher.ep_rank)

        # Predictive (Scheme B): the dispatch cycle was baked at EPLB algorithm
        # time from the predicted load, so the remap is a pure gather with zero
        # per-step collective.  Applied to PREFILL only (via the prefill
        # classifier); decode falls through to the zero-communication static
        # log2phy gather.
        if routing.dispatch_cycle is not None and _EXTRA_CTX.realtime_dispatch_status:
            cycle = routing.dispatch_cycle
            num_tokens = topk_ids.shape[0]
            top_k = topk_ids.shape[1]
            pos = torch.arange(num_tokens, device=topk_ids.device) % cycle.shape[1]
            pos = pos.unsqueeze(1).expand(num_tokens, top_k)
            routed_topk_ids = cycle[topk_ids.to(torch.int64), pos]

            # Debug: print the global static vs predictive PTAR.  Gated behind
            # DEBUG_EPLB_PTAR because it needs an all_reduce of the per-expert
            # counts (the one collective predictive otherwise avoids) plus
            # NPU->CPU syncs, which would bias TTFT/TPOT measurement.
            if os.environ.get("DEBUG_EPLB_PTAR"):
                num_local_experts = self.moe_config.num_local_experts
                num_experts = cycle.shape[0]
                ep_size = self.token_dispatcher.ep_size
                device = topk_ids.device

                # 1. Per-logical-expert token counts -> global via all_reduce.
                flat_ids = topk_ids.reshape(-1).to(torch.int64)
                local_count = torch.zeros(num_experts, dtype=torch.int64, device=device)
                local_count.index_add_(0, flat_ids, torch.ones_like(flat_ids))
                global_load = local_count.to(torch.float32)
                dist.all_reduce(global_load, group=self.token_dispatcher.ep_group)

                # 2. Static rank load: the deterministic log2phy map spreads each
                #    redundant expert across its replicas via a per-rank round-robin
                #    (replica_index = (tp_rank + dp_like_rank + key) % num_dup), so
                #    the effective split is *even*: each replica receives 1/num_replicas
                #    of the expert's tokens.  Model it as an even split; a single-replica
                #    assignment (ep_rank 0's log2phy alone) would overstate static PTAR.
                replica_count = (routing.replica_phys >= 0).sum(dim=1).clamp(min=1)
                replica_rank = routing.replica_phys.div(num_local_experts, rounding_mode="floor").clamp(min=0).to(torch.int64)
                even_frac = (routing.replica_phys >= 0).to(torch.float32) / replica_count.unsqueeze(1)
                static_rank_load = torch.zeros(ep_size, dtype=torch.float32, device=device)
                static_rank_load.index_add_(0, replica_rank.reshape(-1), (even_frac * global_load.unsqueeze(1)).reshape(-1))

                # 3. Predictive rank load: tokens under the frozen dispatch cycle.
                cycle_len = cycle.shape[1]
                cycle_rank = cycle.div(num_local_experts, rounding_mode="floor").to(torch.int64)
                slot_weight = (global_load / cycle_len).unsqueeze(1).expand(num_experts, cycle_len).contiguous()
                predictive_rank_load = torch.zeros(ep_size, dtype=torch.float32, device=device)
                predictive_rank_load.index_add_(0, cycle_rank.reshape(-1), slot_weight.reshape(-1))

                if self.token_dispatcher.ep_rank == 0:
                    static_ptar = static_rank_load.max() / static_rank_load.mean().clamp(min=1.0)
                    predictive_ptar = predictive_rank_load.max() / predictive_rank_load.mean().clamp(min=1.0)
                    total_tokens = int(local_count.sum().item())
                    redundant_mask = (replica_count > 1).to(torch.int64)
                    fluid_tokens = int((local_count * redundant_mask).sum().item())
                    num_redundant = int(redundant_mask.sum().item())
                    fluid_ratio = fluid_tokens / total_tokens if total_tokens > 0 else 0.0
                    print(
                        f"[MoE Predictive] ep_rank0 fluid={fluid_tokens}/{total_tokens} "
                        f"({fluid_ratio:.1%}, {num_redundant} redundant experts) | "
                        f"global static PTAR={static_ptar.item():.3f} | global predictive PTAR={predictive_ptar.item():.3f}"
                    )

            return routed_topk_ids

        # Static fallback: no predictive dispatch cycle active this step
        # (decode phase, or EPLB has not produced a cycle yet), so keep the
        # zero-communication static log2phy gather.
        if routing.log2phy is not None:
            return routing.log2phy[topk_ids]
        return topk_ids

    def _apply_mlp(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        return unified_apply_mlp(mlp_compute_input=mlp_compute_input)

    @abstractmethod
    def _get_token_dispatcher(self) -> MoETokenDispatcher:
        raise NotImplementedError("_get_token_dispatcher function not implemented.")

    @abstractmethod
    def _get_prepare_finalize(self) -> PrepareAndFinalize:
        raise NotImplementedError("_get_prepare_finalize function not implemented.")


class AllGatherCommImpl(MoECommMethod):
    """This implementation is the same as NativeAllGatherCommImpl,
    but uses NPU-specific ops for better performance.

    This implementation should be compatible with all scenarios, and
    thus it is the default implementation for MoE communication methods.
    It uses `torch_npu.npu_moe_init_routing_v2` for pre-processing
    and `torch_npu.npu_moe_token_unpermute` for post-processing
    to handle the token-to-expert mapping and communication efficiently.

    NOTE(Yizhou): TBH, it is really weird that we were supposed to use
    `torch_npu.npu_moe_init_routing_v2` and `torch_npu.npu_moe_finalize_routing`
    or `torch_npu.npu_moe_token_permute` and `torch_npu.npu_moe_token_unpermute`
    for pre-processing and post-processing, respectively.
    But `npu_moe_finalize_routing` will lead to accuracy issues so we have to
    use `torch_npu.npu_moe_token_unpermute` instead.
    This is a workaround and should be removed after the issue is fixed.
    """

    def _get_token_dispatcher(self):
        return TokenDispatcherWithAllGather(
            top_k=self.moe_config.experts_per_token,
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
        )

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithAllGather(self.moe_config)


class MC2CommImpl(MoECommMethod):
    """This implementation is for the scenarios listed below:
    1. `enable_expert_parallel=True`.
    2. `npu_moe_distribute_dispatch` and `npu_moe_distribute_combine` are available.
    3. `enable_expert_parallel=False` is not supported.

    This implementation uses the MC2 communication method, which is optimized for
    Communication and Computation parallelism on Ascend devices.
    """

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithMC2()

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithMC2(self.moe_config)


class AlltoAllCommImpl(MoECommMethod):
    """This implementation is for the scenarios listed below:
    1. `enable_expert_parallel=True`.
    2. `npu_grouped_matmul` is available.

    This implementation uses all-to-all communication to exchange tokens
    between data parallel ranks before and after the MLP computation. It should
    have better performance than AllGatherCommImpl when DP size > 1.
    """

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithAll2AllV(
            top_k=self.moe_config.experts_per_token,
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
        )

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithAll2All(self.moe_config)


class FusedMC2CommImpl(MoECommMethod):
    """This implementation is for the scenarios listed below:
    1. `enable_expert_parallel=True`.
    2. `npu_moe_distribute_dispatch` and `npu_moe_distribute_combine` are available.
    3. `enable_expert_parallel=False` is not supported.

    This implementation uses the MC2 communication method, which is optimized for
    Communication and Computation parallelism on Ascend devices.
    """

    def __init__(self, moe_config):
        super().__init__(moe_config)
        if get_ascend_config().enable_fused_mc2 == 1:
            self.expert_token_nums = torch.zeros([self.moe_config.num_local_experts], dtype=torch.int32, device="npu")
        else:
            self.expert_token_nums = None

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithMC2()

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithMC2(self.moe_config)

    def fused_experts(
        self,
        fused_experts_input: MoEFusedExpertsInput,
    ):
        assert not (fused_experts_input.weights.w1_scale is None or fused_experts_input.weights.w2_scale is None), (
            "w1_scale and w2_scale cannot be None for FusedMC2CommImpl."
        )

        assert isinstance(self.token_dispatcher, TokenDispatcherWithMC2), (
            "token_dispatcher must be an instance of TokenDispatcherWithMC2."
        )

        # Apply log2phy if needed
        topk_ids = fused_experts_input.topk_ids
        if fused_experts_input.routing.log2phy is not None:
            topk_ids = fused_experts_input.routing.log2phy[topk_ids]

        expert_tokens = None
        if get_ascend_config().enable_fused_mc2 == 1:
            assert not (
                fused_experts_input.weights.w1_scale_bias is None or fused_experts_input.weights.w2_scale_bias is None
            ), "w1_scale_bias and w2_scale_bias cannot be None when enable_fused_mc2=1."

            out = torch.empty_like(fused_experts_input.hidden_states)
            torch.ops._C_ascend.dispatch_ffn_combine(  # type: ignore
                x=fused_experts_input.hidden_states,
                weight1=fused_experts_input.weights.w1,
                weight2=fused_experts_input.weights.w2,
                expert_idx=topk_ids,
                scale1=fused_experts_input.weights.w1_scale,
                scale2=fused_experts_input.weights.w2_scale,
                bias1=fused_experts_input.weights.w1_scale_bias,
                bias2=fused_experts_input.weights.w2_scale_bias,
                probs=fused_experts_input.topk_weights.to(torch.float32),
                group=self.token_dispatcher.moe_all_to_all_group_name,
                max_output_size=get_ascend_config().mega_moe_max_tokens,
                swiglu_limit=fused_experts_input.swiglu_limit,
                x_active_mask=fused_experts_input.routing.mc2_mask,
                out=out,
                expert_token_nums=self.expert_token_nums,
            )
            expert_tokens = self.expert_token_nums
        elif get_ascend_config().enable_fused_mc2 == 2:
            assert fused_experts_input.routing.expert_map is not None, "expert_map cannot be None."
            out, expert_tokens = torch.ops._C_ascend.dispatch_gmm_combine_decode(  # type: ignore
                x=fused_experts_input.hidden_states,
                expert_ids=topk_ids,
                gmm1_permuted_weight=fused_experts_input.weights.w1,
                gmm1_permuted_weight_scale=fused_experts_input.weights.w1_scale,
                gmm2_weight=fused_experts_input.weights.w2,
                gmm2_weight_scale=fused_experts_input.weights.w2_scale,
                expert_smooth_scales=None,
                expert_scales=fused_experts_input.topk_weights.to(torch.float32),
                group_ep=self.token_dispatcher.moe_all_to_all_group_name,
                ep_rank_size=self.token_dispatcher.ep_world_size,
                ep_rank_id=self.token_dispatcher.ep_rank_id,
                moe_expert_num=self.moe_config.num_experts,
                global_bs=self.token_dispatcher.global_bs,
            )
        else:
            raise ValueError(f"Wrong value of {get_ascend_config().enable_fused_mc2=}")
        return FusedExpertsResult(
            routed_out=out, expert_tokens=expert_tokens, swiglu_limit=fused_experts_input.swiglu_limit
        )
