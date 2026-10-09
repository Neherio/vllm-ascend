#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""Real-time (load-aware) token dispatch ratio for EPLB redundant experts.

This module implements *Scheme A*: instead of predicting the next window's
token distribution from the previous window, the dispatch ratio is derived from
the *current* window's load right before ``token_dispatch``, using a single
``all_reduce`` of a ``[num_experts]`` tensor.

The scheme is split into two parts with different lifetimes:

1. ``build_replica_table`` - a pure function of the *placement* (which logical
   expert is replicated on which rank).  It is rebuilt only when the placement
   changes (EPLB weight movement), which is a rare event.

2. ``build_dispatch_cycle`` - a pure function of the *current-window fixed
   load*.  It is rebuilt every step on device (no CPU/NPU sync) and maps each
   logical expert to a ``[cycle_len]`` sequence of global physical slots that
   spreads the expert's tokens across its replicas proportionally to each rank's
   free capacity.

The global physical id convention matches the rest of the fused-MoE pipeline::

    global_phys_id = local_slot + ep_rank * num_local_experts
"""

from __future__ import annotations

import numpy as np
import torch

# Granularity of the proportional split.  Larger values give finer ratios at the
# cost of a larger gather table; 16 gives 1/16 granularity, enough for top-k=8.
DEFAULT_DISPATCH_CYCLE_LEN = 16

# Minimum free capacity in tokens added to every rank so a rank with zero fixed
# load still receives a small share rather than being skipped entirely.
_FREE_CAPACITY_EPS = 1.0

# Number of fixed-point iterations for the joint water-filling split.  Each
# iteration is a handful of on-device broadcasts on tiny tensors, so this stays
# cheap; 4 rounds already damps the one-shot pile-on (overshoot) to a negligible
# level for typical ep_size <= 8 and ~16 redundant experts.
DEFAULT_WATERFILL_ITERS = 1


def build_replica_table(
    global_expert_map: torch.Tensor,
    num_local_experts: int,
) -> torch.Tensor:
    """Build the per-expert replica table from a global placement.

    ``global_expert_map`` is ``[ep_size, num_experts]`` of int32 where
    ``global_expert_map[r, e]`` is the local slot of logical expert ``e`` on
    rank ``r``, or ``-1`` if ``e`` is not placed on ``r``.

    Returns:
        ``replica_phys`` of shape ``[num_experts, ep_size]`` (int32).  Row ``e``
        lists the global physical ids of every replica of expert ``e`` in
        ascending ep-rank order, ``-1`` padded.  The width is fixed to
        ``ep_size`` (the maximum possible replica count, since an expert can be
        placed on at most one slot per rank) so the tensor shape is stable across
        EPLB weight movements and can be updated in place with ``copy_``.
    """
    ep_size, num_experts = global_expert_map.shape
    num_local_experts = int(num_local_experts)

    gmap = global_expert_map.detach().cpu().numpy().astype(np.int32)
    # Stable width: an expert appears at most once per rank, so at most ep_size
    # replicas.  Do NOT size by the current placement's max replica count, which
    # varies between the initial and rebalanced placements and breaks in-place
    # update of the layer's pre-allocated replica table.
    max_replicas = ep_size

    replica_phys = np.full((num_experts, max_replicas), -1, dtype=np.int32)
    filled = np.zeros((num_experts,), dtype=np.int32)
    for rank in range(ep_size):
        for e in range(num_experts):
            slot = int(gmap[rank, e])
            if slot < 0:
                continue
            replica_phys[e, filled[e]] = rank * num_local_experts + slot
            filled[e] += 1

    return torch.from_numpy(replica_phys)


def build_dispatch_cycle(
    replica_phys: torch.Tensor,
    fixed_load: torch.Tensor,
    num_local_experts: int,
    expert_load: torch.Tensor,
    cycle_len: int = DEFAULT_DISPATCH_CYCLE_LEN,
    num_iters: int = DEFAULT_WATERFILL_ITERS,
) -> torch.Tensor:
    """Build a per-step dispatch cycle via joint water-filling.

    ``fixed_load`` is ``[ep_size]``: the number of tokens in the current window
    that are *fixed* to each rank (non-redundant experts, i.e. experts with
    exactly one replica).  ``expert_load`` is ``[num_experts]``: the current
    window's token count per logical expert, used to weight how much each
    redundant expert contributes to the rank it is routed to.

    Redundant (fluid) experts are split across their replicas with a few rounds
    of iterative proportional fitting (Sinkhorn): alternate rank- and
    expert-normalisation of the fluid token matrix so it approaches both margins.
    The rank margin is the even-split water level minus the fixed load, so every
    rank's intake is capped at its target and the independent one-shot pile-on
    (overshoot) is removed.  Expert normalisation keeps each expert's total
    intact, so no tokens are dropped.

    Returns:
        ``cycle`` of shape ``[num_experts, cycle_len]`` (int32).  ``cycle[e, p]``
        is the global physical slot expert ``e`` maps to at cycle position ``p``.
        The whole operation runs on the input tensor's device.
    """
    device = replica_phys.device
    num_experts, max_replicas = replica_phys.shape
    ep_size = fixed_load.numel()

    valid = replica_phys >= 0  # [num_experts, max_replicas]
    replica_rank = replica_phys.div(num_local_experts, rounding_mode="floor").clamp(min=0).to(torch.int64)
    replica_count = valid.sum(dim=1)  # [num_experts]

    # Fluid experts (more than one replica) are the only ones whose split is
    # optimised; fixed experts always route fully to their single replica.
    w = expert_load.to(torch.float32)  # [num_experts]
    w_fluid = w.masked_fill(replica_count <= 1, 0.0)  # [num_experts]
    # 1-hot for fixed experts; even split is the default for fluid experts with
    # no tokens this window, keeping the cycle well-formed even if unused.
    even_frac = valid.to(torch.float32) / replica_count.clamp(min=1).unsqueeze(1)

    # Rank target = even-split water level minus the fixed load, clamped to >= 0
    # and renormalised so the targets sum to the total fluid load.  This is the
    # column margin Sinkhorn drives the fluid split towards; when a rank cannot
    # actually absorb its target (bottlenecked rank) it is only approximate, but
    # Sinkhorn still yields a balanced, token-preserving split.
    total_fixed = fixed_load.to(torch.float32).sum()
    total_fluid = w_fluid.sum()
    mean_rank = (total_fixed + total_fluid) / ep_size
    target = (mean_rank - fixed_load.to(torch.float32)).clamp(min=0.0)  # [ep_size]
    target_sum = target.sum()
    target = torch.where(
        target_sum > 0,
        target * (total_fluid / target_sum.clamp(min=_FREE_CAPACITY_EPS)),
        target,
    )

    # Iterative proportional fitting: alternate rank- and expert-normalisation.
    # Rank normalisation caps each rank's intake at its target (removes the
    # overshoot); expert normalisation restores each expert's total (no drop).
    x = even_frac * w_fluid.unsqueeze(1)  # [num_experts, max_replicas]
    for _ in range(num_iters):
        col = torch.zeros(ep_size, dtype=torch.float32, device=device)
        col.index_add_(0, replica_rank.reshape(-1), x.reshape(-1))
        x = x * (target / col.clamp(min=_FREE_CAPACITY_EPS))[replica_rank]
        row = x.sum(dim=1)
        x = x * (w_fluid / row.clamp(min=_FREE_CAPACITY_EPS)).unsqueeze(1)

    # Fractional split per expert, normalised to sum to 1.0 on the valid
    # replicas; fixed experts and zero-load fluid experts fall back to the even
    # split when their row is empty.
    x_sum = x.sum(dim=1, keepdim=True)
    # A fluid expert whose Sinkhorn split collapsed to (near-)zero — every
    # replica sits on a rank with no free capacity — must fall back to the even
    # split, not to a degenerate ``x / x_sum`` whose total is << 1 (which would
    # later push ``replica_idx`` past the padding and yield ``-1`` in ``cycle``).
    # Healthy fluid experts always carry an integer load >= 1, so ``x_sum`` is
    # either ~0 (collapsed) or >= 1; the 1-token threshold separates them.  The
    # ``clamp`` only guards the (discarded) else-branch against division by zero.
    frac = torch.where(x_sum > _FREE_CAPACITY_EPS, x / x_sum.clamp(min=_FREE_CAPACITY_EPS), even_frac)

    # Expand the fractional split directly into the per-position cycle.  For
    # position p, expert e is routed to the replica whose cumulative-fraction
    # interval contains the midpoint ``(p + 0.5) / cycle_len``; the replica index
    # is exactly the number of replicas whose cumulative fraction is ``<=`` that
    # midpoint.  This is a branch-free broadcast-compare + sum that gives a
    # round-to-nearest proportional allocation, and deliberately avoids
    # ``argsort``/``scatter_add`` (whose ``descending`` flag and tie-breaking
    # are fragile on NPU) and ``searchsorted`` (whose NPU fallback may sync).
    # Every padding slot ``j >= k`` has ``cum_frac[j] == 1.0``, which is strictly
    # greater than ``(p + 0.5) / cycle_len`` for every ``p``, so ``replica_idx``
    # is bounded by the replica count and never lands on a ``-1`` padding entry.
    cum_frac = frac.cumsum(dim=1)  # [num_experts, max_replicas]
    midpoints = (torch.arange(cycle_len, device=device, dtype=torch.float32).view(1, 1, -1) + 0.5) / cycle_len
    replica_idx = (cum_frac.unsqueeze(2) <= midpoints).sum(dim=1)  # [num_experts, cycle_len]
    replica_idx = replica_idx.clamp(max=max_replicas - 1)
    cycle = torch.gather(replica_phys, 1, replica_idx)  # [num_experts, cycle_len] int32

    return cycle
