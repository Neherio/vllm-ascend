#!/usr/bin/env python3
"""Offline replay of the EPLB inter-rank swap mechanism, with and without an
expert-affinity term.

Faithfully re-implements the *shape* of ``SwiftBalanceEplb``'s swap loop
(``expert_exchange_between_ranks`` / ``swap_experts_between_ranks``) from
``vllm_ascend/eplb/core/policy/policy_swift_balancer.py``:

* pairwise expert exchange between two ranks, one swap per iteration;
* objective = reduce the hottest rank's load (``min max(rank_load)``);
* ``num_max_com`` caps how many times any rank *pair* may exchange (D2D weight
  transfer budget), default 1 (matching the policy's ``num_max_com=1``);
* ``max_swap_times`` outer-loop cap (matching the policy's 100).

Two deliberate simplifications, both forced by what we *could* collect offline
(topk_ids only, no physical slot layout / moe_load):

1. We place LOGICAL experts (128) directly, i.e. we skip the redundant-expert
   reconfiguration pass (``redundant_expert_deployment``).  That pass needs the
   physical [num_ranks, 18] slot table which the collector did not save.
2. The objective is a scalar ``max(rank_load) + lam * affinity_cost`` where
   ``affinity_cost`` counts co-activated pairs that are split across ranks.
   This is the exact form we would add to ``swap_experts_between_ranks``.

It answers: under the REAL swap constraints (pairwise + num_max_com=1), how much
of the ~16% all_to_all reduction survives, and at what PTAR cost.

Usage:
    python replay_swap_affinity.py --dir /home/x30073879/topk \
        --num-moe-layers 48 --num-ranks 8
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np


# --- shared helpers (kept in sync with analyze_topk_coactivation.py) ---------

def load_merged(dir_path: str) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    files = sorted(glob.glob(os.path.join(dir_path, "moe_topk_ids_rank*.npz")))
    if not files:
        raise SystemExit(f"no moe_topk_ids_rank*.npz found in {dir_path}")
    topk_parts, call_parts = [], []
    top_k = num_experts = None
    for f in files:
        d = np.load(f)
        topk_parts.append(d["topk_ids"])
        call_parts.append(d["call_index"])
        if top_k is None:
            top_k = int(d["top_k"])
            num_experts = int(d["num_experts"])
    topk = np.concatenate(topk_parts, axis=0)
    call = np.concatenate(call_parts, axis=0)
    print(f"loaded {len(files)} rank file(s), {topk.shape[0]} tokens, "
          f"top_k={top_k}, recorded num_experts={num_experts}")
    return topk, call, top_k, num_experts, len(files)


def split_by_layer(call: np.ndarray, num_moe_layers: int) -> dict[int, np.ndarray]:
    layer_id = call % num_moe_layers
    return {l: np.flatnonzero(layer_id == l) for l in range(num_moe_layers)}


def cooccurrence_matrix(tokens: np.ndarray, top_k: int, num_experts: int) -> np.ndarray:
    if tokens.shape[0] == 0:
        return np.zeros((num_experts, num_experts), dtype=np.int64)
    pi, pj = np.triu_indices(top_k, k=1)
    a = tokens[:, pi].astype(np.int64)
    b = tokens[:, pj].astype(np.int64)
    mn = np.minimum(a, b).ravel()
    mx = np.maximum(a, b).ravel()
    ok = (mn != mx) & (mn >= 0) & (mn < num_experts) & (mx >= 0) & (mx < num_experts)
    C = np.zeros((num_experts, num_experts), dtype=np.int64)
    np.add.at(C, (mn[ok], mx[ok]), 1)
    C = C + C.T  # symmetric
    return C


def distinct_ranks(tokens: np.ndarray, assignment: np.ndarray, top_k: int) -> float:
    if tokens.shape[0] == 0:
        return 0.0
    ranks = assignment[tokens]
    s = np.sort(ranks, axis=1)
    dup = (s[:, 1:] == s[:, :-1]).sum(axis=1)
    return float((top_k - dup).mean())


def balance_only(load: np.ndarray, num_ranks: int, experts_per_rank: int) -> np.ndarray:
    """Least-loaded bin-packing (descending load) -> a balanced, affinity-blind start."""
    n = load.shape[0]
    assignment = np.full(n, -1, dtype=np.int64)
    rank_load = np.zeros(num_ranks, dtype=np.float64)
    rank_size = np.zeros(num_ranks, dtype=np.int64)
    for e in np.argsort(load)[::-1]:
        r = min((r for r in range(num_ranks) if rank_size[r] < experts_per_rank),
                key=lambda r: rank_load[r])
        assignment[e] = r
        rank_load[r] += load[e]
        rank_size[r] += 1
    return assignment


# --- the swap replay ---------------------------------------------------------

def swap_replay(
    w: np.ndarray,
    C: np.ndarray,
    assignment: np.ndarray,
    num_ranks: int,
    lam: float,
    ptar_budget: float,
    num_max_com: int = 1,
    max_swap_times: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-swap hill-climb on the joint objective.

    Objective to minimise: ``max(rank_load) + lam * affinity_cost``, where
    ``affinity_cost = sum_{i<j} C[i,j] * [assignment[i] != assignment[j]]``.

    * ``lam == 0``   -> pure load-balancing (replicates the current policy).
    * ``lam == inf`` -> pure affinity, gated only by ``ptar_budget``.
    A candidate swap is rejected if it would push ``max(rank_load)`` above
    ``ptar_budget * mean_load`` (so ``ptar_budget`` is a hard cap on PTAR).

    Returns (assignment, rank_load).
    """
    n = w.shape[0]
    assignment = assignment.copy()
    rank_load = np.zeros(num_ranks, dtype=np.float64)
    for e, r in enumerate(assignment):
        rank_load[r] += w[e]
    target = w.sum() / num_ranks
    load_cap = ptar_budget * target

    # A[e, r] = total co-activation of expert e with experts currently on rank r.
    A = np.zeros((n, num_ranks), dtype=np.float64)
    for r in range(num_ranks):
        A[:, r] = C[:, assignment == r].sum(axis=1)

    num_com = np.zeros((num_ranks, num_ranks), dtype=np.int64)

    for _ in range(max_swap_times):
        max_rank = int(np.argmax(rank_load))
        best_imp = 0.0
        best = None

        for sw in np.argsort(rank_load):
            if sw == max_rank:
                continue
            if num_com[max_rank, sw] >= num_max_com or num_com[sw, max_rank] >= num_max_com:
                continue

            ei_list = np.flatnonzero(assignment == max_rank)
            ej_list = np.flatnonzero(assignment == sw)
            if ei_list.size == 0 or ej_list.size == 0:
                continue

            EI, EJ = np.meshgrid(ei_list, ej_list, indexing="ij")
            wi = w[EI].astype(np.float64)
            wj = w[EJ].astype(np.float64)

            ml_after = rank_load[max_rank] - wi + wj
            sl_after = rank_load[sw] - wj + wi
            new_max = np.maximum(ml_after, sl_after)
            load_imp = rank_load[max_rank] - new_max

            # affinity improvement (cost decrease) of swapping ei (max_rank) <-> ej (sw)
            aff_imp = (
                -(A[EI, max_rank] - A[EI, sw])
                - (A[EJ, sw] - A[EJ, max_rank])
                - 2.0 * C[EI, EJ]
            )

            imp = load_imp + lam * aff_imp
            # hard PTAR cap: reject swaps that break the load budget
            imp[new_max > load_cap] = -np.inf

            idx = int(np.argmax(imp))
            if imp.flat[idx] > best_imp:
                best_imp = float(imp.flat[idx])
                best = (int(EI.flat[idx]), int(EJ.flat[idx]), sw)

        if best is None or best_imp <= 0.0:
            break

        ei, ej, sw = best
        assignment[ei], assignment[ej] = sw, max_rank
        rank_load[max_rank] += w[ej] - w[ei]
        rank_load[sw] += w[ei] - w[ej]
        A[:, max_rank] += C[:, ej] - C[:, ei]
        A[:, sw] += C[:, ei] - C[:, ej]
        num_com[max_rank, sw] += 1
        num_com[sw, max_rank] += 1

    return assignment, rank_load


def ptar(rank_load: np.ndarray) -> float:
    return float(rank_load.max() / rank_load.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--num-moe-layers", type=int, default=48)
    ap.add_argument("--num-ranks", type=int, default=8)
    args = ap.parse_args()

    topk, call, top_k, num_experts, n_ranks = load_merged(args.dir)
    num_experts = int(topk.max()) + 1
    experts_per_rank = num_experts // args.num_ranks
    layers = split_by_layer(call, args.num_moe_layers)

    # per-layer load + affinity + contiguous baseline assignment
    layer_data = {}
    for l in range(args.num_moe_layers):
        toks = topk[layers[l]]
        if toks.shape[0] == 0:
            continue
        load = np.bincount(toks.ravel(), minlength=num_experts).astype(np.float64)
        C = cooccurrence_matrix(toks, top_k, num_experts)
        layer_data[l] = (toks, load, C)

    contiguous = np.repeat(np.arange(args.num_ranks), experts_per_rank)[:num_experts]

    # ---- reference: balanced affinity-blind start ----
    bal_drs, bal_ptars = [], []
    for l, (toks, load, C) in layer_data.items():
        assign = balance_only(load, args.num_ranks, experts_per_rank)
        bal_drs.append(distinct_ranks(toks, assign, top_k))
        rl = np.zeros(args.num_ranks)
        for e, r in enumerate(assign):
            rl[r] += load[e]
        bal_ptars.append(ptar(rl))
    bal_dr = float(np.mean(bal_drs))
    print("\n=== offline swap replay (pairwise exchange, per layer) ===")
    print(f"balanced affinity-blind start: distinct-ranks={bal_dr:.3f} "
          f"PTAR={np.mean(bal_ptars):.3f} (reduction reference)")

    def run(curve_budgets, lam, num_max_com, start="balanced", label=""):
        print(f"\n[{label}] num_max_com={num_max_com} "
              f"{'load-only' if lam == 0 else 'affinity'}")
        for budget in curve_budgets:
            drs, pts = [], []
            for l, (toks, load, C) in layer_data.items():
                if start == "balanced":
                    init = balance_only(load, args.num_ranks, experts_per_rank)
                else:
                    init = contiguous.copy()
                assign, rl = swap_replay(
                    load, C, init, args.num_ranks, lam, budget, num_max_com=num_max_com
                )
                drs.append(distinct_ranks(toks, assign, top_k))
                pts.append(ptar(rl))
            red = 1.0 - np.mean(drs) / bal_dr
            tag = "inf" if budget >= 1e6 else f"{budget:.2f}"
            print(f"  PTAR-budget={tag:>5}: PTAR={np.mean(pts):.3f} "
                  f"distinct-ranks={np.mean(drs):.3f} reduction={red:>5.1%}")

    # [1] current policy (load-only), starting from the unbalanced contiguous split
    run([np.inf], lam=0.0, num_max_com=1, start="contiguous",
        label="current EPLB (load-only swap from contiguous)")

    # [2] affinity under a PTAR budget, real swap budget
    budgets = [1.00, 1.05, 1.10, 1.15, 1.20, 1.30, 1.50, 2.00, 1e9]
    run(budgets, lam=1e9, num_max_com=1, start="balanced",
        label="affinity, real swap budget")

    # [3] affinity under a PTAR budget, NO swap budget (upper bound of the mechanism)
    run(budgets, lam=1e9, num_max_com=100000, start="balanced",
        label="affinity, no num_max_com cap")


if __name__ == "__main__":
    main()
