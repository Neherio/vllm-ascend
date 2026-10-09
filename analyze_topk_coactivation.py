#!/usr/bin/env python3
"""Offline co-activation analysis for the EPLB expert-affinity study.

Reads the per-rank ``moe_topk_ids_rank*.npz`` files written by the
``SAVE_MOE_TOPK_IDS=1`` collector in ``moe_comm_method.py`` and answers two
questions:

1. How strong is the expert co-activation structure?  (co-occurrence matrix +
   concentration metrics)  This decides whether the affinity direction has any
   meat at all, independent of placement details.

2. How much can co-locating co-activated experts reduce the all_to_all volume?
   (distinct destination-ranks per token under the contiguous baseline vs. a
   greedy co-location clustering)  The reduction fraction maps linearly onto the
   measured ~20% dispatch+combine all_to_all.

The collector records the *logical* router selection per prefill step, tagged
with a monotonically increasing ``call_index``.  Layers fire in order within a
prefill step, so ``call_index % num_moe_layers`` recovers the layer id.

Usage:
    python analyze_topk_coactivation.py --dir /tmp/topk_probe \
        --num-moe-layers 48 --num-ranks 8
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def load_merged(dir_path: str) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Concatenate per-rank files into (topk_ids, call_index, top_k, num_experts, n_ranks)."""
    files = sorted(glob.glob(os.path.join(dir_path, "moe_topk_ids_rank*.npz")))
    if not files:
        raise SystemExit(f"no moe_topk_ids_rank*.npz found in {dir_path}")
    topk_parts, call_parts = [], []
    top_k = num_experts = None
    ranks = []
    for f in files:
        d = np.load(f)
        topk_parts.append(d["topk_ids"])
        call_parts.append(d["call_index"])
        ranks.append(int(d["ep_rank"]))
        if top_k is None:
            top_k = int(d["top_k"])
            num_experts = int(d["num_experts"])
    topk = np.concatenate(topk_parts, axis=0)
    call = np.concatenate(call_parts, axis=0)
    print(f"loaded {len(files)} rank file(s) (ranks {ranks}), "
          f"{topk.shape[0]} tokens, top_k={top_k}, num_experts={num_experts}")
    return topk, call, top_k, num_experts, len(files)


def split_by_layer(call: np.ndarray, num_moe_layers: int) -> dict[int, np.ndarray]:
    """Return per-layer token row indices: layer_id -> boolean mask."""
    layer_id = call % num_moe_layers
    return {l: np.flatnonzero(layer_id == l) for l in range(num_moe_layers)}


def cooccurrence_matrix(tokens: np.ndarray, top_k: int, num_experts: int) -> np.ndarray:
    """Count unordered expert pairs per layer.  tokens: [n_tokens, top_k] int."""
    if tokens.shape[0] == 0:
        return np.zeros((num_experts, num_experts), dtype=np.int64)
    pi, pj = np.triu_indices(top_k, k=1)  # top_k*(top_k-1)//2 pairs
    a = tokens[:, pi].astype(np.int64)
    b = tokens[:, pj].astype(np.int64)
    mn = np.minimum(a, b).ravel()
    mx = np.maximum(a, b).ravel()
    ok = (mn != mx) & (mn >= 0) & (mn < num_experts) & (mx >= 0) & (mx < num_experts)
    C = np.zeros((num_experts, num_experts), dtype=np.int64)
    np.add.at(C, (mn[ok], mx[ok]), 1)
    return C


def concentration_metrics(C: np.ndarray, top_pct: float = 0.01) -> dict:
    """How concentrated is the off-diagonal pair mass in the hottest pairs."""
    n = C.shape[0]
    # upper-triangle off-diagonal pair counts
    iu = np.triu_indices(n, k=1)
    pair_counts = C[iu].astype(np.float64)
    total = pair_counts.sum()
    if total == 0:
        return {"total_pairs": 0, "top_pct_frac": 0.0, "max_over_mean": 0.0,
                "nonzero_pairs": 0, "total_possible": len(pair_counts)}
    order = np.sort(pair_counts)[::-1]
    k = max(1, int(len(order) * top_pct))
    top_frac = order[:k].sum() / total
    mean = total / len(pair_counts)
    return {
        "total_pairs": int(total),
        "top_pct_frac": float(top_frac),
        "max_over_mean": float(order[0] / mean),
        "nonzero_pairs": int((pair_counts > 0).sum()),
        "total_possible": int(len(pair_counts)),
    }


def top_pairs(C: np.ndarray, k: int = 20) -> list[tuple[int, int, int]]:
    n = C.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = C[iu]
    idx = np.argsort(vals)[::-1][:k]
    return [(int(iu[0][i]), int(iu[1][i]), int(vals[i])) for i in idx]


def greedy_colocate(C: np.ndarray, num_ranks: int, experts_per_rank: int) -> np.ndarray:
    """Greedy co-location: assign the most co-activated pairs to the same rank.

    Returns assignment array [num_experts] -> rank id.  This is a heuristic, not
    the optimal clustering, but it bounds how much distinct-ranks can drop from
    pure affinity (ignoring the load-balance constraint EPLB also enforces).
    """
    n = C.shape[0]
    iu = np.triu_indices(n, k=1)
    order = np.argsort(C[iu])[::-1]  # pairs by co-occurrence, descending
    pairs = list(zip(iu[0][order], iu[1][order]))

    assignment = np.full(n, -1, dtype=np.int64)
    rank_size = np.zeros(num_ranks, dtype=np.int64)

    def assign(expert: int, rank: int) -> None:
        assignment[expert] = rank
        rank_size[rank] += 1

    # Phase 1: co-locate hot pairs.
    for i, j in pairs:
        ai, aj = assignment[i], assignment[j]
        if ai == -1 and aj == -1:
            # both free: find a rank with >= 2 free slots
            for r in range(num_ranks):
                if rank_size[r] <= experts_per_rank - 2:
                    assign(i, r)
                    assign(j, r)
                    break
        elif ai != -1 and aj == -1:
            if rank_size[ai] < experts_per_rank:
                assign(j, ai)
        elif aj != -1 and ai == -1:
            if rank_size[aj] < experts_per_rank:
                assign(i, aj)
        # both already assigned: nothing to do

    # Phase 2: place any leftovers into ranks with space (contiguous fill).
    for e in range(n):
        if assignment[e] == -1:
            for r in range(num_ranks):
                if rank_size[r] < experts_per_rank:
                    assign(e, r)
                    break
    assert (assignment >= 0).all(), "some experts left unassigned"
    return assignment


def greedy_colocate_constrained(
    C: np.ndarray,
    load: np.ndarray,
    num_ranks: int,
    experts_per_rank: int,
    slack: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy co-location with a per-rank load budget.

    Same pair-based greedy as ``greedy_colocate``, but an expert is only placed
    on a rank if the rank's load stays within ``target * (1 + slack)`` (where
    target = total_load / num_ranks).  The fill phase relaxes the budget when an
    expert cannot fit, so every expert is always placed; the returned rank_load
    therefore reflects the *actual* (possibly > budget) imbalance.

    Returns (assignment [num_experts] -> rank, rank_load [num_ranks]).
    """
    n = C.shape[0]
    load = np.asarray(load, dtype=np.float64)
    target = load.sum() / num_ranks
    budget = target * (1.0 + slack)

    iu = np.triu_indices(n, k=1)
    order = np.argsort(C[iu])[::-1]
    pairs = list(zip(iu[0][order], iu[1][order]))

    assignment = np.full(n, -1, dtype=np.int64)
    rank_load = np.zeros(num_ranks, dtype=np.float64)
    rank_size = np.zeros(num_ranks, dtype=np.int64)

    def can_place(rank: int, experts: list[int]) -> bool:
        return (
            rank_size[rank] + len(experts) <= experts_per_rank
            and rank_load[rank] + sum(load[e] for e in experts) <= budget
        )

    # Phase 1: co-locate hot pairs within the load budget.
    for i, j in pairs:
        ai, aj = assignment[i], assignment[j]
        if ai == -1 and aj == -1:
            for r in range(num_ranks):
                if can_place(r, [i, j]):
                    assignment[i] = assignment[j] = r
                    rank_load[r] += load[i] + load[j]
                    rank_size[r] += 2
                    break
        elif ai != -1 and aj == -1:
            if can_place(ai, [j]):
                assignment[j] = ai
                rank_load[ai] += load[j]
                rank_size[ai] += 1
        elif aj != -1 and ai == -1:
            if can_place(aj, [i]):
                assignment[i] = aj
                rank_load[aj] += load[i]
                rank_size[aj] += 1

    # Phase 2: fill leftovers into the least-loaded rank with space (best-fit-
    # decreasing in descending load order).  This balances the *leftover* load;
    # any residual PTAR above 1.0 is the genuine cost of phase 1's co-location.
    for e in np.argsort(load)[::-1]:
        if assignment[e] != -1:
            continue
        best_r = min(
            (r for r in range(num_ranks) if rank_size[r] < experts_per_rank),
            key=lambda r: rank_load[r],
        )
        assignment[e] = best_r
        rank_load[best_r] += load[e]
        rank_size[best_r] += 1

    return assignment, rank_load


def distinct_ranks(tokens: np.ndarray, assignment: np.ndarray, top_k: int) -> float:
    """Average number of distinct destination ranks per token."""
    if tokens.shape[0] == 0:
        return 0.0
    ranks = assignment[tokens]  # [n_tokens, top_k]
    s = np.sort(ranks, axis=1)
    dup = (s[:, 1:] == s[:, :-1]).sum(axis=1)
    return float((top_k - dup).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory containing moe_topk_ids_rank*.npz")
    ap.add_argument("--num-moe-layers", type=int, default=48)
    ap.add_argument("--num-ranks", type=int, default=8)
    ap.add_argument("--top-pairs", type=int, default=20)
    args = ap.parse_args()

    topk, call, top_k, num_experts, n_ranks = load_merged(args.dir)

    # The collector records the *physical* expert count (logical + redundant
    # copies, e.g. 128 + 16 = 144); the router only ever emits logical ids
    # (0..127 for a 128-expert model).  Recover the true logical count from the
    # data itself so the co-occurrence matrix and clustering are sized correctly.
    logical_experts = int(topk.max()) + 1
    if logical_experts != num_experts:
        print(f"NOTE: recorded num_experts={num_experts} is the physical count; "
              f"topk_ids max={logical_experts - 1} -> using logical num_experts={logical_experts}")
        num_experts = logical_experts

    experts_per_rank = num_experts // args.num_ranks
    if num_experts % args.num_ranks != 0:
        print(f"WARNING: num_experts={num_experts} not divisible by num_ranks={args.num_ranks}")

    layers = split_by_layer(call, args.num_moe_layers)
    print(f"\nper-layer token counts (sanity check, should be roughly uniform):")
    counts = np.array([layers[l].size for l in range(args.num_moe_layers)])
    print(f"  min={counts.min()}, max={counts.max()}, mean={counts.mean():.0f}")

    # --- Q1: co-activation concentration (per layer + aggregate) ---
    conc_all, max_over_mean_all = [], []
    C_agg = np.zeros((num_experts, num_experts), dtype=np.int64)
    for l in range(args.num_moe_layers):
        C = cooccurrence_matrix(topk[layers[l]], top_k, num_experts)
        C_agg += C
        m = concentration_metrics(C)
        conc_all.append(m["top_pct_frac"])
        max_over_mean_all.append(m["max_over_mean"])

    conc_all = np.array(conc_all)
    max_over_mean_all = np.array(max_over_mean_all)
    m_agg = concentration_metrics(C_agg)
    print("\n=== Q1: co-activation concentration ===")
    print(f"aggregate top-1% pairs capture {m_agg['top_pct_frac']:.1%} of all pair mass "
          f"({m_agg['total_pairs']} pairs, {m_agg['nonzero_pairs']}/{m_agg['total_possible']} nonzero)")
    print(f"aggregate max/mean pair count = {m_agg['max_over_mean']:.1f}x")
    print(f"per-layer top-1% fraction: min={conc_all.min():.1%} "
          f"median={np.median(conc_all):.1%} max={conc_all.max():.1%}")
    print(f"per-layer max/mean:        min={max_over_mean_all.min():.1f}x "
          f"median={np.median(max_over_mean_all):.1f}x max={max_over_mean_all.max():.1f}x")
    print(f"\ntop-{args.top_pairs} co-activated expert pairs (aggregate):")
    for i, j, c in top_pairs(C_agg, args.top_pairs):
        print(f"  experts {i:3d} & {j:3d}: {c}")

    # --- Q2: distinct-ranks headroom (contiguous vs greedy co-location) ---
    # Co-activation is layer-specific (per-layer concentration >> aggregate) and
    # EPLB placement is per-layer, so cluster PER LAYER and evaluate per layer.
    # Contiguous baseline matches the static generate_global_placement shape
    # (expert i -> rank i // experts_per_rank); EPLB's load-balancing reshuffles
    # this but stays affinity-blind, so it is a fair "no-affinity" baseline.
    baseline_assign = np.repeat(np.arange(args.num_ranks), experts_per_rank)[:num_experts]

    base_vals, greed_vals = [], []
    for l in range(args.num_moe_layers):
        toks = topk[layers[l]]
        if toks.shape[0] == 0:
            continue
        C = cooccurrence_matrix(toks, top_k, num_experts)
        greedy_assign = greedy_colocate(C, args.num_ranks, experts_per_rank)
        base_vals.append(distinct_ranks(toks, baseline_assign, top_k))
        greed_vals.append(distinct_ranks(toks, greedy_assign, top_k))
    base = float(np.mean(base_vals))
    greed = float(np.mean(greed_vals))
    base_arr = np.array(base_vals)
    greed_arr = np.array(greed_vals)
    red_arr = (base_arr - greed_arr) / base_arr
    print("\n=== Q2: distinct destination-ranks per token (drives all_to_all volume) ===")
    print(f"contiguous baseline (affinity-blind): {base:.3f} ranks/token")
    print(f"per-layer greedy co-location (affinity, no load cstr): {greed:.3f} ranks/token")
    print(f"mean reduction: {red_arr.mean():.1%} of the all_to_all volume "
          f"(per-layer min={red_arr.min():.1%} median={np.median(red_arr):.1%} max={red_arr.max():.1%})")

    # rough end-to-end estimate, assuming dispatch+combine all_to_all ~= 20% of prefill
    a2a_frac = 0.20
    print(f"\nif dispatch+combine all_to_all ≈ {a2a_frac:.0%} of prefill, "
          f"affinity co-location could save ≈ {a2a_frac * red_arr.mean():.1%} of prefill "
          f"(upper bound, ignores the load-balance cost)")

    # --- Q3: the real tradeoff --- co-locate under a load budget ---
    # Q2's greedy ignores the load-balance constraint EPLB also enforces, and
    # co-activated experts have *correlated* load (the same tokens select both),
    # so co-locating a hot cluster concentrates load onto one rank.  Derive the
    # per-expert load directly from topk_ids (bincount), build a load-balanced
    # affinity-blind baseline (least-loaded bin-packing, ~EPLB's actual starting
    # point), then sweep a per-rank load budget to trace (PTAR, reduction).
    print("\n=== Q3: load-constrained co-location (the real achievable) ===")
    print("per-layer expert load derived from topk_ids")
    print("baseline = load-balanced + affinity-blind (least-loaded bin-pack)")
    print("slack   PTAR(mean/max)   all_to_all reduction vs balanced baseline")

    def balance_only(load: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assign = np.full(num_experts, -1, dtype=np.int64)
        rl = np.zeros(args.num_ranks, dtype=np.float64)
        rs = np.zeros(args.num_ranks, dtype=np.int64)
        for e in np.argsort(load)[::-1]:
            r = min((r for r in range(args.num_ranks) if rs[r] < experts_per_rank),
                    key=lambda r: rl[r])
            assign[e] = r
            rl[r] += load[e]
            rs[r] += 1
        return assign, rl

    # per-layer load + balanced-baseline distinct-ranks, computed once and
    # keyed by layer id (the slack sweep reuses them).
    layer_load: dict[int, np.ndarray] = {}
    layer_bal_dr: dict[int, float] = {}
    bal_ptars = []
    for l in range(args.num_moe_layers):
        toks = topk[layers[l]]
        if toks.shape[0] == 0:
            continue
        load = np.bincount(toks.ravel(), minlength=num_experts).astype(np.float64)
        layer_load[l] = load
        assign, rl = balance_only(load)
        layer_bal_dr[l] = distinct_ranks(toks, assign, top_k)
        bal_ptars.append(rl.max() / rl.mean())
    bal_dr = float(np.mean(list(layer_bal_dr.values())))
    print(f"\nbalanced affinity-blind baseline: distinct-ranks={bal_dr:.3f} "
          f"PTAR={np.mean(bal_ptars):.3f} (max={max(bal_ptars):.3f})")
    print(f"(Q2 contiguous baseline distinct-ranks was {base:.3f}; "
          f"balanced reshuffle stays affinity-blind, so the two are comparable)")

    for slack in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0, 1e3):
        reds, ptars = [], []
        for l, load in layer_load.items():
            toks = topk[layers[l]]
            C = cooccurrence_matrix(toks, top_k, num_experts)
            assign, rank_load = greedy_colocate_constrained(
                C, load, args.num_ranks, experts_per_rank, slack
            )
            dr = distinct_ranks(toks, assign, top_k)
            reds.append(1.0 - dr / layer_bal_dr[l])
            target = load.sum() / args.num_ranks
            ptars.append(rank_load.max() / target if target > 0 else 1.0)
        print(f"{slack:>5.0%}  {np.mean(ptars):.3f}/{max(ptars):.3f}      "
              f"{np.mean(reds):>6.1%}  (min={min(reds):.1%} max={max(reds):.1%})")


if __name__ == "__main__":
    main()
