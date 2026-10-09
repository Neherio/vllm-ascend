#!/usr/bin/env python3
"""Whole-wave A/B prefill benchmark for EPLB real-time dispatch.

The original mixed version sent 8A+8B in every wave, so each step's load was a
stable 50/50 blend and the EPLB placement had nothing stale to fix.  This
version sends each wave as a SINGLE domain and alternates (wave 0 = all A,
wave 1 = all B, ...).  Combined with SHORT prompts (expert-compute-heavy) and a
realistic EPLB update interval, this is the regime where the static placement
goes stale on every other wave and real-time dispatch (Scheme A) has real
imbalance to absorb.

Run twice (realtime_dispatch off / on, server-side) and compare per-domain TTFT.
On the "off" run expect the stale domain to be slower; on the "on" run expect the
A/B gap to shrink.

NOTE on staleness: EPLB re-places experts on a slow cycle (heat-collection +
algorithm + num_moe_layers weight-movement steps).  With realistic intervals the
placement is essentially frozen during this benchmark, so which domain is
"stale" is set by whatever load the server saw before this run.  WARMUP_ROUNDS
below nudges it toward domain A, but a single EPLB cycle is >= ~50 steps even at
interval=1 (>= ~700 steps at default intervals), so a few warmup waves will NOT
finish a cycle — raise WARMUP_ROUNDS if you want the placement to actually move.
"""

import json
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import requests

BASE_URL = "http://localhost:8889/v1/chat/completions"
# Confirm with: curl -s localhost:8889/v1/models
MODEL = "/home/x30073879/Qwen3-30B-A3B"

# Two domains with disjoint vocabularies -> different expert clusters.
DOMAIN_A = (
    "ERROR 2026-09-07T14:23:11.847Z [worker-7] failed to serialize response "
    "timeout=3000ms retry=3 node=10.0.4.21 queue_depth=128 latency_p99=187ms "
    "status=502 upstream=lb-03 trace_id="
)
DOMAIN_B = (
    "The committee carefully reviewed the proposal and concluded that the "
    "projected benefits would substantially outweigh the anticipated costs "
    "over the relevant planning horizon, subject to further analysis of the "
    "underlying assumptions regarding revenue growth, operating margins, and "
    "capital expenditure requirements before any final investment decision "
    "could be made by the board of directors during the quarterly review "
    "meeting scheduled for next month at the corporate headquarters in the "
    "downtown financial district of the city on a clear Tuesday morning in early autumn"
)

# Short prompts (~1.7K tokens) so attention does not dominate.  Both domains are
# padded to ~85 tokens/snippet so A and B waves have IDENTICAL prefill size; the
# ~36-token unique prefix breaks prefix caching.  16 x ~1.7K ~= 27.8K tokens per
# wave, safely under --max-num-batched-tokens=32768 (no chunked prefill).
REPEAT = 20
MAX_NEW_TOKENS = 32

CONCURRENCY = 16      # match --max-num-seqs
ROUNDS = 8            # measurement waves, alternating A/B (keep even)
WARMUP_ROUNDS = 4     # warmup waves, all domain A (nudge placement toward A)


def build_prompt(domain, seq):
    """Unique prefix at the START breaks automatic prefix caching."""
    return f"doc {seq} {uuid.uuid4().hex} start. " + domain * REPEAT


def send_one(prompt):
    """Return (ttft_ms, total_ms, out_tokens) for one request."""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_completion_tokens": MAX_NEW_TOKENS,
        "temperature": 0,
    }
    t0 = time.perf_counter()
    ttft = None
    out_tokens = 0
    with requests.post(BASE_URL, json=payload, stream=True, timeout=1200) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            content = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if content:
                out_tokens += 1
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
    return ttft, (time.perf_counter() - t0) * 1000.0, out_tokens


def run_wave(domain, seq_base):
    """Send one full wave of CONCURRENCY requests on a single domain."""
    prompts = [build_prompt(domain, seq_base + i) for i in range(CONCURRENCY)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
        results = list(ex.map(send_one, prompts))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ttfts = [x[0] for x in results if x[0] is not None]
    out_tokens = sum(x[2] for x in results)
    return ttfts, wall_ms, out_tokens


def _pct(samples, p):
    if not samples:
        return float("nan")
    idx = min(len(samples) - 1, int(len(samples) * p) - 1)
    return samples[max(0, idx)]


def main():
    prefill_tokens_per_prompt = REPEAT * 85 + 36

    print(f"=== warmup x{WARMUP_ROUNDS} (all domain A) ===", flush=True)
    for r in range(WARMUP_ROUNDS):
        ttfts, wall_ms, _ = run_wave(DOMAIN_A, r * CONCURRENCY)
        if ttfts:
            print(f"  [warmup {r}] wall={wall_ms:.0f}ms  max_ttft={max(ttfts):.0f}ms", flush=True)
        else:
            print(f"  [warmup {r}] NO TOKEN", flush=True)

    print(f"\n=== measure x{ROUNDS} (alternating A/B) ===", flush=True)
    samples = {"A": [], "B": []}
    for r in range(ROUNDS):
        tag = "A" if r % 2 == 0 else "B"
        domain = DOMAIN_A if tag == "A" else DOMAIN_B
        ttfts, wall_ms, out_tokens = run_wave(domain, (WARMUP_ROUNDS + r) * CONCURRENCY)
        samples[tag].extend(ttfts)
        throughput = CONCURRENCY * prefill_tokens_per_prompt / (wall_ms / 1000.0)
        if ttfts:
            print(
                f"  [wave {r}] domain={tag} wall={wall_ms:.0f}ms  max_ttft={max(ttfts):.0f}ms  "
                f"throughput={throughput:.0f} tok/s",
                flush=True,
            )
        else:
            print(f"  [wave {r}] domain={tag} NO TOKEN", flush=True)

    print("\n=== TTFT (ms) per domain ===")
    for tag in ("A", "B"):
        s = sorted(samples[tag])
        if not s:
            print(f"  domain {tag}: no valid samples")
            continue
        print(
            f"  domain {tag}: n={len(s)}  mean={statistics.mean(s):.1f}  "
            f"median={statistics.median(s):.1f}  p90={_pct(s, 0.9):.1f}  max={s[-1]:.1f}"
        )

    all_ttft = sorted(samples["A"] + samples["B"])
    if all_ttft:
        print(f"\n=== TTFT (ms) overall (n={len(all_ttft)}) ===")
        print(
            f"  mean={statistics.mean(all_ttft):.1f}  median={statistics.median(all_ttft):.1f}  "
            f"p90={_pct(all_ttft, 0.9):.1f}  max={all_ttft[-1]:.1f}"
        )


if __name__ == "__main__":
    main()
