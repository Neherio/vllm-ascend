#!/usr/bin/env python3
"""A/B alternating-domain TTFT benchmark for EPLB real-time dispatch.

Runs two domains (A, B) with deliberately disjoint vocabularies in strict
alternation so the slow EPLB weight-movement never converges to a placement that
is optimal for the *next* request: every request is a "cold" domain switch, which
is exactly where the fast real-time dispatch (Scheme A) has room to shave the
peak.

Usage: run this SAME script twice against the server and compare TTFT —
    once with ``realtime_dispatch: false`` and once with ``true``.
The prompt order, lengths, and cache-miss prefixes are identical in both runs;
the only thing that changes is the real-time dispatch toggle.  A lower TTFT on
the ``true`` run is the real-time dispatch's contribution.
"""

import json
import math
import statistics
import time
import uuid

import requests

BASE_URL = "http://localhost:8889/v1/chat/completions"
# Confirm with: curl -s localhost:8889/v1/models
MODEL = "Qwen3-30B-A3B"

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
)

# ~28K input tokens at ~40 tokens/snippet; keep well under the 40960 context limit.
REPEAT = 700
MAX_NEW_TOKENS = 50


def build_prompt(domain_text, seq):
    """Unique prefix at the START breaks automatic prefix caching, so every
    request is a genuine prefill (cache miss), not a decode-only hit."""
    return f"doc {seq} {uuid.uuid4().hex} start. " + domain_text * REPEAT


def measure_ttft(prompt):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_completion_tokens": MAX_NEW_TOKENS,
        "temperature": 0,
    }
    t0 = time.perf_counter()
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
            choices = obj.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content")
            if content:
                return (time.perf_counter() - t0) * 1000.0  # ms
    return None


def percentile(sorted_samples, p):
    if not sorted_samples:
        return float("nan")
    idx = min(len(sorted_samples) - 1, math.ceil(len(sorted_samples) * p) - 1)
    return sorted_samples[max(0, idx)]


def main():
    WARMUP = 5
    MEASURE = 10
    samples = []

    for i in range(WARMUP + MEASURE):
        domain = DOMAIN_A if i % 2 == 0 else DOMAIN_B
        tag = "A" if i % 2 == 0 else "B"
        t = measure_ttft(build_prompt(domain, i))
        if i < WARMUP:
            label = f"[warmup {i}]"
        else:
            label = f"[measure {i - WARMUP}]"
            if t is not None:
                samples.append(t)
        print(f"{label} domain={tag} ttft={t:.1f}ms" if t else f"{label} domain={tag} NO TOKEN")

    if not samples:
        print("no valid samples")
        return

    samples.sort()
    print(f"\n=== TTFT (ms) over {len(samples)} samples ===")
    print(
        f"mean={statistics.mean(samples):.1f}  median={statistics.median(samples):.1f}  "
        f"p90={percentile(samples, 0.90):.1f}  p99={percentile(samples, 0.99):.1f}  "
        f"max={samples[-1]:.1f}"
    )


if __name__ == "__main__":
    main()
