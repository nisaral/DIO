#!/usr/bin/env python3
"""Scheduler-only overhead of the conformal gate (no network, no engine).

Usage: python scripts/bench_gate_overhead.py [n_decisions]
Run on an otherwise idle machine; writes results_conformal/overhead_microbench.json
as {"<mode>_<replicas>": [median_pick_us, median_feedback_us]}.
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dio.scheduler import Scheduler  # noqa: E402


def bench(mode: str, n_workers: int, n: int):
    s = Scheduler(
        strategy="nlms",
        admission_off=(mode == "rank_only"),
        admission_mode=mode,
        slo_ms=1e9,
        use_engine_metrics=False,
    )
    for i in range(n_workers):
        s.register(f"w{i}")
    rng = random.Random(0)
    picks, feeds = [], []
    for i in range(n):
        tok = rng.choice([60, 120, 300, 600])
        t0 = time.perf_counter_ns()
        wid, dec = s.pick(f"prompt {i % 500}", tokens=tok)
        t1 = time.perf_counter_ns()
        s.feedback(wid, 100 + 10 * tok, tok, decision=dec)
        t2 = time.perf_counter_ns()
        picks.append((t1 - t0) / 1000.0)
        feeds.append((t2 - t1) / 1000.0)
    return statistics.median(picks), statistics.median(feeds)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    out = {}
    for n_workers in (2, 8, 32):
        for mode in ("rank_only", "conformal"):
            out[f"{mode}_{n_workers}"] = bench(mode, n_workers, n)
            print(mode, n_workers, "pick %.1f us  feedback %.1f us" % out[f"{mode}_{n_workers}"])
    dest = ROOT / "results_conformal" / "overhead_microbench.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
