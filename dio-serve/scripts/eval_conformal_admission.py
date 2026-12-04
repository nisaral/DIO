#!/usr/bin/env python3
"""
Evaluate conformal admission without a GPU.

Part 1 -- log replay.  Every committed run was served with admission disabled,
so each request has a routed worker, a token feature and a realised latency.
We rebuild the ranker's prediction for each request (logged value when present,
otherwise by replaying the same DualTimescaleNLMS over the logged sequence) and
ask what each admission gate *would* have done.  A gate only sees the latency of
requests it admits (censored feedback).  The routed worker is fixed by the log,
so replay measures calibration of the admit/reject decision, not re-routing.

Part 2 -- discrete-event simulation.  The real ``Scheduler`` object is driven by
a virtual-time simulator: Poisson arrivals, two unequal replicas, load-dependent
slowdown, noisy output length, and an optional mid-run throttle of the fast
replica.  This exercises concurrency, re-routing and delayed feedback.

Outputs: results_conformal/summary.json, REPORT.md, fig_conformal_*.png
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import statistics
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dio.scheduler import (  # noqa: E402
    AdmissionError,
    ConformalCalibrator,
    DualTimescaleNLMS,
    Scheduler,
)

Run = List[Tuple[str, float, float]]  # (worker, predicted_ms, actual_ms)


# --------------------------------------------------------------------------- #
# Part 1: replay
# --------------------------------------------------------------------------- #
def load_workshop_runs(path: Path) -> Dict[str, List[Run]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, List[Run]] = {}
    for reg, label in (("W3_regime_a", "dual-T4 matched"), ("W4_regime_c_throttle", "dual-T4 x2 delay")):
        runs: List[Run] = []
        for strat, block in d[reg]["strategies"].items():
            if strat not in ("nlms", "round_robin", "least_loaded"):
                continue  # RLS arm logs the NLMS shadow model; keep NLMS-scored arms
            for row in block["per_seed"]:
                samples = ((row.get("prediction") or {}).get("prediction_block") or {}).get("samples") or []
                run = [(s["worker_id"], float(s["predicted"]), float(s["actual"])) for s in samples]
                if run:
                    runs.append(run)
        out[label] = runs
    return out


def load_regime_d_runs(path: Path) -> Dict[str, List[Run]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    runs: List[Run] = []
    for strat, rows in d["D1_strategy_head_to_head"]["per_seed"].items():
        if strat == "rls":
            continue
        for row in rows:
            preds: Dict[str, DualTimescaleNLMS] = {}
            run: Run = []
            for r in row.get("per_request") or []:
                w = r["worker"]
                p = preds.setdefault(w, DualTimescaleNLMS())
                tok = int(r["tokens_feature"])
                yhat, _ = p.estimate(tok)
                y = float(r["e2e_ms"])
                p.update(y, tok, 1)
                run.append((w, float(yhat), y))
            if run:
                runs.append(run)
    return {"T4+A30 mixed length": runs}


def pctl(xs: Sequence[float], p: float) -> float:
    ys = sorted(xs)
    if not ys:
        return float("nan")
    k = (p / 100.0) * (len(ys) - 1)
    lo, hi = math.floor(k), math.ceil(k)
    return ys[lo] if lo == hi else ys[lo] * (hi - k) + ys[hi] * (k - lo)


class Gate:
    name = "gate"

    def admit(self, worker: str, yhat: float) -> Tuple[bool, bool]:
        """Return (admit, is_probe)."""
        raise NotImplementedError

    def observe(self, worker: str, yhat: float, y: float) -> None:
        pass


class AdmitAll(Gate):
    name = "admit-all"

    def admit(self, worker, yhat):
        return True, False


class Absolute(Gate):
    name = "absolute"

    def __init__(self, slo: float) -> None:
        self.slo = slo

    def admit(self, worker, yhat):
        return yhat <= self.slo, False


class StrictPercentile(Gate):
    """Rolling observed p95 > SLO -> reject (the shipped 'strict' rule)."""

    name = "observed-p95"

    def __init__(self, slo: float, window: int = 64, warm: int = 8, p: float = 95.0) -> None:
        self.slo, self.warm, self.p = slo, warm, p
        self.recent: deque = deque(maxlen=window)

    def admit(self, worker, yhat):
        if len(self.recent) < self.warm:
            return True, False
        return pctl(list(self.recent), self.p) <= self.slo, False

    def observe(self, worker, yhat, y):
        self.recent.append(y)


class Conformal(Gate):
    def __init__(
        self, slo: float, alpha: float, gamma: float = 0.2, probe_every: int = 10, target: str = "slo"
    ) -> None:
        self.slo, self.alpha, self.gamma, self.probe_every = slo, alpha, gamma, probe_every
        self.target = target
        self.cal: Dict[str, ConformalCalibrator] = {}
        self.streak = 0
        self._last: Dict[str, Tuple[float, bool]] = {}

    def _c(self, w: str) -> ConformalCalibrator:
        if w not in self.cal:
            self.cal[w] = ConformalCalibrator(self.alpha, self.gamma, 1.0, self.target)
        return self.cal[w]

    def admit(self, worker, yhat):
        self._c(worker).note_score(yhat)
        b = self._c(worker).bound(yhat)
        if b <= self.slo:
            self.streak = 0
            self._last[worker] = (b, False)
            return True, False
        self.streak += 1
        if self.probe_every and self.streak >= self.probe_every:
            self.streak = 0
            self._last[worker] = (b, True)
            return True, True
        return False, False

    def observe(self, worker, yhat, y):
        b, probe = self._last[worker]
        self._c(worker).update(y, b, slo_ms=self.slo, score_ms=yhat, probe=probe)


def replay(runs: List[Run], make_gate, chain: bool) -> Dict[str, float]:
    n = adm = adm_np = viol_np = viol_all = good = feasible = wrong_rej = probes = 0
    gate = make_gate() if chain else None
    for run in runs:
        g = gate if chain else make_gate()
        for worker, yhat, y in run:
            n += 1
            ok = y <= g.slo if hasattr(g, "slo") else True
            feasible += ok
            admit, probe = g.admit(worker, yhat)
            if admit:
                adm += 1
                g.observe(worker, yhat, y)
                viol_all += not ok
                good += ok
                if probe:
                    probes += 1
                else:
                    adm_np += 1
                    viol_np += not ok
            else:
                wrong_rej += ok
    return {
        "n": n,
        "admit_frac": adm / n,
        "slo_miss_among_admitted": (viol_np / adm_np) if adm_np else 0.0,
        "slo_miss_among_admitted_incl_probes": (viol_all / adm) if adm else 0.0,
        "goodput": good / n,
        "oracle_goodput": feasible / n,
        "wrong_reject_frac": wrong_rej / n,
        "probe_frac": probes / n,
    }


def run_replay(datasets: Dict[str, List[Run]], alphas: Sequence[float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for label, runs in datasets.items():
        ys = [y for run in runs for _, _, y in run]
        yh = [p for run in runs for _, p, _ in run]
        mape = statistics.mean(abs(y - p) / max(y, 1.0) for y, p in zip(ys, yh)) * 100.0
        block: Dict[str, Any] = {
            "runs": len(runs),
            "requests": len(ys),
            "mape_pct": mape,
            "slo_levels": {},
        }
        for q in (50, 75, 90):
            slo = pctl(ys, q)
            gates = {
                "admit-all": lambda slo=slo: _with_slo(AdmitAll(), slo),
                "absolute": lambda slo=slo: Absolute(slo),
                "observed-p95": lambda slo=slo: StrictPercentile(slo),
            }
            for a in alphas:
                gates[f"conformal a={a:g}"] = lambda slo=slo, a=a: Conformal(slo, a)
            gates["conformal-bound a=0.1"] = lambda slo=slo: Conformal(slo, 0.1, target="bound")
            cell: Dict[str, Any] = {"slo_ms": slo}
            for mode in ("per_run", "chained"):
                cell[mode] = {
                    name: replay(runs, mk, chain=(mode == "chained")) for name, mk in gates.items()
                }
            block["slo_levels"][f"p{q}"] = cell
        out[label] = block
    return out


def _with_slo(g: Gate, slo: float) -> Gate:
    g.slo = slo  # type: ignore[attr-defined]
    return g


# --------------------------------------------------------------------------- #
# Part 2: discrete-event simulation with the real Scheduler
# --------------------------------------------------------------------------- #
WORKERS = {
    # per-output-token slope and intercept in ms: OLS fits from the T4+A30 run
    "fast": {"s": 10.6, "b": 120.0},
    "slow": {"s": 29.8, "b": 200.0},
}
PROMPT_MS_PER_TOKEN = 0.6
KAPPA = 0.18  # slowdown per concurrent request already running on the replica
SIGMA = 0.15  # lognormal service noise


def simulate(
    *,
    mode: str,
    rate: float,
    n: int,
    seed: int,
    slo_ms: float,
    throttle: bool,
    alpha: float = 0.1,
    gamma: float = 0.2,
    probe_every: int = 10,
    target: str = "slo",
) -> Dict[str, float]:
    rng = random.Random(seed)
    s = Scheduler(
        strategy="nlms",
        admission_off=(mode == "rank_only"),
        admission_mode=mode,
        slo_ms=slo_ms,
        use_engine_metrics=False,
        cache_bonus_ms=0.0,
        conformal_alpha=alpha,
        conformal_gamma=gamma,
        conformal_probe_every=probe_every,
        conformal_target=target,
    )
    for w in WORKERS:
        s.register(w)
    running = {w: 0 for w in WORKERS}
    events: List[Tuple[float, int, str, Any]] = []
    t = 0.0
    seq = 0
    arrivals = []
    for _ in range(n):
        t += rng.expovariate(rate)
        arrivals.append(t)
    horizon = arrivals[-1]
    for i, at in enumerate(arrivals):
        heapq.heappush(events, (at, seq, "arr", i))
        seq += 1

    good = admitted = admitted_np = miss_np = rejected = probes = 0
    lat: List[float] = []
    while events:
        now, _, kind, payload = heapq.heappop(events)
        if kind == "arr":
            prompt_tok = rng.choice([20, 60, 150, 400])
            max_tok = rng.choice([32, 64, 128, 256])
            out_tok = max_tok if rng.random() < 0.6 else max(1, int(max_tok * rng.random()))
            feat = prompt_tok + max_tok
            try:
                wid, dec = s.pick(f"r{payload}", tokens=feat)
            except AdmissionError:
                rejected += 1
                continue
            w = WORKERS[wid]
            mult = 1.0
            if throttle and wid == "fast" and horizon / 3.0 <= now <= 2.0 * horizon / 3.0:
                mult = 3.0
            svc = (w["b"] + w["s"] * out_tok + PROMPT_MS_PER_TOKEN * prompt_tok) * mult
            svc *= 1.0 + KAPPA * running[wid]
            svc *= math.exp(rng.gauss(0.0, SIGMA))
            running[wid] += 1
            heapq.heappush(events, (now + svc / 1000.0, seq, "done", (wid, svc, feat, dec)))
            seq += 1
        else:
            wid, svc, feat, dec = payload
            running[wid] -= 1
            s.feedback(wid, svc, feat, decision=dec)
            admitted += 1
            lat.append(svc)
            ok = svc <= slo_ms
            good += ok
            if dec.probe:
                probes += 1
            else:
                admitted_np += 1
                miss_np += not ok
    return {
        "goodput": good / n,
        "reject_frac": rejected / n,
        "slo_miss_among_admitted": (miss_np / admitted_np) if admitted_np else 0.0,
        "slo_miss_all_admitted": ((admitted - good) / admitted) if admitted else 0.0,
        "probe_frac": probes / n,
        "p95_ms": pctl(lat, 95) if lat else float("nan"),
    }


def mean_ci(xs: Sequence[float]) -> Dict[str, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {"mean": m, "sd": sd, "ci95": 1.96 * sd / math.sqrt(len(xs)) if len(xs) > 1 else 0.0}


def run_sim(seeds: int, n: int, slo_ms: float, rates: Sequence[float]) -> Dict[str, Any]:
    modes = [
        ("rank_only", {}),
        ("absolute", {}),
        ("empirical", {}),
        ("strict", {}),
        ("conformal", {"alpha": 0.2}),
        ("conformal", {"alpha": 0.1}),
        ("conformal", {"alpha": 0.05}),
        ("conformal", {"alpha": 0.1, "target": "bound"}),
    ]
    out: Dict[str, Any] = {"slo_ms": slo_ms, "n_per_seed": n, "seeds": seeds, "scenarios": {}}
    for scen, throttle in (("steady", False), ("throttle", True)):
        sc: Dict[str, Any] = {}
        for rate in rates:
            cell: Dict[str, Any] = {}
            for mode, kw in modes:
                name = mode
                if mode == "conformal":
                    name = ("conformal-bound" if kw.get("target") == "bound" else "conformal") + f" a={kw['alpha']:g}"
                rows = [
                    simulate(mode=mode, rate=rate, n=n, seed=1000 + sd, slo_ms=slo_ms, throttle=throttle, **kw)
                    for sd in range(seeds)
                ]
                cell[name] = {k: mean_ci([r[k] for r in rows]) for k in rows[0]}
            sc[f"{rate:g}"] = cell
        out["scenarios"][scen] = sc
    # Sensitivity: step size and probe interval at the middle rate, throttle on.
    mid = rates[len(rates) // 2]
    sens: Dict[str, Any] = {}
    for g in (0.05, 0.1, 0.2, 0.4):
        rows = [simulate(mode="conformal", rate=mid, n=n, seed=1000 + sd, slo_ms=slo_ms, throttle=True, gamma=g) for sd in range(seeds)]
        sens[f"gamma={g:g}"] = {k: mean_ci([r[k] for r in rows]) for k in rows[0]}
    for pe in (0, 5, 10, 20, 50):
        rows = [simulate(mode="conformal", rate=mid, n=n, seed=1000 + sd, slo_ms=slo_ms, throttle=True, probe_every=pe) for sd in range(seeds)]
        sens[f"probe_every={pe}"] = {k: mean_ci([r[k] for r in rows]) for k in rows[0]}
    out["sensitivity"] = {"rate": mid, "cells": sens}
    return out


# --------------------------------------------------------------------------- #
# Report + figures
# --------------------------------------------------------------------------- #
def write_report(summary: Dict[str, Any], out: Path) -> None:
    L: List[str] = ["# Conformal admission: replay + simulation", ""]
    L.append("## Replay over committed runs (routed worker fixed by the log)")
    for label, block in summary["replay"].items():
        L.append(f"\n### {label} -- {block['runs']} runs, {block['requests']} requests, ranker MAPE {block['mape_pct']:.0f}%")
        for lvl, cell in block["slo_levels"].items():
            for mode in ("per_run", "chained"):
                L.append(f"\nSLO = {lvl} of observed latency ({cell['slo_ms']:.0f} ms), {mode}; oracle goodput {next(iter(cell[mode].values()))['oracle_goodput']:.3f}")
                L.append("\n| gate | admitted | SLO miss among admitted | goodput | wrongly rejected |")
                L.append("|---|---:|---:|---:|---:|")
                for name, r in cell[mode].items():
                    L.append(
                        f"| {name} | {r['admit_frac']:.3f} | {r['slo_miss_among_admitted']:.3f} | {r['goodput']:.3f} | {r['wrong_reject_frac']:.3f} |"
                    )
    sim = summary["simulation"]
    L.append(f"\n## Simulation (real Scheduler, virtual time; SLO {sim['slo_ms']:.0f} ms, {sim['seeds']} seeds x {sim['n_per_seed']} arrivals)")
    for scen, sc in sim["scenarios"].items():
        for rate, cell in sc.items():
            L.append(f"\n### {scen}, {rate} req/s")
            L.append("\n| gate | goodput | rejected | SLO miss among admitted | p95 ms |")
            L.append("|---|---:|---:|---:|---:|")
            for name, r in cell.items():
                L.append(
                    f"| {name} | {r['goodput']['mean']:.3f} +/- {r['goodput']['ci95']:.3f} | {r['reject_frac']['mean']:.3f} | "
                    f"{r['slo_miss_among_admitted']['mean']:.3f} +/- {r['slo_miss_among_admitted']['ci95']:.3f} | {r['p95_ms']['mean']:.0f} |"
                )
    L.append(f"\n### Sensitivity (throttle, {sim['sensitivity']['rate']} req/s, alpha=0.1)")
    L.append("\n| setting | goodput | rejected | SLO miss among admitted | probes |")
    L.append("|---|---:|---:|---:|---:|")
    for name, r in sim["sensitivity"]["cells"].items():
        L.append(
            f"| {name} | {r['goodput']['mean']:.3f} | {r['reject_frac']['mean']:.3f} | {r['slo_miss_among_admitted']['mean']:.3f} | {r['probe_frac']['mean']:.3f} |"
        )
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def make_figures(summary: Dict[str, Any], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f"matplotlib unavailable, skipping figures: {e}")
        return
    sim = summary["simulation"]
    style = {
        "rank_only": ("#8a8a8a", "o", "--", "admit all (rank only)"),
        "absolute": ("#c0504d", "s", "-", "absolute"),
        "strict": ("#d98e2b", "^", "-", "observed p95"),
        "conformal a=0.2": ("#9dc3e6", "P", "-", r"conformal, $\alpha$=0.2"),
        "conformal a=0.1": ("#1f5fa8", "D", "-", r"conformal, $\alpha$=0.1"),
        "conformal a=0.05": ("#5b9bd5", "v", "-", r"conformal, $\alpha$=0.05"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
    for col, scen in enumerate(("steady", "throttle")):
        sc = sim["scenarios"][scen]
        rates = [float(r) for r in sc]
        for name, (c, m, ls, lab) in style.items():
            g = [sc[f"{r:g}"][name]["goodput"]["mean"] for r in rates]
            v = [sc[f"{r:g}"][name]["slo_miss_among_admitted"]["mean"] for r in rates]
            axes[0][col].plot(rates, g, color=c, marker=m, ls=ls, lw=1.4, ms=4.5, label=lab)
            axes[1][col].plot(rates, v, color=c, marker=m, ls=ls, lw=1.4, ms=4.5)
        axes[1][col].axhline(0.2, color="#9dc3e6", lw=0.7, ls=":")
        axes[1][col].axhline(0.1, color="#1f5fa8", lw=0.7, ls=":")
        axes[1][col].axhline(0.05, color="#5b9bd5", lw=0.7, ls=":")
        axes[0][col].set_title("steady" if scen == "steady" else "fast replica throttled x3 mid-run", fontsize=9)
        axes[1][col].set_xlabel("arrival rate (req/s)", fontsize=9)
    axes[0][0].set_ylabel("goodput (within SLO / arrivals)", fontsize=8.5)
    axes[1][0].set_ylabel("SLO miss among admitted", fontsize=8.5)
    for ax in axes.flat:
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "fig_conformal_sim.png", dpi=220)
    plt.close(fig)

    # Replay: SLO miss among admitted vs goodput, chained, SLO = p75
    rep = summary["replay"]
    fig, axes = plt.subplots(1, len(rep), figsize=(7.2, 2.6), sharey=True)
    if len(rep) == 1:
        axes = [axes]
    rs = {
        "admit-all": style["rank_only"],
        "absolute": style["absolute"],
        "observed-p95": style["strict"],
        "conformal a=0.2": style["conformal a=0.2"],
        "conformal a=0.1": style["conformal a=0.1"],
        "conformal a=0.05": style["conformal a=0.05"],
    }
    for ax, (label, block) in zip(axes, rep.items()):
        cell = block["slo_levels"]["p75"]["chained"]
        for name, (c, m, _ls, lab) in rs.items():
            r = cell[name]
            ax.scatter(r["goodput"], r["slo_miss_among_admitted"], color=c, marker=m, s=34, label=lab, zorder=3)
        ax.axvline(next(iter(cell.values()))["oracle_goodput"], color="#444", lw=0.7, ls=":")
        ax.set_title(label, fontsize=8.5)
        ax.set_xlabel("goodput", fontsize=8.5)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("SLO miss among admitted", fontsize=8.5)
    axes[-1].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_conformal_replay.png", dpi=220)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results_conformal"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--slo-ms", type=float, default=5000.0)
    ap.add_argument("--rates", default="0.6,1.0,1.4,1.8,2.4")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    datasets: Dict[str, List[Run]] = {}
    datasets.update(load_workshop_runs(ROOT / "results_workshop_final" / "summary.json"))
    datasets.update(load_regime_d_runs(ROOT / "results_regime_d_cloud" / "summary.json"))
    summary: Dict[str, Any] = {
        "script": "eval_conformal_admission.py",
        "replay": run_replay(datasets, alphas=(0.2, 0.1, 0.05)),
        "simulation": run_sim(args.seeds, args.n, args.slo_ms, [float(x) for x in args.rates.split(",")]),
        "sim_model": {
            "workers": WORKERS,
            "kappa": KAPPA,
            "sigma": SIGMA,
            "prompt_ms_per_token": PROMPT_MS_PER_TOKEN,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, out)
    make_figures(summary, out)
    print((out / "REPORT.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
