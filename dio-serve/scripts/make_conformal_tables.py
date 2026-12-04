#!/usr/bin/env python3
"""Emit the LaTeX tables of the conformal-admission evaluation from summary.json.

Usage: python scripts/make_conformal_tables.py [results_conformal] [out_dir]
Every number in the paper's admission tables comes from this file, so the
manuscript cannot drift from the committed results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_conformal"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else src
d = json.loads((src / "summary.json").read_text(encoding="utf-8"))

REPLAY_GATES = [
    ("admit-all", "Admit all"),
    ("absolute", "Absolute $\\hat{y}$"),
    ("observed-p95", "Observed p95"),
    ("conformal a=0.2", "Conformal, $\\alpha{=}0.2$"),
    ("conformal a=0.1", "Conformal, $\\alpha{=}0.1$"),
    ("conformal a=0.05", "Conformal, $\\alpha{=}0.05$"),
]
SIM_GATES = [
    ("rank_only", "Admit all"),
    ("absolute", "Absolute $\\hat{y}$"),
    ("strict", "Observed p95"),
    ("conformal a=0.2", "Conformal, $\\alpha{=}0.2$"),
    ("conformal a=0.1", "Conformal, $\\alpha{=}0.1$"),
    ("conformal a=0.05", "Conformal, $\\alpha{=}0.05$"),
    ("conformal-bound a=0.1", "Conformal bound, $\\alpha{=}0.1$"),
]


def f(x: float) -> str:
    return f"{x:.3f}"


# ---- replay ----------------------------------------------------------------
rep = d["replay"]
labels = list(rep)
for lvl in ("p50", "p75", "p90"):
    L = ["\\begin{tabular}{@{}l" + "ccc" * len(labels) + "@{}}", "\\toprule"]
    L.append(
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for lab in labels) + " \\\\"
    )
    L.append(
        "".join(
            f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(labels))
        )
    )
    L.append("Gate" + " & adm. & miss & good." * len(labels) + " \\\\")
    L.append("\\midrule")
    for key, name in REPLAY_GATES:
        row = [name]
        for lab in labels:
            r = rep[lab]["slo_levels"][lvl]["chained"][key]
            row += [f(r["admit_frac"]), f(r["slo_miss_among_admitted"]), f(r["goodput"])]
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / f"tab_replay_{lvl}.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

meta = ["% dataset: runs, requests, MAPE, SLO(p50/p75/p90) ms"]
for lab in labels:
    b = rep[lab]
    meta.append(
        f"% {lab}: {b['runs']} runs, {b['requests']} requests, MAPE {b['mape_pct']:.0f}%, "
        + "/".join(f"{b['slo_levels'][q]['slo_ms']:.0f}" for q in ("p50", "p75", "p90"))
    )
(out / "replay_meta.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")

# ---- simulation ------------------------------------------------------------
sim = d["simulation"]
for scen, sc in sim["scenarios"].items():
    rates = list(sc)
    L = ["\\begin{tabular}{@{}l" + "cc" * len(rates) + "@{}}", "\\toprule"]
    L.append(
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{r} req/s}}" for r in rates) + " \\\\"
    )
    L.append(
        "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(rates)))
    )
    L.append("Gate" + " & good. & miss" * len(rates) + " \\\\")
    L.append("\\midrule")
    for key, name in SIM_GATES:
        row = [name]
        for r in rates:
            c = sc[r][key]
            row += [f(c["goodput"]["mean"]), f(c["slo_miss_among_admitted"]["mean"])]
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / f"tab_sim_{scen}.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

sens = sim["sensitivity"]["cells"]
L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Setting & goodput & rejected & miss & probes \\\\", "\\midrule"]
for k, c in sens.items():
    name = k.replace("gamma=", "$\\gamma{=}$").replace("probe_every=", "probe every ")
    L.append(
        f"{name} & {f(c['goodput']['mean'])} & {f(c['reject_frac']['mean'])} & "
        f"{f(c['slo_miss_among_admitted']['mean'])} & {f(c['probe_frac']['mean'])} \\\\"
    )
L += ["\\bottomrule", "\\end{tabular}"]
(out / "tab_sim_sens.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# ---- a compact digest for writing prose -------------------------------------
dig = []
for scen, sc in sim["scenarios"].items():
    for r, cell in sc.items():
        for key, _ in SIM_GATES:
            c = cell[key]
            dig.append(
                f"{scen} {r} {key}: goodput {c['goodput']['mean']:.3f}+-{c['goodput']['ci95']:.3f} "
                f"miss {c['slo_miss_among_admitted']['mean']:.3f}+-{c['slo_miss_among_admitted']['ci95']:.3f} "
                f"rej {c['reject_frac']['mean']:.3f} p95 {c['p95_ms']['mean']:.0f}"
            )
(out / "digest.txt").write_text("\n".join(meta + dig) + "\n", encoding="utf-8")
print("\n".join(meta))
print(f"wrote tables to {out}")
