#!/usr/bin/env python3
"""Draw the gateway architecture figure used in the conformal-admission paper.

Usage: python scripts/make_architecture_figure.py [out_dir]
Writes fig_architecture.png (and .pdf). Only what the paper evaluates is drawn.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results_conformal"
out.mkdir(parents=True, exist_ok=True)

INK = "#1b2733"
BLUE = "#1f5fa8"
BLUE_BG = "#eaf1fa"
GREEN = "#2e7d5b"
GREEN_BG = "#eaf6ef"
GREY = "#6b7785"
ORANGE = "#c0701b"
PURPLE = "#7b3fb5"

fig, ax = plt.subplots(figsize=(7.4, 3.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 48)
ax.axis("off")


def box(x, y, w, h, text, fc="white", ec=INK, fs=7.4, lw=1.1):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec, lw=lw)
    )
    lines = text.split("\n")
    n = len(lines)
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            y + h / 2 + (n / 2 - 0.5 - i) * 3.1,
            line,
            ha="center",
            va="center",
            fontsize=fs,
            color=INK,
            fontweight="bold" if i == 0 else "normal",
        )


def arrow(p, q, color=INK, ls="-", lw=1.2):
    ax.add_patch(
        FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                        linestyle=ls, shrinkA=0, shrinkB=0)
    )


def line(p, q, color, ls="--", lw=1.1):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, ls=ls, solid_capstyle="butt")


# gateway container
ax.add_patch(FancyBboxPatch((17.0, 6.5), 55.5, 36.5, boxstyle="round,pad=0.3,rounding_size=1.5",
                            fc=BLUE_BG, ec=BLUE, lw=1.4))
ax.text(19.0, 40.2, "DIO gateway (one process)", fontsize=8.4, color=BLUE,
        fontweight="bold", va="center")

box(1.0, 19.0, 13.0, 11.0, "Clients\nOpenAI SDK,\ncurl, agents", fc="#fdf3e3", ec=ORANGE)
box(19.0, 15.0, 16.5, 20.0, "1. Rank\n$\\hat y_w=s_wN+b_w$\n$S_w=\\mathrm{wait}_w+\\hat y_w$\nsmallest $S_w$ first")
box(37.5, 15.0, 17.5, 20.0, "2. Admit\nfirst replica with\n$q_wS_w\\leq L$\nelse HTTP 503\n(each $k$-th: probe)")
box(57.0, 15.0, 14.0, 20.0, "3. Proxy\nforward, then\nrecord latency\nand token count")

for k, y in enumerate((31.5, 19.0, 6.5)):
    label = "vLLM replica %d" % k if k < 2 else "more replicas"
    sub = "stock engine,\nno patches" if k < 2 else "SGLang, TGI, ..."
    box(78.0, y, 20.0, 10.5, f"{label}\n{sub}", fc=GREEN_BG, ec=GREEN)

arrow((14.4, 24.5), (18.7, 24.5), color=ORANGE)
arrow((35.8, 25.0), (37.2, 25.0), color=BLUE)
arrow((55.3, 25.0), (56.7, 25.0), color=BLUE)
for y in (36.7, 24.2, 11.7):
    arrow((71.4, 25.0), (77.6, y), color=GREEN)

# feedback: completion latency updates the model (1) and the multiplier (2)
line((77.6, 20.5), (73.5, 20.5), PURPLE)
line((73.5, 20.5), (73.5, 11.0), PURPLE)
line((73.5, 11.0), (28.0, 11.0), PURPLE)
arrow((28.0, 11.0), (28.0, 14.6), color=PURPLE, ls="--")
arrow((46.0, 11.0), (46.0, 14.6), color=PURPLE, ls="--")
ax.text(50.5, 8.6, "on completion: update $s_w,b_w$ and $\\log q_w$", fontsize=7.2,
        color=PURPLE, ha="center", va="center")

ax.plot([1.5, 5.0], [2.0, 2.0], color=BLUE, lw=1.4)
ax.text(5.8, 2.0, "request path", fontsize=7.0, va="center", color=INK)
ax.plot([22.0, 25.5], [2.0, 2.0], color=PURPLE, lw=1.4, ls="--")
ax.text(26.3, 2.0, "feedback from completions", fontsize=7.0, va="center", color=INK)
ax.text(98.5, 2.0, "$L$: SLO;  $q_w$: per-replica multiplier;  $k$: probe period",
        fontsize=7.0, va="center", ha="right", color=GREY)

fig.savefig(out / "fig_architecture.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
fig.savefig(out / "fig_architecture.pdf", bbox_inches="tight", pad_inches=0.05)
print("wrote", out / "fig_architecture.png")
