"""Figures for the write-up (static PNGs, light mode).

Usage: python src/figures.py [--out figures/]
Reads results/*.jsonl (main grid) and results/reference.jsonl (solver-only scaling).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Reference categorical palette, fixed order (validated adjacent pairs); colour follows the method.
# Slots 1-5 in order: blue, orange, aqua, yellow, magenta.
COLORS = {"pluck": "#257de0", "problog": "#f47230", "direct": "#00b894", "pluck_noskill": "#f2a600",
          "problog_v2": "#ee7fac"}
LABELS = {"pluck": "Pluck skill", "problog": "ProbLog skill", "direct": "Direct (no tool; subset)",
          "pluck_noskill": "Pluck, no skill (subset)", "problog_v2": "ProbLog skill v2 (post hoc)"}
ORDER = ["pluck", "problog", "direct", "pluck_noskill", "problog_v2"]
LINE_METHODS = ["pluck", "problog", "problog_v2", "direct"]   # noskill subset too small per point
FULL_METHODS = ["pluck", "problog", "problog_v2"]             # run on the full test selection
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"qwen3.5:35b-a3b": "Qwen3.5-35B-A3B", "qwen3.5:9b": "Qwen3.5-9B"}
FAMILY_ORDER = ["dice_sum", "exam", "coin_sessions", "machine", "weather_hmm", "until_six", "word", "ruin"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_results():
    recs = []
    for path in glob.glob(os.path.join(ROOT, "results", "*__*.jsonl")):
        last = {}
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                last[r["id"]] = r
        recs += list(last.values())
    return recs


def acc_by(recs, keyfn):
    d = defaultdict(list)
    for r in recs:
        d[keyfn(r)].append(r["correct"])
    return {k: (mean(v), len(v)) for k, v in d.items()}


def bottom_legend(fig, axes):
    """One legend for the figure, below the panels, so it never covers data."""
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=len(seen),
               bbox_to_anchor=(0.5, 0.0))


def lines_panel(ax, recs, keyfn, xs, title, xlabel):
    for m in [k for k in ORDER if k in LINE_METHODS]:
        rs = [r for r in recs if r["method"] == m]
        if not rs:
            continue
        a = acc_by(rs, keyfn)
        pts = [(x, a[x][0]) for x in xs if x in a]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[m], lw=2, marker="o", ms=5,
                label=LABELS[m])
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel(xlabel)


def fig_blind_by_depth(recs, out):
    blind = [r for r in recs if r["dataset"] == "blind"]
    models = [m for m in MODELS if any(r["model"] == m for r in blind)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        lines_panel(ax, [r for r in blind if r["model"] == m], lambda r: int(r["group"]), list(range(2, 11)),
                    MODELS[m], "Bayesian network size (variables)")
    axes[0][0].set_ylabel("Accuracy (|err| ≤ 0.01)")
    bottom_legend(fig, axes[0])
    fig.suptitle("BLInD: accuracy by network size", x=0.01, y=1.04, ha="left", color=TEXT)
    fig.savefig(os.path.join(out, "blind_by_depth.png"))
    plt.close(fig)


def fig_ext_by_level(recs, out):
    ext = [r for r in recs if r["dataset"] == "ext"]
    models = [m for m in MODELS if any(r["model"] == m for r in ext)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        lines_panel(ax, [r for r in ext if r["model"] == m], lambda r: int(r["group"].split("-L")[1]),
                    [0, 1, 2, 3], MODELS[m], "Problem size level (0 = smallest, 3 = largest)")
        ax.set_xticks([0, 1, 2, 3])
    axes[0][0].set_ylabel("Accuracy (|err| ≤ 0.01)")
    bottom_legend(fig, axes[0])
    fig.suptitle("Extension set: accuracy by problem size", x=0.01, y=1.04, ha="left", color=TEXT)
    fig.savefig(os.path.join(out, "ext_by_level.png"))
    plt.close(fig)


def fig_ext_by_family(recs, out):
    ext = [r for r in recs if r["dataset"] == "ext"]
    models = [m for m in MODELS if any(r["model"] == m for r in ext)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.2), sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        rs = [r for r in ext if r["model"] == m]
        methods = [k for k in ORDER if k in FULL_METHODS and any(r["method"] == k for r in rs)]
        h = 0.8 / max(1, len(methods))
        for j, k in enumerate(methods):
            a = acc_by([r for r in rs if r["method"] == k], lambda r: r["group"].split("-L")[0])
            ys = [i + (j - (len(methods) - 1) / 2) * h for i in range(len(FAMILY_ORDER))]
            ax.barh(ys, [a.get(f, (0, 0))[0] for f in FAMILY_ORDER], height=h * 0.85, color=COLORS[k],
                    label=LABELS[k])
        ax.set_yticks(range(len(FAMILY_ORDER)))
        ax.set_yticklabels(FAMILY_ORDER)
        if ax is axes[0][0]:
            ax.invert_yaxis()   # y is shared: invert once
        ax.set_xlim(0, 1.0)
        ax.grid(axis="y", visible=False)
        ax.set_title(MODELS[m], color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("Accuracy (|err| ≤ 0.01)")
    bottom_legend(fig, axes[0])
    fig.suptitle("Extension set: accuracy by problem family", x=0.01, ha="left", color=TEXT)
    fig.savefig(os.path.join(out, "ext_by_family.png"))
    plt.close(fig)


def fig_solver_scaling(out):
    path = os.path.join(ROOT, "results", "reference.jsonl")
    if not os.path.exists(path):
        return
    R = [json.loads(l) for l in open(path)]
    fams = [f for f in FAMILY_ORDER if any(r["family"] == f for r in R)]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
    for ax, fam in zip(axes.flat, fams):
        for lang in ["pluck", "problog"]:
            rs = [r for r in R if r["family"] == fam and r["lang"] == lang]
            sizes = sorted({r["size"] for r in rs})
            med = [median(r["secs"] for r in rs if r["size"] == s) for s in sizes]
            ax.plot(sizes, med, color=COLORS[lang], lw=2, marker="o", ms=5, label=LABELS[lang].split()[0])
            for s, y in zip(sizes, med):
                n_to = sum(r["timeout"] for r in rs if r["size"] == s)
                if n_to:
                    ax.annotate(f"{n_to}/6 timed out", (s, y), textcoords="offset points",
                                xytext=(0, -16), ha="center", fontsize=8, color=TEXT2,
                                bbox=dict(fc="white", ec="none", pad=1.0))
        ax.set_yscale("log")
        ax.set_title(fam, color=TEXT, fontsize=10, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("median solver time (s)")
    for ax in axes[1, :]:
        ax.set_xlabel("size parameter")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Solver-only scaling with hand-written reference programs (60 s limit)",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.savefig(os.path.join(out, "solver_scaling.png"))
    plt.close(fig)


def fig_cost(recs, out):
    """Mean wall-clock seconds per question, by model x dataset x method."""
    keys = [(m, d) for m in MODELS for d in ["blind", "ext"] if any(r["model"] == m and r["dataset"] == d for r in recs)]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7, 3.4))
    methods = [k for k in ORDER if any(r["method"] == k for r in recs)]
    w = 0.8 / max(1, len(methods))
    for j, k in enumerate(methods):
        vals = []
        for (m, d) in keys:
            rs = [r["wall_secs"] for r in recs if r["model"] == m and r["dataset"] == d and r["method"] == k]
            vals.append(mean(rs) if rs else 0)
        xs = [i + (j - (len(methods) - 1) / 2) * w for i in range(len(keys))]
        ax.bar(xs, vals, width=w * 0.9, color=COLORS[k], label=LABELS[k])
    ax.set_xticks(range(len(keys)))
    short = {"qwen3.5:35b-a3b": "35B", "qwen3.5:9b": "9B"}
    ax.set_xticklabels([f"{short[m]}\n{'BLInD' if d == 'blind' else 'Extension'}" for m, d in keys])
    ax.set_ylabel("mean seconds per question")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("End-to-end latency per question", color=TEXT, fontsize=10, loc="left")
    fig.savefig(os.path.join(out, "latency.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = load_results()
    fig_blind_by_depth(recs, a.out)
    fig_ext_by_level(recs, a.out)
    fig_ext_by_family(recs, a.out)
    fig_solver_scaling(a.out)
    fig_cost(recs, a.out)
    print("figures written to", a.out, sorted(os.listdir(a.out)))
