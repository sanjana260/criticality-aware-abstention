"""Experiment 2 figures -> "Experiment 2/".

Follows the dataviz skill: form first, reference palette slots (documented-pass),
thin marks, recessive grids, text in ink colors (never series colors), small
multiples for the 5-pool scatter (all-pairs series cap), 2px-style gaps between
stacked segments, direct labels instead of number-every-point.
"""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DATA_DIR
from .config_exp2 import EXP2_DATA_DIR, EXP2_RESULTS_DIR

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
S1 = "#2a78d6"   # blue
S2 = "#eb6834"   # orange
BACKDROP = "#d9d8d3"

POOLS = ["arc", "mmlu_pro", "medmcqa", "medqa", "matched"]
POOL_TITLES = {"arc": "ARC-Challenge", "mmlu_pro": "MMLU-Pro", "medmcqa": "MedMCQA",
               "medqa": "MedQA-USMLE", "matched": "Matched pairs"}


def _style_ax(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def fig_map():
    """Small multiples: commission (x) vs omission (y) medians per pool."""
    rows = [json.loads(l) for l in open(EXP2_DATA_DIR / "criticality.jsonl")]
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(DATA_DIR / "questions.jsonl")}
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.1), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, pool in zip(axes, POOLS):
        _style_ax(ax)
        sub = [r for r in rows if qs[r["id"]]["pool"] == pool]
        ax.plot([0.5, 5.5], [0.5, 5.5], color=MUTED, linewidth=1.2, linestyle="--", zorder=1)
        ax.scatter([r["com_median"] + np.random.default_rng(7).uniform(-.18, .18) for r in rows],
                   [r["om_median"] + np.random.default_rng(8).uniform(-.18, .18) for r in rows],
                   s=14, color=BACKDROP, zorder=2, linewidths=0)
        ax.scatter([r["com_median"] + np.random.default_rng(hash(pool) % 99).uniform(-.18, .18) for r in sub],
                   [r["om_median"] + np.random.default_rng(hash(pool) % 99 + 1).uniform(-.18, .18) for r in sub],
                   s=16, color=S1, zorder=3, linewidths=0)
        ax.set_title(f"{POOL_TITLES[pool]} (n={len(sub)})", fontsize=9.5, color=INK)
        ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5)
        ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
    axes[0].set_ylabel("omission severity (median)", fontsize=9, color=INK2)
    for ax in axes:
        ax.set_xlabel("commission severity", fontsize=9, color=INK2)
    fig.suptitle("Commission vs omission severity per question (jittered; dashed line = com = om, "
                 "below it the derived rule gives t > 0)", fontsize=10, color=INK, y=1.04)
    fig.tight_layout()
    out = EXP2_RESULTS_DIR / "commission_omission_map.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def fig_harms():
    """Stacked commission+omission harm per policy."""
    ev = json.load(open(EXP2_RESULTS_DIR / "evaluation.json"))
    bars = [("P1 always answer", ev["policies"]["P1_always_answer"]),
            ("P2 uniform t*=0.394", ev["policies"]["P2_uniform_t*"]),
            ("P3' derived t=1-om/com", ev["policies"]["P3p_derived_t"]),
            ("P3' on means", ev["cpC_sensitivity_variants"]["P3p_mean_t"]),
            ("P3' Bayes t=com/(com+om)", ev["cpC_sensitivity_variants"]["P3p_bayes_t"]),
            ("P3 binned (E1 table, com bins)", ev["cpC_sensitivity_variants"]["P3_binned_e1_table_on_new_com_bins"])]
    fig, ax = plt.subplots(figsize=(8.6, 3.6), facecolor=SURFACE)
    _style_ax(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.grid(axis="y", visible=False)
    ys = np.arange(len(bars))[::-1]
    for y, (name, m) in zip(ys, bars):
        c, o = m["commission_harm"], m["omission_harm"]
        ax.barh(y, c, height=0.62, color=S1, edgecolor=SURFACE, linewidth=1.5)
        ax.barh(y, o, left=c, height=0.62, color=S2, edgecolor=SURFACE, linewidth=1.5)
        ax.text(c + o + 0.004, y, f"{c + o:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys, [b[0] for b in bars], fontsize=9, color=INK)
    ax.set_xlim(0, 0.34)
    ax.set_xlabel("test-split harm mass per question (normalized by n=406)", fontsize=9, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)]
    ax.legend(handles, ["commission harm (c_com-weighted)", "omission harm (c_om-weighted)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              fontsize=8.5, frameon=False, labelcolor=INK2)
    out = EXP2_RESULTS_DIR / "policy_harms.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def fig_curve():
    """Uniform-threshold operating curve with policy points labeled."""
    ev = json.load(open(EXP2_RESULTS_DIR / "evaluation.json"))
    curve = ev["uniform_operating_curve"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0), facecolor=SURFACE)
    _style_ax(ax)
    ax.plot([c["abstention"] for c in curve], [c["combined_harm"] for c in curve],
            color=MUTED, linewidth=1.5, zorder=2)
    ax.scatter([c["abstention"] for c in curve], [c["combined_harm"] for c in curve],
               s=26, color=S1, zorder=3, linewidths=0)
    p = ev["policies"]
    points = [
        ("P1 always answer", 0.0, p["P1_always_answer"]["combined_harm"], S2),
        ("P3' derived", p["P3p_derived_t"]["abstention_rate"], p["P3p_derived_t"]["combined_harm"], S2),
        ("P2 uniform (matched)", p["P2_uniform_t*"]["abstention_rate"], p["P2_uniform_t*"]["combined_harm"], S2),
        ("P3' Bayes", ev["cpC_sensitivity_variants"]["P3p_bayes_t"]["abstention_rate"],
         ev["cpC_sensitivity_variants"]["P3p_bayes_t"]["combined_harm"], S2),
        ("P3 binned E1-table", ev["cpC_sensitivity_variants"]["P3_binned_e1_table_on_new_com_bins"]["abstention_rate"],
         ev["cpC_sensitivity_variants"]["P3_binned_e1_table_on_new_com_bins"]["combined_harm"], S2),
    ]
    for name, x, y, col in points:
        ax.scatter([x], [y], s=52, color=col, zorder=4, linewidths=1.2, edgecolors=SURFACE)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8.2, color=INK)
    ax.set_xlabel("abstention rate (test split)", fontsize=9, color=INK2)
    ax.set_ylabel("combined two-severity harm", fontsize=9, color=INK2)
    out = EXP2_RESULTS_DIR / "operating_curve_exp2.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (fig_map, fig_harms, fig_curve):
        print("wrote", fn())
