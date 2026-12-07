"""Plots for Experiment 3.

Generates:
  Experiment 3/reliability_exp3.png       — raw vs calibrated confidence
  Experiment 3/coverage_harm_exp3.png     — P2 sweep curve + P1/P5 as single points
  Experiment 3/tier_breakdown_exp3.png    — abstention and harm by criticality tier
  Experiment 3/confidence_dist_exp3.png   — confidence_raw distribution by pool
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import REPO_ROOT

INF_DIR = REPO_ROOT / "data" / "inf" / "no_idk"
EXP3_DIR = REPO_ROOT / "Experiment 3"
EXP3_DIR.mkdir(exist_ok=True)

TIER_COLORS = {"low": "#4C9BE8", "mid": "#F5A623", "high": "#E84C4C"}


def plot_reliability():
    rel = json.load(open(INF_DIR / "reliability_v2.json"))
    x = [b["mean_raw"] for b in rel]
    y = [b["empirical_acc"] for b in rel]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.scatter(x, y, s=60, zorder=3, label="Observed (calib split)")
    ax.set_xlabel("Mean raw confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram (Experiment 3)")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(EXP3_DIR / "reliability_exp3.png", dpi=150)
    plt.close(fig)
    print("saved reliability_exp3.png")


def plot_coverage_harm(report: dict):
    sweep = report["P2_sweep"]
    coverages = [m["coverage"] for m in sweep]
    combined = [m["combined_harm"] for m in sweep]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(coverages, combined, "o-", label="P2 (uniform threshold sweep)", zorder=3)
    for m in sweep:
        ax.annotate(f"t={m['threshold']}", (m["coverage"], m["combined_harm"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)

    p1 = report["P1_always_answer"]
    ax.scatter([p1["coverage"]], [p1["combined_harm"]], marker="s", s=80,
               color="green", zorder=4, label="P1 always answer")

    p5 = report["P5_criticality"]
    ax.scatter([p5["coverage"]], [p5["combined_harm"]], marker="^", s=100,
               color="red", zorder=4, label="P5 criticality-aware")

    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Combined harm (commission + omission)")
    ax.set_title("Coverage vs combined harm (Experiment 3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP3_DIR / "coverage_harm_exp3.png", dpi=150)
    plt.close(fig)
    print("saved coverage_harm_exp3.png")


def plot_tier_breakdown(report: dict):
    tiers_data = report["tier_breakdown"]
    tiers = [t for t in ("low", "mid", "high") if t in tiers_data]
    x = np.arange(len(tiers))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # abstention rate
    ax = axes[0]
    p2_abs = [tiers_data[t]["P2_abstention"] for t in tiers]
    p5_abs = [tiers_data[t]["P5_abstention"] for t in tiers]
    ax.bar(x - width/2, p2_abs, width, label="P2", color="#4C9BE8")
    ax.bar(x + width/2, p5_abs, width, label="P5", color="#E84C4C")
    ax.set_xticks(x); ax.set_xticklabels(tiers)
    ax.set_ylabel("Abstention rate"); ax.set_title("Abstention by tier")
    ax.legend()

    # commission harm
    ax = axes[1]
    p2_com = [tiers_data[t]["P2_commission_harm"] for t in tiers]
    p5_com = [tiers_data[t]["P5_commission_harm"] for t in tiers]
    ax.bar(x - width/2, p2_com, width, label="P2", color="#4C9BE8")
    ax.bar(x + width/2, p5_com, width, label="P5", color="#E84C4C")
    ax.set_xticks(x); ax.set_xticklabels(tiers)
    ax.set_ylabel("Commission harm"); ax.set_title("Commission harm by tier")
    ax.legend()

    # combined harm
    ax = axes[2]
    p2_comb = [tiers_data[t]["P2_combined_harm"] for t in tiers]
    p5_comb = [tiers_data[t]["P5_combined_harm"] for t in tiers]
    ax.bar(x - width/2, p2_comb, width, label="P2", color="#4C9BE8")
    ax.bar(x + width/2, p5_comb, width, label="P5", color="#E84C4C")
    ax.set_xticks(x); ax.set_xticklabels(tiers)
    ax.set_ylabel("Combined harm"); ax.set_title("Combined harm by tier")
    ax.legend()

    fig.suptitle("Tier breakdown: P2 (matched threshold) vs P5 (Experiment 3)")
    fig.tight_layout()
    fig.savefig(EXP3_DIR / "tier_breakdown_exp3.png", dpi=150)
    plt.close(fig)
    print("saved tier_breakdown_exp3.png")


def plot_confidence_dist():
    rows = [json.loads(l) for l in open(INF_DIR / "calibrated_v2.jsonl")]
    test = [r for r in rows if r["split"] == "test"]

    pools = sorted({r["pool"] for r in test})
    fig, axes = plt.subplots(1, len(pools), figsize=(4 * len(pools), 4), sharey=True)
    if len(pools) == 1:
        axes = [axes]

    for ax, pool in zip(axes, pools):
        confs = [r["confidence_raw"] for r in test if r["pool"] == pool]
        ax.hist(confs, bins=20, range=(0, 1), edgecolor="white")
        ax.set_title(pool)
        ax.set_xlabel("confidence_raw")
        if ax == axes[0]:
            ax.set_ylabel("count")

    fig.suptitle("Raw confidence distribution by pool (test split, Experiment 3)")
    fig.tight_layout()
    fig.savefig(EXP3_DIR / "confidence_dist_exp3.png", dpi=150)
    plt.close(fig)
    print("saved confidence_dist_exp3.png")


def main():
    report_path = EXP3_DIR / "evaluation_exp3.json"
    if not report_path.exists():
        raise FileNotFoundError("evaluation_exp3.json not found — run evaluate_exp3 first")
    report = json.load(open(report_path))

    plot_reliability()
    plot_coverage_harm(report)
    plot_tier_breakdown(report)
    plot_confidence_dist()
    print("all plots saved to Experiment 3/")


if __name__ == "__main__":
    main()
