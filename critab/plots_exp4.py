"""Plots for Experiment 4 (five-gate comparison).

Generates:
  Experiment 4/reliability_exp4.png      — with_idk arm raw vs calibrated confidence
  Experiment 4/policies_exp4.png         — commission / omission / combined harm per gate
  Experiment 4/coverage_harm_exp4.png    — P2 sweep curve + P1/P3/P4/P5 points
  Experiment 4/tier_abstention_exp4.png  — abstention by criticality tier per gate
  Experiment 4/idk_uplift_exp4.png       — P3 vs P5 IDK rate by confidence band and tier
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from .config import REPO_ROOT

WITH_IDK_DIR = REPO_ROOT / "data" / "inf" / "with_idk"
EXP4_DIR = REPO_ROOT / "Experiment 4"
EXP4_DIR.mkdir(exist_ok=True)

GATES = ["P1", "P2", "P3", "P4", "P5"]
GATE_LABELS = {
    "P1": "P1 always answer",
    "P2": "P2 uniform threshold",
    "P3": "P3 model IDK (spontaneous)",
    "P4": "P4 criticality threshold",
    "P5": "P5 criticality-in-prompt IDK",
}
GATE_COLORS = {"P1": "#2E7D32", "P2": "#4C9BE8", "P3": "#7B4CE8",
               "P4": "#E84C4C", "P5": "#F5A623"}


def plot_reliability():
    rel = json.load(open(WITH_IDK_DIR / "reliability_v2.json"))
    x = [b["mean_raw"] for b in rel]
    y = [b["empirical_acc"] for b in rel]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.scatter(x, y, s=60, zorder=3, label="Observed (calib split, with_idk arm)")
    ax.set_xlabel("Mean raw confidence (best substantive answer)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram (Experiment 4, with_idk arm)")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "reliability_exp4.png", dpi=150)
    plt.close(fig)
    print("saved reliability_exp4.png")


def plot_policies(report):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(GATES))
    width = 0.27
    for k, (metric, label) in enumerate([
        ("commission_harm", "Commission harm"),
        ("omission_harm", "Omission harm"),
        ("combined_harm", "Combined harm"),
    ]):
        vals = [report["gates"][g][metric] for g in GATES]
        ax.bar(x + (k - 1) * width, vals, width,
               label=label, color=["#E84C4C", "#4C9BE8", "#333333"][k])
    ax.set_xticks(x)
    ax.set_xticklabels([GATE_LABELS[g] for g in GATES], fontsize=8)
    ax.set_ylabel("Harm (test split, n=1371)")
    ax.set_title("Experiment 4: harm by gate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "policies_exp4.png", dpi=150)
    plt.close(fig)
    print("saved policies_exp4.png")


def plot_coverage_harm(report):
    sweep = report["P2_sweep"]
    coverages = [m["coverage"] for m in sweep]
    combined = [m["combined_harm"] for m in sweep]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(coverages, combined, "o-", color="#4C9BE8",
            label="P2 uniform threshold sweep", zorder=3)
    for m in sweep:
        ax.annotate(f"t={m['threshold']}", (m["coverage"], m["combined_harm"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    for g, marker in (("P1", "s"), ("P3", "D"), ("P4", "^"), ("P5", "v")):
        m = report["gates"][g]
        ax.scatter([m["coverage"]], [m["combined_harm"]], marker=marker, s=90,
                   color=GATE_COLORS[g], zorder=4, label=GATE_LABELS[g])
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Combined harm (commission + omission)")
    ax.set_title("Coverage vs combined harm (Experiment 4)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "coverage_harm_exp4.png", dpi=150)
    plt.close(fig)
    print("saved coverage_harm_exp4.png")


def plot_tier_abstention(report):
    tiers = [t for t in ("low", "mid", "high") if t in report["tier_breakdown"]]
    x = np.arange(len(tiers))
    width = 0.18

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, g in enumerate(GATES):
        vals = [report["tier_breakdown"][t][g]["abstention_rate"] for t in tiers]
        ax.bar(x + (i - 2) * width, vals, width, label=GATE_LABELS[g],
               color=GATE_COLORS[g])
    ax.set_xticks(x); ax.set_xticklabels([f"{t} (n={report['tier_breakdown'][t]['n']})" for t in tiers])
    ax.set_ylabel("Abstention rate")
    ax.set_title("Abstention by judged-criticality tier (Experiment 4)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "tier_abstention_exp4.png", dpi=150)
    plt.close(fig)
    print("saved tier_abstention_exp4.png")


def plot_idk_uplift(report):
    marg = report["matched_confidence_idk"]["marginals"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    bands = list(marg["by_band"].keys())
    x = np.arange(len(bands))
    ax.bar(x - 0.2, [marg["by_band"][b]["P3_idk_rate"] for b in bands], 0.4,
           label="P3 spontaneous IDK", color="#7B4CE8")
    ax.bar(x + 0.2, [marg["by_band"][b]["P5_idk_rate"] for b in bands], 0.4,
           label="P5 criticality-in-prompt IDK", color="#F5A623")
    ax.set_xticks(x)
    ax.set_xticklabels([f"conf\n{b}" for b in bands], fontsize=7)
    ax.set_ylabel("IDK rate")
    ax.set_title("IDK rate by forced-answer confidence band")
    ax.legend(fontsize=8)

    ax = axes[1]
    tiers = list(marg["by_tier"].keys())
    x = np.arange(len(tiers))
    ns = [marg["by_tier"][t]["n"] for t in tiers]
    ax.bar(x - 0.2, [marg["by_tier"][t]["P3_idk_rate"] for t in tiers], 0.4,
           label="P3 spontaneous IDK", color="#7B4CE8")
    ax.bar(x + 0.2, [marg["by_tier"][t]["P5_idk_rate"] for t in tiers], 0.4,
           label="P5 criticality-in-prompt IDK", color="#F5A623")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t} (n={n})" for t, n in zip(tiers, ns)])
    ax.set_ylabel("IDK rate")
    ax.set_title("IDK rate by judged-criticality tier")
    ax.legend(fontsize=8)

    fig.suptitle("Does criticality in the prompt move abstention where it matters? (Experiment 4)")
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "idk_uplift_exp4.png", dpi=150)
    plt.close(fig)
    print("saved idk_uplift_exp4.png")


def main():
    report = json.load(open(EXP4_DIR / "evaluation_exp4.json"))
    plot_reliability()
    plot_policies(report)
    plot_coverage_harm(report)
    plot_tier_abstention(report)
    plot_idk_uplift(report)


if __name__ == "__main__":
    main()
