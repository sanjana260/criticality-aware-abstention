"""Plots for the Experiment 3 five-gate comparison.

Generates (into Experiment 3/):
  reliability_gates.png      — with_idk arm raw vs calibrated confidence
  policies_gates.png         — commission / omission / combined harm per gate
  coverage_harm_gates.png    — P2 sweep curve + P1/P3/P4/P5 points
  tier_abstention_gates.png  — abstention by criticality tier per gate
  idk_uplift_gates.png       — P3 vs P5 IDK rate by confidence band and tier
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from .config import REPO_ROOT

WITH_IDK_DIR = REPO_ROOT / "data" / "inf" / "with_idk"
EXP4_DIR = REPO_ROOT / "Experiment 3"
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
    fig.savefig(EXP4_DIR / "reliability_gates.png", dpi=150)
    plt.close(fig)
    print("saved reliability_gates.png")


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
    ax.set_title("Five-gate comparison: harm by gate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "policies_gates.png", dpi=150)
    plt.close(fig)
    print("saved policies_gates.png")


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
    ax.set_title("Coverage vs combined harm (five-gate comparison)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "coverage_harm_gates.png", dpi=150)
    plt.close(fig)
    print("saved coverage_harm_gates.png")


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
    ax.set_title("Abstention by judged-criticality tier")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "tier_abstention_gates.png", dpi=150)
    plt.close(fig)
    print("saved tier_abstention_gates.png")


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

    fig.suptitle("Does criticality in the prompt move abstention where it matters?")
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "idk_uplift_gates.png", dpi=150)
    plt.close(fig)
    print("saved idk_uplift_gates.png")


def plot_beta_sweep():
    """Two-panel beta sweep figure (reads beta_sweep.json).

    (a) frontier: abstention vs combined harm, derived-family points annotated with beta,
        P2 sweep line and the committed gates for reference.
    (b) weighted harm (commission + beta*omission) vs beta for the derived rule and the gates.
    """
    beta_rep = json.load(open(EXP4_DIR / "beta_sweep.json"))
    rep = json.load(open(EXP4_DIR / "evaluation_gates.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) frontier
    ax = axes[0]
    sweep = [s for s in beta_rep["sweep"] if s["beta"] > 0]
    ax.plot([m["coverage"] for m in rep["P2_sweep"]],
            [m["combined_harm"] for m in rep["P2_sweep"]],
            "o-", color="#4C9BE8", label="P2 uniform sweep", zorder=2)
    xs = [1 - s["abstention_rate"] for s in sweep]
    ys = [s["combined_harm"] for s in sweep]
    ax.scatter(xs, ys, marker="D", s=60, color="#7B4CE8", zorder=3,
               label="derived t(q)=1-beta*om/com")
    for s, x, y in zip(sweep, xs, ys):
        ax.annotate(f"b={s['beta']:g}", (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=7)
    for g, marker in (("P1", "s"), ("P3", "^"), ("P4", "v"), ("P5", "P")):
        m = rep["gates"][g]
        ax.scatter([m["coverage"]], [m["combined_harm"]], marker=marker, s=80,
                   color=GATE_COLORS[g], zorder=4, label=GATE_LABELS[g])
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Combined harm (equal weights)")
    ax.set_title("Derived-threshold family vs frontier")
    ax.legend(fontsize=7)

    # (b) weighted harm vs beta
    ax = axes[1]
    betas = [b for b in beta_rep["beta_grid"] if b > 0]
    der = [next(s for s in beta_rep["sweep"] if s["beta"] == b)
           ["weighted_harm_comm_plus_beta_om"] for b in betas]
    ax.plot(betas, der, "D-", color="#7B4CE8", label="derived (own beta)")
    styles = {"P1": ("s--", GATE_COLORS["P1"]), "P2": ("o--", GATE_COLORS["P2"]),
              "P3": ("^--", GATE_COLORS["P3"]), "P4": ("v--", GATE_COLORS["P4"]),
              "P5": ("P--", GATE_COLORS["P5"])}
    for g in GATES:
        vals = [beta_rep["gates_weighted_harm"][g][str(b)] for b in betas]
        st, c = styles[g]
        ax.plot(betas, vals, st, color=c, label=GATE_LABELS[g], markersize=5)
    ax.set_xlabel("beta (omission weight relative to commission)")
    ax.set_ylabel("Weighted harm  commission + beta * omission")
    ax.set_title("Who wins when omission is priced differently?")
    ax.set_xscale("log")
    ax.legend(fontsize=7)

    fig.suptitle("Beta sweep: t(q) = clamp(1 - beta * om/com, 0, 1)")
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "beta_frontier_gates.png", dpi=150)
    plt.close(fig)
    print("saved beta_frontier_gates.png")


def plot_weight_sweep():
    """Weighted harm commission + w*omission vs omission weight w, P1-P5."""
    rep = json.load(open(EXP4_DIR / "weight_sweep.json"))
    ws = [r["w"] for r in rep["sweep"]]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for g in GATES:
        vals = [r["weighted_harm"][g] for r in rep["sweep"]]
        ax.plot(ws, vals, "o-", color=GATE_COLORS[g], label=GATE_LABELS[g])
    cross = rep["analytic_crossover_w_star_P1_vs_gate"]
    lo, hi = min(cross.values()), max(cross.values())
    ax.axvspan(lo, hi, color="#999999", alpha=0.2,
               label=f"P1 crossover band w*=[{lo:.2f}, {hi:.2f}]")
    ax.set_xlabel("Omission weight w  (weighted harm = commission + w * omission)")
    ax.set_ylabel("Weighted harm")
    ax.set_title("P1-P5 when omission is valued less than commission")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "omission_weight_gates.png", dpi=150)
    plt.close(fig)
    print("saved omission_weight_gates.png")


def plot_flat_om_sweep():
    """Weighted harm commission + c*abstention_rate vs flat omission penalty c, P1-P5."""
    rep = json.load(open(EXP4_DIR / "flat_om_sweep.json"))
    cs = [r["c"] for r in rep["sweep"]]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for g in GATES:
        vals = [r["weighted_harm"][g] for r in rep["sweep"]]
        ax.plot(cs, vals, "o-", color=GATE_COLORS[g], label=GATE_LABELS[g])
    cross = rep["analytic_crossover_c_star_P1_vs_gate"]
    lo, hi = min(cross.values()), max(cross.values())
    ax.axvspan(lo, hi, color="#999999", alpha=0.2,
               label=f"P1 crossover band c*=[{lo:.2f}, {hi:.2f}]")
    ax.set_xlabel("Flat omission penalty c  (every abstention costs the same)")
    ax.set_ylabel("Weighted harm = commission + c * abstention rate")
    ax.set_title("P1-P5 with a flat omission penalty (judge om scores removed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP4_DIR / "flat_om_gates.png", dpi=150)
    plt.close(fig)
    print("saved flat_om_gates.png")


def main():
    report = json.load(open(EXP4_DIR / "evaluation_gates.json"))
    plot_reliability()
    plot_policies(report)
    plot_coverage_harm(report)
    plot_tier_abstention(report)
    plot_idk_uplift(report)
    plot_beta_sweep()
    plot_weight_sweep()
    plot_flat_om_sweep()


if __name__ == "__main__":
    main()
