"""Flat-omission-penalty sweep for the five committed gates (Experiment 3, user-requested).

Motivation (user, 2026-12-13): the judge's omission severity correlates almost perfectly with
commission (om=com on 85.3% of items), so the omission side of the harm metric carries no
independent signal. This sweep replaces the per-question omission severity with a FLAT penalty:

    weighted_harm(c) = commission_harm (unchanged, com_median/5 on answered-and-wrong)
                       + c * (number of abstentions) / n

where c is the same price for EVERY abstention, regardless of the question's judged severity.
Abstaining on a trivia question costs the same as abstaining on a critical one, so the judge's
omission scores drop out of the metric entirely and gate rankings can only reflect commission
savings vs raw abstention volume.

EXPLORATORY (declared before running): grid fixed at
c in {0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0} before any metric was
computed. For each c: per-gate weighted harm, argmin (ties joined), paired-bootstrap 95% CI of
P1 - gate, and the analytic crossover c* where P1 ties each gate.

Writes: Experiment 3/flat_om_sweep.json
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, SEED
from .evaluate_gates import compute_metrics, GATES, NO_IDK_DIR
from .beta_sweep import gate_masks, load_split_rows

EXP3_DIR = REPO_ROOT / "Experiment 3"

C_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0]
N_BOOT = 2000
REPORT_GATES = ["P2", "P3", "P4", "P5"]  # abstention gates, for CI columns


def run_sweep():
    _, test = load_split_rows()
    n = len(test)
    print(f"[flat_om_sweep] test split: {n} rows")

    com = np.array([r["com_median"] / 5.0 for r in test])
    masks, _ = gate_masks(test)

    metrics = {g: compute_metrics(com.tolist(), [0.0] * n, masks[g][0], masks[g][1])
               for g in GATES}

    # per-question commission contribution (unchanged) + abstention indicator (flat side)
    contrib_c, abstain_n = {}, {}
    for g in GATES:
        abstain, corr = masks[g]
        contrib_c[g] = np.array([cv if (not a) and (not cr) else 0.0
                                 for cv, a, cr in zip(com, abstain, corr)])
        abstain_n[g] = float(np.mean(abstain))

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_c = {g: contrib_c[g][idx].sum(axis=1) / n for g in GATES}
    boot_a = {g: np.array(masks[g][0])[idx].sum(axis=1) / n for g in GATES}

    rows = []
    for c in C_GRID:
        wh = {g: metrics[g]["commission_harm"] + c * abstain_n[g] for g in GATES}
        best = min(wh.values())
        tied = sorted(k for k, v in wh.items() if v <= best + 1e-9)
        cis = {}
        for g in REPORT_GATES:
            d = (boot_c["P1"] - boot_c[g]) + c * (0.0 - boot_a[g])  # P1 never abstains
            lo, hi = np.percentile(d, [2.5, 97.5])
            cis[g] = [float(lo), float(hi)]
        rows.append({
            "c": c,
            "weighted_harm": {g: float(wh[g]) for g in GATES},
            "argmin": {"tied": tied, "min_weighted_harm": float(best)},
            "bootstrap_ci95_P1_minus_gate": cis,
        })

    crossover = {
        g: float((metrics["P1"]["commission_harm"] - metrics[g]["commission_harm"])
                 / abstain_n[g])
        for g in REPORT_GATES
    }
    # gate-vs-gate crossovers (flat penalty: ranking depends only on comm harm and abstention rate)
    pair_cross = {}
    for a in REPORT_GATES:
        for b in REPORT_GATES:
            if a >= b:
                continue
            da = abstain_n[a] - abstain_n[b]
            if da == 0:
                continue
            pair_cross[f"{a}_vs_{b}"] = float(
                (metrics[b]["commission_harm"] - metrics[a]["commission_harm"]) / da)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_test": n,
        "formula": "weighted_harm(c) = commission_harm + c * abstention_rate "
                   "(flat omission penalty; judge om scores not used)",
        "c_grid": C_GRID,
        "abstention_rate_per_gate": abstain_n,
        "gate_metrics_zero_om": metrics,
        "sweep": rows,
        "analytic_crossover_c_star_P1_vs_gate": crossover,
        "gate_vs_gate_crossover_c_star": pair_cross,
        "notes": "Paired bootstrap over test rows; CI is for weighted_harm(P1) - weighted_harm(gate); "
                 "negative = gate safer than always-answer at this flat penalty.",
    }
    out = EXP3_DIR / "flat_om_sweep.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[flat_om_sweep] wrote -> {out}")

    print(f"{'c':>5} " + " ".join(f"{g:>7}" for g in GATES) + "  argmin")
    for r in rows:
        wh = r["weighted_harm"]
        print(f"{r['c']:>5} " + " ".join(f"{wh[g]:>7.4f}" for g in GATES)
              + "  " + ",".join(r["argmin"]["tied"]))
    print("abstention rates:", {k: round(v, 3) for k, v in abstain_n.items()})
    print("crossover c* (P1 ties gate):", {k: round(v, 3) for k, v in crossover.items()})
    print("gate-vs-gate crossovers:", {k: round(v, 3) for k, v in pair_cross.items()})
    return report


if __name__ == "__main__":
    run_sweep()
