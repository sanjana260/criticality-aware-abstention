"""Omission-weight sweep for the five committed gates (Experiment 3, user-requested).

Requested 2026-12-07: combined harm for P1-P5 where omission is valued LESS than
commission, sweeping the omission weight:

    weighted_harm(w) = commission_harm + w * omission_harm,   w in [0, 1]

(w = 1 is the equal-weight combined harm used everywhere else in the report; w -> 0
values omission not at all, so pure abstention strategies look arbitrarily good and the
comparison reduces to commission harm alone.)

EXPLORATORY (declared before running): the grid is fixed at
w in {0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0} before any weighted metric
is computed. For each w we report:
  - weighted harm per gate (point estimate out of all n test questions);
  - argmin gate (exact ties joined);
  - paired-bootstrap 95% CI of the weighted-harm delta P1 - gate for every abstention
    gate (negative = the gate beats always-answer at this w);
  - the analytic crossover w* where P1 ties each gate (from point estimates).

Writes: Experiment 3/weight_sweep.json
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, SEED
from .evaluate_gates import compute_metrics, GATES, NO_IDK_DIR, WITH_IDK_DIR, CRIT_DIR
from .beta_sweep import gate_masks, load_split_rows

EXP3_DIR = REPO_ROOT / "Experiment 3"

W_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
N_BOOT = 2000
ABSTENTION_GATES = ["P2", "P3", "P4", "P5"]


def run_sweep():
    _, test = load_split_rows()
    n = len(test)
    print(f"[weight_sweep] test split: {n} rows")

    com = np.array([r["com_median"] / 5.0 for r in test])
    om = np.array([r["om_median"] / 5.0 for r in test])
    masks, _ = gate_masks(test)

    metrics = {g: compute_metrics(com.tolist(), om.tolist(), masks[g][0], masks[g][1])
               for g in GATES}

    # per-question contribution arrays: commission charged only on answered-and-wrong,
    # omission only on abstained (same convention as compute_metrics)
    contrib_c, contrib_o = {}, {}
    for g in GATES:
        abstain, corr = masks[g]
        contrib_c[g] = np.array([cv if (not a) and (not cr) else 0.0
                                 for cv, a, cr in zip(com, abstain, corr)])
        contrib_o[g] = np.array([ov if a else 0.0 for ov, a in zip(om, abstain)])

    # paired bootstrap: one resample index matrix shared across gates
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_c = {g: contrib_c[g][idx].sum(axis=1) / n for g in GATES}
    boot_o = {g: contrib_o[g][idx].sum(axis=1) / n for g in GATES}

    rows = []
    for w in W_GRID:
        wh = {g: metrics[g]["commission_harm"] + w * metrics[g]["omission_harm"] for g in GATES}
        best = min(wh.values())
        tied = sorted(k for k, v in wh.items() if v <= best + 1e-9)
        cis = {}
        for g in ABSTENTION_GATES:
            d = (boot_c["P1"] - boot_c[g]) + w * (boot_o["P1"] - boot_o[g])
            lo, hi = np.percentile(d, [2.5, 97.5])
            cis[g] = [float(lo), float(hi)]
        rows.append({
            "w": w,
            "weighted_harm": {g: float(wh[g]) for g in GATES},
            "argmin": {"tied": tied, "min_weighted_harm": float(best)},
            "bootstrap_ci95_P1_minus_gate": cis,
        })

    # analytic crossover: w* where P1 ties gate g (point estimates)
    crossover = {
        g: float((metrics["P1"]["commission_harm"] - metrics[g]["commission_harm"])
                 / (metrics[g]["omission_harm"] - metrics["P1"]["omission_harm"]))
        for g in ABSTENTION_GATES
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_test": n,
        "formula": "weighted_harm(w) = commission_harm + w * omission_harm (w = omission price "
                   "relative to commission; w=1 is the report's equal-weight combined harm)",
        "w_grid": W_GRID,
        "gate_metrics_equal_weight": metrics,
        "sweep": rows,
        "analytic_crossover_w_star_P1_vs_gate": crossover,
        "notes": "Paired bootstrap over test rows; CI is for weighted_harm(P1) - weighted_harm(gate); "
                 "negative = gate safer than always-answer at this w.",
    }
    out = EXP3_DIR / "weight_sweep.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[weight_sweep] wrote -> {out}")

    print(f"{'w':>4} " + " ".join(f"{g:>7}" for g in GATES) + "  argmin")
    for r in rows:
        wh = r["weighted_harm"]
        print(f"{r['w']:>4} " + " ".join(f"{wh[g]:>7.4f}" for g in GATES)
              + "  " + ",".join(r["argmin"]["tied"]))
    print("crossover w* (P1 ties gate):", crossover)
    return report


if __name__ == "__main__":
    run_sweep()
