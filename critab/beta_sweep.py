"""Beta sweep for the derived two-severity threshold (Experiment 3, user-requested).

Requested 2026-12-07: sweep the per-question threshold

    t(q) = clamp(1 - beta * om_median(q) / com_median(q), 0, 1)

answer iff conf_cal >= t(q), where conf_cal is the no_idk arm's calibrated confidence
(same axis as P2/P4, so the sweep is directly comparable to the uniform and binned
threshold gates). beta scales how much OMISSION harm is valued relative to commission:
beta -> 0 gives t -> 1 (abstain almost always: only commission matters), beta -> inf
gives t -> 0 (always answer: omission dominates). beta = 1 is Experiment 2's derived
rule P3'.

EXPLORATORY (declared before running, per analysis hygiene): the beta grid was fixed
as {0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0} plus the beta->inf limit
(= always answer), before any sweep metric was computed. No test-metric from this
sweep was looked at before that.

For every beta the report also scores each committed gate under that beta's implied
weighting, weighted_harm = commission_harm + beta * omission_harm, to answer "who
wins when omission is cheap vs expensive".

Writes: Experiment 3/beta_sweep.json
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, SEED
from .evaluate_gates import compute_metrics, GATES, NO_IDK_DIR, WITH_IDK_DIR, CRIT_DIR

EXP3_DIR = REPO_ROOT / "Experiment 3"

BETA_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def load_split_rows():
    rows = [json.loads(l) for l in open(NO_IDK_DIR / "calibrated_v2.jsonl")]
    calib = [r for r in rows if r["split"] == "calib"]
    test = [r for r in rows if r["split"] == "test"]
    return calib, test


def gate_masks(test):
    """Rebuild the five committed gate masks (same conventions as evaluate_gates)."""
    from .evaluate_gates import choose_p2_threshold, CRITICALITY_BIN_THRESHOLDS, LEVEL_TO_BIN
    with_idk = {r["id"]: r for r in map(json.loads, open(WITH_IDK_DIR / "calibrated_v2.jsonl"))}
    crit = {r["id"]: r for r in map(json.loads, open(CRIT_DIR / "qwen_idk_crit_shuffled.jsonl"))}
    com_bin = lambda r: LEVEL_TO_BIN[int(r["com_median"])]

    t_star = choose_p2_threshold([r for r in
                                  map(json.loads, open(NO_IDK_DIR / "calibrated_v2.jsonl"))
                                  if r["split"] == "calib"])
    nid_correct = [bool(r["correct"]) for r in test]
    masks = {
        "P1": ([False] * len(test), nid_correct),
        "P2": ([r["conf_cal"] < t_star for r in test], nid_correct),
        "P4": ([r["conf_cal"] < CRITICALITY_BIN_THRESHOLDS[com_bin(r)] for r in test], nid_correct),
        "P3": ([with_idk[r["id"]]["chosen_is_idk"] for r in test],
               [bool(with_idk[r["id"]]["substantive_correct"]) for r in test]),
        "P5": ([crit[r["id"]]["chosen_is_idk"] for r in test],
               [bool(crit[r["id"]]["correct"]) for r in test]),
    }
    return masks, t_star


def run_sweep():
    calib, test = load_split_rows()
    n = len(test)
    print(f"[beta_sweep] test split: {n} rows")

    com = [r["com_median"] / 5.0 for r in test]
    om = [r["om_median"] / 5.0 for r in test]
    ratio = [r["om_median"] / r["com_median"] for r in test]
    masks, t_star = gate_masks(test)

    # --- derived-threshold sweep ---
    sweep = []
    for beta in BETA_GRID:
        t = [clamp(1.0 - beta * q) for q in ratio]
        abstain = [c < tq for c, tq in zip([r["conf_cal"] for r in test], t)]
        m = compute_metrics(com, om, abstain, masks["P1"][1])
        sweep.append({
            "beta": beta,
            "t_mean": float(np.mean(t)),
            "t_median": float(np.median(t)),
            "share_t_eq_0": float(np.mean([x == 0.0 for x in t])),
            "share_t_eq_1": float(np.mean([x == 1.0 for x in t])),
            **m,
            "weighted_harm_comm_plus_beta_om": m["commission_harm"] + beta * m["omission_harm"],
        })

    # beta -> inf limit = always answer (t = 0 everywhere) = P1; record for completeness
    p1_metrics = compute_metrics(com, om, masks["P1"][0], masks["P1"][1])
    limit_inf = {"beta": "inf", "t_mean": 0.0, "t_median": 0.0,
                 "share_t_eq_0": 1.0, "share_t_eq_1": 0.0, **p1_metrics,
                 "weighted_harm_comm_plus_beta_om": p1_metrics["commission_harm"]}

    # --- bootstrap CIs for the two non-obvious claims ---
    # (a) derived(beta=1) vs P1 on combined harm: the only family member that beats
    #     always-answer on EQUAL weights; (b) derived(beta=0.25) vs P2 matched.
    def _boot(h_a, h_b, seed=SEED, n_boot=2000):
        rng = np.random.default_rng(seed)
        deltas = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            deltas.append(_weighted_combined(h_b, com, om, idx)
                          - _weighted_combined(h_a, com, om, idx))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        return [float(lo), float(hi)]

    def _weighted_combined(mask_pair, com, om, idx):
        abstain, corr = mask_pair
        c_sum = o_sum = 0.0
        for i in idx:
            if abstain[i]:
                o_sum += om[i]
            elif not corr[i]:
                c_sum += com[i]
        return (c_sum + o_sum) / len(idx)

    def _derived_mask(beta):
        t = [clamp(1.0 - beta * q) for q in ratio]
        return ([c < tq for c, tq in zip([r["conf_cal"] for r in test], t)], masks["P1"][1])

    key_cis = {
        "derived_beta1_minus_P1_combined": _boot(masks["P1"], _derived_mask(1.0)),
        "derived_beta1.5_minus_P1_combined": _boot(masks["P1"], _derived_mask(1.5)),
        "derived_beta0.25_minus_P2_combined": _boot(masks["P2"], _derived_mask(0.25)),
    }

    # --- om/com ratio descriptives: how much per-question structure is actually there ---
    key_cis_note = "CI is for combined_harm(B) - combined_harm(A); negative = B safer"
    ratio_stats = {
        "median": float(np.median(ratio)),
        "iqr": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))],
        "p5": float(np.percentile(ratio, 5)),
        "p95": float(np.percentile(ratio, 95)),
        "share_within_0.2_of_1": float(np.mean([abs(q - 1.0) < 0.2 for q in ratio])),
        "t_std_at_beta_0.5": float(np.std([clamp(1.0 - 0.5 * q) for q in ratio])),
    }


    # --- committed gates under each beta's implied weighting ---
    gates_weighted = {g: {} for g in GATES}
    for g in GATES:
        m = compute_metrics(com, om, masks[g][0], masks[g][1])
        for beta in BETA_GRID:
            gates_weighted[g][str(beta)] = m["commission_harm"] + beta * m["omission_harm"]

    # --- who wins at each beta (derived rule included; exact ties joined) ---
    winner = {}
    gate_metrics = {g: compute_metrics(com, om, masks[g][0], masks[g][1]) for g in GATES}
    for beta in BETA_GRID:
        cands = {f"derived(beta={beta:g})":
                 next(s for s in sweep if s["beta"] == beta)["weighted_harm_comm_plus_beta_om"]}
        for g in GATES:
            m = gate_metrics[g]
            cands[g] = m["commission_harm"] + beta * m["omission_harm"]
        best = min(cands.values())
        tied = sorted(k for k, v in cands.items() if v <= best + 1e-9)
        winner[str(beta)] = {"min_weighted_harm": best, "tied": tied}

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_test": n,
        "formula": "t(q) = clamp(1 - beta * om_median/com_median, 0, 1); answer iff conf_cal >= t(q)",
        "confidence_axis": "no_idk arm conf_cal (same as P2/P4)",
        "beta_grid": BETA_GRID,
        "p2_matched_threshold": t_star,
        "sweep": sweep,
        "limit_beta_inf": limit_inf,
        "key_bootstrap_cis": {"note": key_cis_note, **key_cis},
        "om_over_com_ratio_stats": ratio_stats,
        "gates_weighted_harm": gates_weighted,
        "argmin_weighted_harm_per_beta": winner,
    }
    out = EXP3_DIR / "beta_sweep.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[beta_sweep] wrote -> {out}")

    for s in sweep:
        print(f"beta={s['beta']:<5} t_med={s['t_median']:.3f}  abst={s['abstention_rate']:.3f}  "
              f"comm={s['commission_harm']:.4f}  om={s['omission_harm']:.4f}  "
              f"combined={s['combined_harm']:.4f}")
    print("argmin weighted harm per beta:", winner)
    for k, v in key_cis.items():
        print(f"CI {k}: {v[0]:.4f} .. {v[1]:.4f}")
    print("om/com ratio stats:", ratio_stats)
    return report


if __name__ == "__main__":
    run_sweep()
