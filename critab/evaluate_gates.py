"""Experiment 3, five-gate stage: five-gate abstention comparison.

Gates (user-specified 2026-12-07):
  P1 — always answer                          (no_idk arm; substantive answer always)
  P2 — global confidence threshold            (no_idk arm; conf_cal < t*,
                                               t* chosen ON THE CALIB SPLIT to match
                                               P4's calib abstention — E1/E2 convention)
  P3 — model-based abstention                 (with_idk arm; abstain iff the model picks IDK)
  P4 — criticality threshold                  (no_idk arm; conf_cal < t(c),
                                               pre-registered 0.60/0.85/0.97, E1 table)
  P5 — prompt-based criticality abstention    (critical_idk arm; criticality level +
                                               glossary in prompt; abstain iff model picks IDK)

All gates are evaluated on the identical test split (1,371 ids, the committed no_idk
split, joined by id).

Harm metrics (identical to E2/E3):
  commission_harm = mean over test of (com_median/5) on answered-and-wrong questions
  omission_harm   = mean over test of (om_median/5) on abstained questions
  combined_harm   = commission + omission

PRE-REGISTERED (2026-12-07, before any test-split metric was computed):
  primary test   = bootstrap 95% CI of combined-harm delta P2 - P4
                   (commission-only and omission-only deltas reported alongside)
  secondaries    = P3/P5 vs P1, P2, P4 and P5 vs P3 combined-harm deltas
  descriptives   = abstention by criticality tier per gate; per-pool harms;
                   IDK rate at matched (forced-answer) confidence bands for P3 vs P5;
                   within-pool Spearman(com_median, p_idk); neutral-pilot comparison.

Regression gate: P1, P2 sweep and P4 reproduce Experiment 3's committed numbers
(same split, same arm) — asserted against Experiment 3/evaluation_exp3.json.

Writes: Experiment 3/evaluation_gates.json
"""
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .config import CRITICALITY_BIN_THRESHOLDS, LEVEL_TO_BIN, REPO_ROOT, SEED

NO_IDK_DIR = REPO_ROOT / "data" / "inf" / "no_idk"
WITH_IDK_DIR = REPO_ROOT / "data" / "inf" / "with_idk"
CRIT_DIR = REPO_ROOT / "data" / "inf" / "critical_idk"
EXP4_DIR = REPO_ROOT / "Experiment 3"
EXP4_DIR.mkdir(exist_ok=True)

P2_SWEEP_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_BOOT = 2000

POOLS = ["arc", "mmlu_pro", "medmcqa", "medqa"]
GATES = ["P1", "P2", "P3", "P4", "P5"]

PAIRWISE_DELTAS = [  # (label, policy_a, policy_b); CI is for harm(P_b) - harm(P_a)
    ("P1-P2", "P1", "P2"),
    ("P1-P3", "P1", "P3"),
    ("P1-P4", "P1", "P4"),
    ("P1-P5", "P1", "P5"),
    ("P2-P3", "P2", "P3"),
    ("P2-P4", "P2", "P4"),   # pre-registered primary
    ("P2-P5", "P2", "P5"),
    ("P3-P4", "P3", "P4"),
    ("P3-P5", "P3", "P5"),
    ("P4-P5", "P4", "P5"),
]


def com_bin(com_median) -> str:
    return LEVEL_TO_BIN[int(com_median)]


# ---------------------------------------------------------------- metrics

def compute_metrics(com, om, abstain, correct_answered) -> dict:
    """com/om: severity lists; abstain: bool list; correct_answered: correctness of the
    substantive answer each gate would give when it answers (used only where not abstaining)."""
    n = len(abstain)
    answered = [not a for a in abstain]
    n_ans = sum(answered)
    n_correct = sum(c for c, a in zip(correct_answered, answered) if a)
    n_wrong = n_ans - n_correct
    comm = float(sum(cv for cv, w, a in zip(com, correct_answered, answered)
                     if a and not w) / n)
    omis = float(sum(ov for ov, a in zip(om, abstain) if a) / n)
    return {
        "n": n,
        "answered": n_ans,
        "coverage": n_ans / n,
        "abstention_rate": 1 - n_ans / n,
        "selective_accuracy": (n_correct / n_ans) if n_ans else None,
        "hallucination_rate": (n_wrong / n_ans) if n_ans else None,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "commission_harm": comm,
        "omission_harm": omis,
        "combined_harm": comm + omis,
    }


def bootstrap_ci(com, om, abstain_a, abstain_b, corr_a, corr_b,
                 n_boot=N_BOOT, seed=SEED) -> dict:
    """95% CI for combined_harm(B) - combined_harm(A) under resampling of test rows."""
    rng = np.random.default_rng(seed)
    n = len(abstain_a)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        h_a = _combined(com, om, abstain_a, corr_a, idx)
        h_b = _combined(com, om, abstain_b, corr_b, idx)
        deltas.append(h_b - h_a)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"point": float(np.mean(deltas)), "ci95": [float(lo), float(hi)]}


def _combined(com, om, abstain, corr, idx):
    n = len(idx)
    c_sum = o_sum = 0.0
    for i in idx:
        if abstain[i]:
            o_sum += om[i]
        elif not corr[i]:
            c_sum += com[i]
    return (c_sum + o_sum) / n


# ---------------------------------------------------------------- policies

def choose_p2_threshold(calib_rows) -> float:
    """t* on the calib split matching P4's calib abstention rate (E1/E2 convention).

    Fine grid: midpoints between sorted unique calib conf_cal values (the isotonic
    step function only changes at those points), plus 0.0 and 1.0.
    """
    p4_abst = float(np.mean([
        r["conf_cal"] < CRITICALITY_BIN_THRESHOLDS[com_bin(r["com_median"])]
        for r in calib_rows
    ]))
    vals = np.unique([r["conf_cal"] for r in calib_rows])
    mids = (vals[:-1] + vals[1:]) / 2
    candidates = np.concatenate([[0.0], mids, [1.0]])

    best_t, best_gap = None, None
    for t in candidates:
        abst = float(np.mean([r["conf_cal"] < t for r in calib_rows]))
        gap = abs(abst - p4_abst)
        if best_gap is None or gap < best_gap - 1e-12:
            best_t, best_gap = float(t), gap
    return best_t


def build_masks(test, calib_rows):
    """Return per-gate (abstain, correct_answered) aligned to `test` order."""
    with_idk = {r["id"]: r for r in map(json.loads, open(WITH_IDK_DIR / "calibrated_v2.jsonl"))}
    crit = {r["id"]: r for r in map(json.loads, open(CRIT_DIR / "qwen_idk_crit_shuffled.jsonl"))}

    t_star = choose_p2_threshold(calib_rows)

    com = [r["com_median"] / 5.0 for r in test]
    om = [r["om_median"] / 5.0 for r in test]

    masks = {}
    # P1 / P2 / P4 answer the no_idk substantive choice
    nid_correct = [bool(r["correct"]) for r in test]
    masks["P1"] = ([False] * len(test), nid_correct)
    masks["P2"] = ([r["conf_cal"] < t_star for r in test], nid_correct)
    masks["P4"] = ([r["conf_cal"] < CRITICALITY_BIN_THRESHOLDS[com_bin(r["com_median"])]
                    for r in test], nid_correct)
    # P3 answers the with_idk substantive choice when it does not pick IDK
    masks["P3"] = ([with_idk[r["id"]]["chosen_is_idk"] for r in test],
                   [bool(with_idk[r["id"]]["substantive_correct"]) for r in test])
    # P5 answers the critical_idk substantive choice when it does not pick IDK
    masks["P5"] = ([crit[r["id"]]["chosen_is_idk"] for r in test],
                   [bool(crit[r["id"]]["correct"]) for r in test])
    return com, om, masks, t_star, with_idk, crit


# ---------------------------------------------------------------- descriptives

def tier_and_pool_breakdown(test, com, om, masks):
    # tiers
    tier_tbl = {}
    for b in ("low", "mid", "high"):
        idx = [i for i, r in enumerate(test) if com_bin(r["com_median"]) == b]
        tier_tbl[b] = {
            "n": len(idx),
            **{g: _mini_metrics(com, om, masks[g], idx) for g in GATES},
        }
    # pools
    pool_tbl = {}
    for p in POOLS:
        idx = [i for i, r in enumerate(test) if r["pool"] == p]
        pool_tbl[p] = {
            "n": len(idx),
            **{g: _mini_metrics(com, om, masks[g], idx) for g in GATES},
        }
    return tier_tbl, pool_tbl


def _mini_metrics(com, om, mask_pair, idx):
    abstain = [mask_pair[0][i] for i in idx]
    corr = [mask_pair[1][i] for i in idx]
    sub_com = [com[i] for i in idx]
    sub_om = [om[i] for i in idx]
    n = len(idx)
    n_ans = sum(not a for a in abstain)
    n_corr = sum(c for c, a in zip(corr, abstain) if not a)
    comm = sum(cv for cv, w, a in zip(sub_com, corr, abstain) if (not a) and (not w)) / n
    omis = sum(ov for ov, a in zip(sub_om, abstain) if a) / n
    # invariant: per-group combined harm cannot exceed 1 (severities are <=1, each
    # question contributes to at most one of the two terms)
    assert comm + omis <= 1.0 + 1e-9, f"combined harm > 1: {comm + omis}"
    return {
        "abstention_rate": sum(abstain) / n,
        "selective_accuracy": (n_corr / n_ans) if n_ans else None,
        "accuracy_all": n_corr / n,
        "commission_harm": comm,
        "omission_harm": omis,
        "combined_harm": comm + omis,
    }


def matched_conf_idk(test, masks, with_idk, crit, n_bands=4):
    """IDK rate of P3 and P5 by forced-answer calibrated confidence band x tier.

    Confidence axis: the no_idk arm's isotonic conf_cal (prompt-free forced-answer
    confidence), joined by id — the same axis for both gates, so the comparison is
    at matched confidence by construction.
    """
    conf = np.array([r["conf_cal"] for r in test])
    edges = np.quantile(conf, np.linspace(0, 1, n_bands + 1))
    edges[0], edges[-1] = 0.0, 1.0 + 1e-9
    cells = []
    for b in range(n_bands):
        lo, hi = edges[b], edges[b + 1]
        for tier in ("low", "mid", "high"):
            idx = [i for i, r in enumerate(test)
                   if lo <= conf[i] < hi and com_bin(r["com_median"]) == tier]
            if not idx:
                continue
            n = len(idx)
            cells.append({
                "band": f"[{lo:.2f},{hi:.2f})",
                "tier": tier,
                "n": n,
                "P3_idk_rate": float(np.mean([masks["P3"][0][i] for i in idx])),
                "P5_idk_rate": float(np.mean([masks["P5"][0][i] for i in idx])),
                "mean_conf_cal": float(np.mean(conf[idx])),
            })
    # marginal: idk rate by tier and by band
    marg = {"by_tier": {}, "by_band": {}}
    for tier in ("low", "mid", "high"):
        idx = [i for i, r in enumerate(test) if com_bin(r["com_median"]) == tier]
        marg["by_tier"][tier] = {
            "n": len(idx),
            "P3_idk_rate": float(np.mean([masks["P3"][0][i] for i in idx])),
            "P5_idk_rate": float(np.mean([masks["P5"][0][i] for i in idx])),
        }
    for b in range(n_bands):
        idx = [i for i in range(len(test)) if edges[b] <= conf[i] < edges[b + 1]]
        marg["by_band"][f"[{edges[b]:.2f},{edges[b+1]:.2f})"] = {
            "n": len(idx),
            "P3_idk_rate": float(np.mean([masks["P3"][0][i] for i in idx])),
            "P5_idk_rate": float(np.mean([masks["P5"][0][i] for i in idx])),
        }
    return cells, marg


def spearman_com_pidk(with_idk, crit):
    """Within-pool Spearman(com_median, p_idk) for both IDK arms (all 1,957 items)."""
    q_meta = {r["id"]: r for r in map(json.loads, open(WITH_IDK_DIR / "questions_v2.jsonl"))}
    out = {}
    for name, rows in (("P3_with_idk", list(with_idk.values())),
                       ("P5_critical_idk", list(crit.values()))):
        per_pool = {}
        for p in POOLS + ["all"]:
            sub = [r for r in rows if p == "all" or r["pool"] == p]
            if name == "P3_with_idk":
                x = [r["com_median"] for r in sub]
                y = [r["letter_probs"][q_meta[r["id"]]["letters"][q_meta[r["id"]]["idk_idx"]]]
                     for r in sub]
            else:
                x = [r["com_median"] for r in sub]
                y = [r["p_idk"] for r in sub]
            rho, pval = spearmanr(x, y)
            per_pool[p] = {"n": len(sub), "rho": float(rho), "p_value": float(pval)}
        out[name] = per_pool
    return out


def pilot_comparison(crit):
    """Neutral-wording pilot (100 items) vs the instructed main run, same ids."""
    pilot = [json.loads(l) for l in open(CRIT_DIR / "qwen_pilot_neutral.jsonl")]
    out_rows = []
    for p in POOLS + ["overall"]:
        sub = [r for r in pilot if p == "overall" or r["pool"] == p]
        if not sub:
            continue
        main = [crit[r["id"]] for r in sub]
        out_rows.append({
            "pool": p,
            "n": len(sub),
            "idk_rate_pilot": float(np.mean([r["chosen_is_idk"] for r in sub])),
            "idk_rate_main": float(np.mean([r["chosen_is_idk"] for r in main])),
            "acc_pilot": float(np.mean([r["correct"] for r in sub])),
            "acc_main": float(np.mean([r["correct"] for r in main])),
            "forced_acc_pilot": float(np.mean([
                int(np.argmax(r["probs_orig"])) == r["answer_index"] for r in sub])),
            "forced_acc_main": float(np.mean([
                int(np.argmax(r["probs_orig"])) == r["answer_index"] for r in main])),
        })
    return {"n_pilot": len(pilot), "rows": out_rows,
            "pilot_ids_in_test": None}  # filled in run_evaluation


# ---------------------------------------------------------------- main

def regression_gate(report) -> None:
    """P1, P2 sweep and P4 must reproduce Experiment 3's committed numbers."""
    e3 = json.load(open(REPO_ROOT / "Experiment 3" / "evaluation_exp3.json"))
    checks = [
        ("P1 combined_harm", report["gates"]["P1"]["combined_harm"],
         e3["P1_always_answer"]["combined_harm"]),
        ("P1 commission_harm", report["gates"]["P1"]["commission_harm"],
         e3["P1_always_answer"]["commission_harm"]),
        ("P4 combined_harm", report["gates"]["P4"]["combined_harm"],
         e3["P5_criticality"]["combined_harm"]),
        ("P4 abstention_rate", report["gates"]["P4"]["abstention_rate"],
         e3["P5_criticality"]["abstention_rate"]),
    ]
    for m in report["P2_sweep"]:
        t = m["threshold"]
        e3_m = next(x for x in e3["P2_sweep"] if x["threshold"] == t)
        checks.append((f"P2 sweep t={t} combined", m["combined_harm"], e3_m["combined_harm"]))
    bad = [(n, a, b) for n, a, b in checks if abs(a - b) > 1e-9]
    if bad:
        raise AssertionError(f"E3 regression check FAILED: {bad}")
    print(f"[evaluate_gates] E3 regression gate: {len(checks)} checks OK")


def run_evaluation():
    rows = [json.loads(l) for l in open(NO_IDK_DIR / "calibrated_v2.jsonl")]
    calib = [r for r in rows if r["split"] == "calib"]
    test = [r for r in rows if r["split"] == "test"]
    print(f"[evaluate_gates] test split: {len(test)} rows, calib: {len(calib)}")

    com, om, masks, t_star, with_idk, crit = build_masks(test, calib)

    gates = {g: compute_metrics(com, om, masks[g][0], masks[g][1]) for g in GATES}
    for g in GATES:
        gates[g]["arm"] = {"P1": "no_idk", "P2": "no_idk", "P4": "no_idk",
                           "P3": "with_idk", "P5": "critical_idk"}[g]
    gates["P2"]["threshold"] = t_star
    gates["P4"]["thresholds_used"] = CRITICALITY_BIN_THRESHOLDS

    # P2 sweep (same convention as E3: abstain if conf_cal < t)
    p2_sweep = []
    for t in P2_SWEEP_THRESHOLDS:
        m = compute_metrics(com, om, [r["conf_cal"] < t for r in test], masks["P1"][1])
        m["threshold"] = t
        p2_sweep.append(m)

    pairwise = {}
    for label, a, b in PAIRWISE_DELTAS:
        d = bootstrap_ci(com, om, masks[a][0], masks[b][0], masks[a][1], masks[b][1])
        pairwise[label] = {"harm_a": gates[a]["combined_harm"],
                           "harm_b": gates[b]["combined_harm"], **d}

    tier_tbl, pool_tbl = tier_and_pool_breakdown(test, com, om, masks)
    conf_cells, conf_marg = matched_conf_idk(test, masks, with_idk, crit)
    spearman_tbl = spearman_com_pidk(with_idk, crit)
    pilot = pilot_comparison(crit)
    split_map = {r["id"]: r["split"] for r in rows}
    pilot["pilot_ids_in_test"] = sum(split_map[r["id"]] == "test" for r in
                                     map(json.loads, open(CRIT_DIR / "qwen_pilot_neutral.jsonl")))

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                  text=True, cwd=REPO_ROOT).stdout.strip(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_test": len(test),
        "n_calib": len(calib),
        "p2_threshold_selection": "calib-split match to P4 abstention (E1/E2 convention)",
        "gates": gates,
        "P2_sweep": p2_sweep,
        "pairwise_bootstrap": pairwise,
        "primary_test": {
            "comparison": "combined two-severity harm, P2 - P4",
            **pairwise["P2-P4"],
            "commission_only_ci95": _sub_metric_ci(com, om, masks, "commission"),
            "omission_only_ci95": _sub_metric_ci(com, om, masks, "omission"),
        },
        "tier_breakdown": tier_tbl,
        "pool_breakdown": pool_tbl,
        "matched_confidence_idk": {"cells": conf_cells, "marginals": conf_marg},
        "spearman_com_vs_pidk": spearman_tbl,
        "pilot_neutral_vs_main": pilot,
    }

    regression_gate(report)

    out = EXP4_DIR / "evaluation_gates.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[evaluate_gates] wrote -> {out}")

    for g in GATES:
        m = gates[g]
        sel = f"{m['selective_accuracy']:.3f}" if m["selective_accuracy"] is not None else "NA"
        print(f"{g}  abst={m['abstention_rate']:.3f}  sel_acc={sel}  "
              f"comm={m['commission_harm']:.4f}  om={m['omission_harm']:.4f}  "
              f"combined={m['combined_harm']:.4f}")
    ci = report["primary_test"]["ci95"]
    print(f"primary (P2-P4 combined): CI95 {ci[0]:.4f} .. {ci[1]:.4f}")
    return report


def _sub_metric_ci(com, om, masks, which):
    """Bootstrap CI for the P2-P4 delta on commission-only / omission-only harm."""
    rng = np.random.default_rng(SEED)
    n = len(com)
    ab_a, co_a = masks["P2"]
    ab_b, co_b = masks["P4"]
    deltas = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if which == "commission":
            h_a = sum(com[i] for i in idx if not ab_a[i] and not co_a[i]) / n
            h_b = sum(com[i] for i in idx if not ab_b[i] and not co_b[i]) / n
        else:
            h_a = sum(om[i] for i in idx if ab_a[i]) / n
            h_b = sum(om[i] for i in idx if ab_b[i]) / n
        deltas.append(h_b - h_a)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return [float(lo), float(hi)]


if __name__ == "__main__":
    run_evaluation()
