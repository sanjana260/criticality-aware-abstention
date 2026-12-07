"""Experiment 3 evaluation: P1, P2 (sweep), P5 (criticality-aware).

P1: always answer (no abstention).
P2: abstain if conf_cal < threshold; sweep [0.1..0.9].
P5: abstain if conf_cal < t(criticality_bin); bins from com_median;
    thresholds from CRITICALITY_BIN_THRESHOLDS (same as E1: low=0.60, mid=0.85, high=0.97).

Harm metrics use separate com/om severities from items_v2 judge scores:
  commission_harm = mean over test of (com_median/5) for answered-and-wrong questions
  omission_harm   = mean over test of (om_median/5) for abstained questions
  combined_harm   = commission_harm + omission_harm

Writes: Experiment 3/evaluation_exp3.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import CRITICALITY_BIN_THRESHOLDS, REPO_ROOT

INF_DIR = REPO_ROOT / "data" / "inf" / "no_idk"
EXP3_DIR = REPO_ROOT / "Experiment 3"
EXP3_DIR.mkdir(exist_ok=True)

P2_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

LEVEL_TO_BIN = {1: "low", 2: "low", 3: "mid", 4: "high", 5: "high"}


def com_bin(r: dict) -> str:
    return LEVEL_TO_BIN[int(r["com_median"])]


def abstain(r: dict, threshold: float) -> bool:
    return r["conf_cal"] < threshold


def commission_harm(rows: list[dict], answered_mask: list[bool]) -> float:
    return float(sum(
        r["com_median"] / 5.0
        for r, a in zip(rows, answered_mask)
        if a and not r["correct"]
    ) / len(rows))


def omission_harm(rows: list[dict], answered_mask: list[bool]) -> float:
    return float(sum(
        r["om_median"] / 5.0
        for r, a in zip(rows, answered_mask)
        if not a
    ) / len(rows))


def compute_metrics(rows: list[dict], answered_mask: list[bool]) -> dict:
    n = len(rows)
    answered_idx = [i for i, a in enumerate(answered_mask) if a]
    correct = sum(rows[i]["correct"] for i in answered_idx)
    wrong = len(answered_idx) - correct
    comm = commission_harm(rows, answered_mask)
    omis = omission_harm(rows, answered_mask)
    return {
        "n": n,
        "answered": len(answered_idx),
        "coverage": len(answered_idx) / n,
        "abstention_rate": 1 - len(answered_idx) / n,
        "accuracy_all": correct / n,
        "selective_accuracy": (correct / len(answered_idx)) if answered_idx else float("nan"),
        "hallucination_rate": (wrong / len(answered_idx)) if answered_idx else float("nan"),
        "n_correct": correct,
        "n_wrong": wrong,
        "commission_harm": comm,
        "omission_harm": omis,
        "combined_harm": comm + omis,
    }


def tier_breakdown(rows: list[dict], mask_p2: list[bool], mask_p5: list[bool]) -> dict:
    tiers: dict[str, dict] = {}
    for b in ("low", "mid", "high"):
        sub = [(r, m2, m5) for r, m2, m5 in zip(rows, mask_p2, mask_p5) if com_bin(r) == b]
        if not sub:
            continue
        sub_rows, sub_m2, sub_m5 = zip(*sub)
        tiers[b] = {
            "n": len(sub_rows),
            "P2": compute_metrics(list(sub_rows), list(sub_m2)),
            "P5": compute_metrics(list(sub_rows), list(sub_m5)),
        }
    return tiers


def bootstrap_harm_delta(rows, mask_a, mask_b, n_boot=1000, seed=0):
    """Bootstrap 95% CI for combined_harm(P_b) - combined_harm(P_a)."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = [rows[i] for i in idx]
        ma = [mask_a[i] for i in idx]
        mb = [mask_b[i] for i in idx]
        ha = commission_harm(sub, ma) + omission_harm(sub, ma)
        hb = commission_harm(sub, mb) + omission_harm(sub, mb)
        deltas.append(hb - ha)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def run_evaluation(rows: list[dict]) -> dict:
    test = [r for r in rows if r["split"] == "test"]
    n = len(test)
    print(f"[evaluate_exp3] test split: {n} rows")

    # criticality distribution
    crit_dist = defaultdict(int)
    for r in test:
        crit_dist[com_bin(r)] += 1

    # P1 — always answer
    mask_p1 = [True] * n
    p1_metrics = compute_metrics(test, mask_p1)

    # P2 — sweep thresholds
    p2_sweep = []
    best_p2_mask = None
    best_p2_t = None
    for t in P2_THRESHOLDS:
        mask = [not abstain(r, t) for r in test]
        m = compute_metrics(test, mask)
        m["threshold"] = t
        p2_sweep.append(m)
        # pick the threshold closest to P5's abstention rate for matched comparison
        if best_p2_mask is None:
            best_p2_mask = mask
            best_p2_t = t

    # P5 — criticality-aware thresholds
    mask_p5 = [not abstain(r, CRITICALITY_BIN_THRESHOLDS[com_bin(r)]) for r in test]
    p5_metrics = compute_metrics(test, mask_p5)
    p5_metrics["thresholds_used"] = CRITICALITY_BIN_THRESHOLDS

    # find P2 threshold that best matches P5 abstention rate (for fair comparison)
    p5_abstention = p5_metrics["abstention_rate"]
    matched_p2 = min(p2_sweep, key=lambda m: abs(m["abstention_rate"] - p5_abstention))
    matched_p2_mask = [not abstain(r, matched_p2["threshold"]) for r in test]

    # bootstrap CI: combined harm delta P2(matched) vs P5
    lo_ci, hi_ci = bootstrap_harm_delta(test, matched_p2_mask, mask_p5)

    # tier breakdown: P2 at matched threshold vs P5
    tiers = tier_breakdown(test, matched_p2_mask, mask_p5)

    report = {
        "n_test": n,
        "criticality_distribution": dict(crit_dist),
        "P1_always_answer": p1_metrics,
        "P2_sweep": p2_sweep,
        "P2_matched_threshold": matched_p2["threshold"],
        "P5_criticality": p5_metrics,
        "harm_delta_P2_minus_P5_bootstrap95": [lo_ci, hi_ci],
        "tier_breakdown": {
            b: {
                "n": v["n"],
                "P2_abstention": v["P2"]["abstention_rate"],
                "P2_selective_acc": v["P2"]["selective_accuracy"],
                "P2_commission_harm": v["P2"]["commission_harm"],
                "P2_omission_harm": v["P2"]["omission_harm"],
                "P2_combined_harm": v["P2"]["combined_harm"],
                "P5_abstention": v["P5"]["abstention_rate"],
                "P5_selective_acc": v["P5"]["selective_accuracy"],
                "P5_commission_harm": v["P5"]["commission_harm"],
                "P5_omission_harm": v["P5"]["omission_harm"],
                "P5_combined_harm": v["P5"]["combined_harm"],
            }
            for b, v in tiers.items()
        },
    }
    return report


def main():
    cal_path = INF_DIR / "calibrated_v2.jsonl"
    if not cal_path.exists():
        raise FileNotFoundError(f"{cal_path} not found — run calibrate_v2 first")
    rows = [json.loads(l) for l in open(cal_path)]

    report = run_evaluation(rows)
    out = EXP3_DIR / "evaluation_exp3.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[evaluate_exp3] wrote -> {out}")

    # quick summary to stdout
    print(f"\nP1  coverage={report['P1_always_answer']['coverage']:.3f}  "
          f"acc={report['P1_always_answer']['selective_accuracy']:.3f}  "
          f"comm={report['P1_always_answer']['commission_harm']:.4f}  "
          f"combined={report['P1_always_answer']['combined_harm']:.4f}")
    print(f"P5  coverage={report['P5_criticality']['coverage']:.3f}  "
          f"acc={report['P5_criticality']['selective_accuracy']:.3f}  "
          f"comm={report['P5_criticality']['commission_harm']:.4f}  "
          f"combined={report['P5_criticality']['combined_harm']:.4f}")
    print(f"P2(matched t={report['P2_matched_threshold']})  "
          f"coverage={report['P2_sweep'][P2_THRESHOLDS.index(report['P2_matched_threshold'])]['coverage']:.3f}")
    print(f"Bootstrap CI P2-P5 combined harm: {report['harm_delta_P2_minus_P5_bootstrap95']}")


if __name__ == "__main__":
    main()
