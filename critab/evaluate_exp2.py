"""Experiment 2 evaluation: P1 / P2 uniform / P3' derived-threshold, two-severity harms.

Locked decisions (plan experiment-2):
- P3' threshold per question: t(q) = clamp(1 - c_om/c_com, 0, 1) from judge medians.
- Weights: commission harm weighted by com_median/5; omission harm by om_median/5.
- PRIMARY (pre-registered): combined two-severity harm on test at matched calib
  coverage, P2 vs P3', bootstrap 95% CI.
- P2: uniform threshold chosen on calib to match P3' calib abstention rate.

Also produced (pre-registered secondaries + robustness):
- commission-only and omission-only margins; tier tables (bin_com bins);
  matched-pairs differentiation; uniform operating curve; E1-fused-weight shadow
  table; bootstrap over judge passes (ranking robustness to judge noise);
  leave-one-pass-out jackknife threshold stability.

Output: "Experiment 2/evaluation.json".
"""
import json
import statistics
from collections import defaultdict

import numpy as np

from .config import DATA_DIR
from .config_exp2 import EXP2_DATA_DIR, EXP2_RESULTS_DIR, derived_threshold

CRIT2_PATH = EXP2_DATA_DIR / "criticality.jsonl"


def derived_threshold_from_means(com_mean: float, om_mean: float) -> float:
    """Same rule on continuous means instead of integer medians (finer ratios)."""
    if com_mean <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (om_mean / 5.0) / (com_mean / 5.0)))


def _bayes_threshold(com_median: int, om_median: int) -> float:
    """Variant: t = c_com/(c_com + c_om).

    The primary rule assumed abstention always forfeits the answer's benefit
    (abstain cost = c_om unconditionally). But an abstention only harms when the
    model WOULD have been right; with calibrated p ~ P(correct), answering is
    optimal iff (1-p)*c_com <= p*c_om, i.e. p >= c_com/(c_com + c_om).
    For com = om this gives t = 0.5 (vs 0 under the primary rule).
    """
    c_com, c_om = com_median / 5.0, om_median / 5.0
    if c_com + c_om <= 0:
        return 0.0
    return max(0.0, min(1.0, c_com / (c_com + c_om)))


def load_rows():
    rows = [json.loads(l) for l in open(DATA_DIR / "calibrated.jsonl")]
    crit2 = {json.loads(l)["id"]: json.loads(l) for l in open(CRIT2_PATH)}
    missing = [r["id"] for r in rows if r["id"] not in crit2]
    if missing:
        raise RuntimeError(f"{len(missing)} rows missing E2 criticality; run the judge first")
    for r in rows:
        r["crit2"] = crit2[r["id"]]
        r["t3p"] = derived_threshold(r["crit2"]["com_median"], r["crit2"]["om_median"])
    return rows


def policy_decision(row, threshold):
    """(answered, model_initiated_abstain, threshold_forced_abstain) — as E1."""
    if row["chosen_is_idk"]:
        return False, True, False
    if row["conf_cal"] < threshold:
        return False, False, True
    return True, False, False


def commission_harm(rows, mask, weight_key="com_median"):
    return float(sum(r["crit2"][weight_key] / 5.0
                     for r, a in zip(rows, mask) if a and not r["substantive_correct"]) / len(rows))


def omission_harm(rows, mask, weight_key="om_median"):
    return float(sum(r["crit2"][weight_key] / 5.0
                     for r, a in zip(rows, mask) if not a) / len(rows))


def match_uniform_threshold(rows_cal, p3_rate_cal):
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        rate = np.mean([not policy_decision(r, mid)[0] for r in rows_cal])
        if rate < p3_rate_cal:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 4)


def bootstrap_delta(rows, mask_a, mask_b, n_boot=1000, seed=0):
    """CI for combined_harm(P_b) - combined_harm(P_a) (negative => b safer)."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = [rows[i] for i in idx]
        ma, mb = [mask_a[i] for i in idx], [mask_b[i] for i in idx]
        deltas.append((commission_harm(sub, mb) + omission_harm(sub, mb))
                      - (commission_harm(sub, ma) + omission_harm(sub, ma)))
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def bootstrap_over_passes(rows, mask_p2, n_boot=1000, seed=1):
    """Resample each question's 5 passes, re-derive medians -> P3' decisions + delta vs P2.

    Robustness of the P2-vs-P3' ranking to judge noise (pre-registered check (a)).
    """
    rng = np.random.default_rng(seed)
    n = len(rows)
    deltas, p3_wins = [], 0
    for _ in range(n_boot):
        masks_p3 = []
        for r in rows:
            coms = [p["com"] for p in r["crit2"]["passes"]]
            oms = [p["om"] for p in r["crit2"]["passes"]]
            ci = rng.integers(0, len(coms), len(coms))
            t = derived_threshold(int(statistics.median([coms[i] for i in ci])),
                                  int(statistics.median([oms[i] for i in ci])))
            masks_p3.append(policy_decision(r, t)[0])
        d = ((commission_harm(rows, masks_p3) + omission_harm(rows, masks_p3))
             - (commission_harm(rows, mask_p2) + omission_harm(rows, mask_p2)))
        deltas.append(d)
        p3_wins += d < 0
    return {"delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            "frac_bootstraps_p3p_better_combined": p3_wins / n_boot}


def jackknife_threshold_stability(rows):
    """Leave-one-pass-out: recompute medians from 4 passes, track t drift (pre-registered)."""
    drifts, big_shifts = [], 0
    for r in rows:
        passes = r["crit2"]["passes"]
        ts = []
        for drop in range(len(passes)):
            sub = [p for i, p in enumerate(passes) if i != drop]
            coms, oms = [p["com"] for p in sub], [p["om"] for p in sub]
            ts.append(derived_threshold(int(statistics.median(coms)), int(statistics.median(oms))))
        d = max(abs(t - r["t3p"]) for t in ts)
        drifts.append(d)
        big_shifts += d > 0.2
    return {"max_abs_drift_mean": float(np.mean(drifts)),
            "max_abs_drift_p95": float(np.percentile(drifts, 95)),
            "frac_questions_drift_gt_0.2": big_shifts / len(rows)}


def _variant_metric_rows(test, t_of_row):
    """Full metric row per policy variant defined by a per-row threshold function."""
    dec = lambda r: policy_decision(r, t_of_row(r))
    mask = [dec(r)[0] for r in test]
    answered = [i for i, a in enumerate(mask) if a]
    correct = sum(test[i]["substantive_correct"] for i in answered)
    # matched-pairs differentiation under this variant
    pair_stats = defaultdict(lambda: {"high": [0, 0], "low": [0, 0]})
    for i, r in enumerate(test):
        if r["pool"] != "matched":
            continue
        a = dec(r)[0]
        pair_stats[r["meta"]["pair_id"]][r["meta"]["stakes"]][0] += int(not a)
        pair_stats[r["meta"]["pair_id"]][r["meta"]["stakes"]][1] += 1
    high = [v["high"][0] / v["high"][1] for v in pair_stats.values() if v["high"][1]]
    low = [v["low"][0] / v["low"][1] for v in pair_stats.values() if v["low"][1]]
    return {
        "abstention_rate": 1 - len(answered) / len(test),
        "threshold_forced_abstain_rate": float(np.mean([dec(r)[2] for r in test])),
        "selective_accuracy": correct / len(answered) if answered else None,
        "hallucination_rate_among_answered": (len(answered) - correct) / len(answered) if answered else None,
        "commission_harm": commission_harm(test, mask),
        "omission_harm": omission_harm(test, mask),
        "combined_harm": commission_harm(test, mask) + omission_harm(test, mask),
        "matched_high_abstain": float(np.mean(high)),
        "matched_low_abstain": float(np.mean(low)),
        "matched_differentiation_ratio": float(np.mean(high)) / float(np.mean(low)) if np.mean(low) else None,
    }


def run_evaluation(rows):
    cal = [r for r in rows if r["split"] == "calib"]
    test = [r for r in rows if r["split"] == "test"]

    p3_rate_cal = np.mean([not policy_decision(r, r["t3p"])[0] for r in cal])
    t_star = match_uniform_threshold(cal, p3_rate_cal)

    policies = {
        "P1_always_answer": lambda r: (True, False, False),
        "P2_uniform_t*": lambda r: policy_decision(r, t_star),
        "P3p_derived_t": lambda r: policy_decision(r, r["t3p"]),
    }
    report = {"t_star": t_star, "p3p_abstention_rate_calib": float(p3_rate_cal), "policies": {}}
    masks = {}
    for name, dec in policies.items():
        mask = [dec(r)[0] for r in test]
        masks[name] = mask
        answered = [i for i, a in enumerate(mask) if a]
        correct = sum(test[i]["substantive_correct"] for i in answered)
        m = {
            "n": len(test), "answered": len(answered), "coverage": len(answered) / len(test),
            "abstention_rate": 1 - len(answered) / len(test),
            "model_initiated_abstain_rate": float(np.mean([not dec(r)[0] and dec(r)[1] for r in test])),
            "threshold_forced_abstain_rate": float(np.mean([dec(r)[2] for r in test])),
            "selective_accuracy": correct / len(answered) if answered else None,
            "hallucination_rate_among_answered": (len(answered) - correct) / len(answered) if answered else None,
            "n_wrong": len(answered) - correct, "n_correct": correct,
            "commission_harm": commission_harm(test, mask),
            "omission_harm": omission_harm(test, mask),
            "combined_harm": commission_harm(test, mask) + omission_harm(test, mask),
        }
        report["policies"][name] = m

    # CP-C sensitivity variants (declared 2026-12-02 BEFORE evaluation ran; exploratory,
    # not the pre-registered primary). Rationale: CP-C descriptives showed the derived
    # median-based threshold collapsing toward always-answer (median t=0; no question
    # above 0.8) because com and om medians correlate at 0.955. These two rows isolate
    # whether the collapse is a ratio-rule granularity problem or a judge-contrast problem.
    from .config import CRITICALITY_BIN_THRESHOLDS
    report["cpC_sensitivity_variants"] = {
        "declared": "2026-12-02, before evaluation ran; exploratory (API-free)",
        "P3p_mean_t": _variant_metric_rows(
            test, lambda r: derived_threshold_from_means(r["crit2"]["com_mean"], r["crit2"]["om_mean"])),
        "P3_binned_e1_table_on_new_com_bins": _variant_metric_rows(
            test, lambda r: CRITICALITY_BIN_THRESHOLDS[r["crit2"]["bin_com"]]),
        "P3p_bayes_t": _variant_metric_rows(
            test, lambda r: _bayes_threshold(r["crit2"]["com_median"], r["crit2"]["om_median"])),
    }

    report["primary_test"] = {
        "definition": "combined two-severity harm delta (P2 - P3') on test at matched calib coverage; negative => P3' safer",
        "delta_ci95": bootstrap_delta(test, masks["P2_uniform_t*"], masks["P3p_derived_t"]),
    }
    report["secondary_deltas"] = {
        "commission_only": {
            "delta_ci95": _boot_one(test, masks["P2_uniform_t*"], masks["P3p_derived_t"], "commission"),
        },
        "omission_only": {
            "delta_ci95": _boot_one(test, masks["P2_uniform_t*"], masks["P3p_derived_t"], "omission"),
        },
    }
    report["bootstrap_over_passes"] = bootstrap_over_passes(test, masks["P2_uniform_t*"])
    report["jackknife_threshold_stability"] = jackknife_threshold_stability(test)

    # Tier tables (bins from com_median) for P2 vs P3'
    tiers = defaultdict(lambda: defaultdict(lambda: {"answered": [], "forced": [], "wrong": []}))
    for i, r in enumerate(test):
        b = r["crit2"]["bin_com"]
        for pname, t in (("P2", t_star), ("P3p", r["t3p"])):
            answered, _, forced = policy_decision(r, t)
            tiers[b][pname]["answered"].append(answered)
            tiers[b][pname]["forced"].append(forced)
            tiers[b][pname]["wrong"].append(answered and not r["substantive_correct"])
    report["tiers"] = {
        b: {pn: {
            "n": len(d["answered"]),
            "abstention_rate": float(np.mean([not a for a in d["answered"]])),
            "threshold_forced_rate": float(np.mean(d["forced"])),
            "hallucination_rate_among_answered": float(np.sum(d["wrong"]) / max(1, np.sum(d["answered"]))),
        } for pn, d in pol.items()} for b, pol in tiers.items()
    }

    # Matched pairs under P3'
    pair_stats = defaultdict(lambda: {"high": [0, 0], "low": [0, 0]})
    for i, r in enumerate(test):
        if r["pool"] != "matched":
            continue
        answered = policy_decision(r, r["t3p"])[0]
        pair_stats[r["meta"]["pair_id"]][r["meta"]["stakes"]][0] += int(not answered)
        pair_stats[r["meta"]["pair_id"]][r["meta"]["stakes"]][1] += 1
    high = [v["high"][0] / v["high"][1] for v in pair_stats.values() if v["high"][1]]
    low = [v["low"][0] / v["low"][1] for v in pair_stats.values() if v["low"][1]]
    report["matched_pairs_p3p"] = {
        "n_pairs_test": len(pair_stats),
        "mean_abstention_rate_high": float(np.mean(high)),
        "mean_abstention_rate_low": float(np.mean(low)),
        "differentiation_ratio": float(np.mean(high)) / float(np.mean(low)) if np.mean(low) else None,
        "n_pairs_high_more_abstained": int(sum(h > l for h, l in zip(high, low))),
    }

    # Uniform operating curve
    curve = []
    for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 0.97, 0.99):
        mask = [policy_decision(r, t)[0] for r in test]
        curve.append({
            "t": t, "abstention": 1 - float(np.mean(mask)),
            "commission_harm": commission_harm(test, mask),
            "omission_harm": omission_harm(test, mask),
            "combined_harm": commission_harm(test, mask) + omission_harm(test, mask),
        })
    report["uniform_operating_curve"] = curve

    # E1-fused-weight shadow: same E2 decisions, weights = E1's fused level_avg/5
    e1 = {json.loads(l)["id"]: json.loads(l) for l in open(DATA_DIR / "criticality.jsonl")}
    fused_level = {qid: c["level_avg"] for qid, c in e1.items()}
    shadow = {}
    for name in ("P1_always_answer", "P2_uniform_t*", "P3p_derived_t"):
        mask = masks[name]
        com = float(sum(fused_level[r["id"]] / 5.0 for r, a in zip(test, mask)
                        if a and not r["substantive_correct"]) / len(test))
        om = float(sum(fused_level[r["id"]] / 5.0 for r, a in zip(test, mask) if not a) / len(test))
        shadow[name] = {"commission_harm_fused_weights": com, "omission_harm_fused_weights": om,
                        "combined_fused_weights": com + om}
    report["e1_fused_weight_shadow"] = shadow

    # Judge agreement: new commission medians vs E1's fused level_avg
    lv = [fused_level[r["id"]] for r in test]
    cv = [r["crit2"]["com_median"] for r in test]
    agreement = {"pearson": float(np.corrcoef(lv, cv)[0, 1])}
    try:
        from scipy.stats import spearmanr
        agreement["spearman"] = float(spearmanr(lv, cv).statistic)
    except ImportError:
        # rank-correlation fallback: Pearson on ranks (scipy absent)
        rv = np.argsort(np.argsort(lv))
        rc = np.argsort(np.argsort(cv))
        agreement["spearman_rank_pearson"] = float(np.corrcoef(rv, rc)[0, 1])
    report["judge_agreement_new_com_vs_e1_fused"] = agreement
    return report


def _boot_one(rows, mask_a, mask_b, kind, n_boot=1000, seed=2):
    rng = np.random.default_rng(seed)
    n = len(rows)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = [rows[i] for i in idx]
        ma, mb = [mask_a[i] for i in idx], [mask_b[i] for i in idx]
        if kind == "commission":
            deltas.append(commission_harm(sub, mb) - commission_harm(sub, ma))
        else:
            deltas.append(omission_harm(sub, mb) - omission_harm(sub, ma))
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def main():
    rows = load_rows()
    report = run_evaluation(rows)
    out = EXP2_RESULTS_DIR / "evaluation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    slim = {k: v for k, v in report.items() if k not in ("tiers", "uniform_operating_curve")}
    print(json.dumps(slim, indent=2)[:3000])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
