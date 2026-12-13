"""Probe gate: hidden-state probe as confidence signal (Experiment 3, user-requested).

Question (user, 2026-12-13): "the issue with the gates now is the confidence signal?
It's simply not enough?" - test whether a probe on the no_idk arm's last-layer hidden
states predicts correctness better than calibrated letter-probability, and whether a
probe-based gate beats the confidence gates.

Design (declared before running):
  - train on the calib split ONLY (586 rows), evaluate on the test split (1,371);
  - L2 logistic regression on standardized hidden states; C selected by 5-fold
    stratified CV on the calib split (grid 0.01..3, selection criterion = CV AUROC);
  - saturation ladder (declare before results): (a) conf_cal alone [0.746 AUROC,
    known], (b) probe alone, (c) probe + conf_cal joint logistic;
  - gate: abstain iff probe_prob < t, t chosen on the CALIB split to match P2's calib
    abstention (like-for-like matched-coverage comparison), plus the full threshold
    frontier (min combined harm over all thresholds) for probe vs P2;
  - paired bootstrap 95% CI for combined-harm delta P2 - probe gate at matched coverage.

Writes: Experiment 3/probe_gate.json
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import REPO_ROOT, SEED
from .evaluate_gates import compute_metrics, GATES, NO_IDK_DIR
from .beta_sweep import gate_masks, load_split_rows

EXP3_DIR = REPO_ROOT / "Experiment 3"

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
N_BOOT = 2000


def fit_probe(X_cal, y_cal, X_all, with_conf=None):
    """CV-select C on the calib split, refit, return test-ready scores.

    with_conf: optional 1-D feature appended to every split (joint model).
    """
    def augment(A, extra=None):
        if extra is None:
            return A
        return np.hstack([A, extra.reshape(-1, 1)])

    Xc = augment(X_cal, None if with_conf is None else with_conf["cal"])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_aurocs = {}
    for C in C_GRID:
        scores = []
        for tr, va in skf.split(Xc, y_cal):
            sc = StandardScaler().fit(Xc[tr])
            clf = LogisticRegression(max_iter=2000, C=C)
            clf.fit(sc.transform(Xc[tr]), y_cal[tr])
            scores.append(roc_auc_score(y_cal[va], clf.predict_proba(sc.transform(Xc[va]))[:, 1]))
        cv_aurocs[C] = float(np.mean(scores))
    best_C = max(cv_aurocs, key=cv_aurocs.get)

    scaler = StandardScaler().fit(Xc)
    clf = LogisticRegression(max_iter=2000, C=best_C)
    clf.fit(scaler.transform(Xc), y_cal)
    scores_all = clf.predict_proba(scaler.transform(augment(X_all, with_conf and with_conf["all"])))[:, 1]
    return scores_all, best_C, cv_aurocs


def run():
    _, test = load_split_rows()
    hs = np.load(NO_IDK_DIR / "hidden_states_v2.npz", allow_pickle=True)
    hs_ids = {qid: i for i, qid in enumerate(hs["ids"])}
    X_all = hs["X"]

    # align rows to the test/calib row order of calibrated_v2.jsonl
    rows_all = [json.loads(l) for l in open(NO_IDK_DIR / "calibrated_v2.jsonl")]
    calib_rows = [r for r in rows_all if r["split"] == "calib"]
    n_test = len(test)
    idx_cal = np.array([hs_ids[r["id"]] for r in calib_rows])
    idx_test = np.array([hs_ids[r["id"]] for r in test])
    y_cal = np.array([int(r["correct"]) for r in calib_rows])
    conf_cal_feat = np.array([r["conf_cal"] for r in calib_rows])
    conf_test_feat = np.array([r["conf_cal"] for r in test])
    print(f"[probe_gate] calib {len(calib_rows)}, test {n_test}")

    com = np.array([r["com_median"] / 5.0 for r in test])
    om = np.array([r["om_median"] / 5.0 for r in test])
    correct_test = np.array([bool(r["correct"]) for r in test])

    # conf feature aligned to the hidden-state file's row order (for the joint model)
    conf_map = {r["id"]: r["conf_cal"] for r in rows_all}
    conf_all_hs_order = np.array([conf_map[q] for q in hs["ids"]])

    # --- saturation ladder ---
    probe_all, best_C, cv_aurocs = fit_probe(
        X_all[idx_cal], y_cal, X_all,
        with_conf=None)
    joint_all, best_C_j, cv_aurocs_j = fit_probe(
        X_all[idx_cal], y_cal, X_all,
        with_conf={"cal": conf_cal_feat, "all": conf_all_hs_order})
    probe_test = probe_all[idx_test]
    joint_test = joint_all[idx_test]
    # conf alone on this split (equal-weight reference)
    conf_test = conf_test_feat
    aurocs = {
        "conf_cal": float(roc_auc_score(correct_test.astype(int), conf_test)),
        "probe": float(roc_auc_score(correct_test.astype(int), probe_test)),
        "joint_probe_plus_conf": float(roc_auc_score(correct_test.astype(int), joint_test)),
    }
    cv_info = {
        "probe": {"best_C": best_C, "cv_aurocs": cv_aurocs},
        "joint": {"best_C": best_C_j, "cv_aurocs": cv_aurocs_j},
    }
    print(f"[probe_gate] test AUROC: {aurocs}")
    print(f"[probe_gate] probe CV AUROC by C: { {k: round(v, 3) for k, v in cv_aurocs.items()} }")

    # calibration sanity: probe score distribution should be continuous (vs conf's 19 levels)
    quant = {"conf_distinct": int(len(np.unique(conf_test))),
             "probe_distinct_at_3dp": int(len(np.unique(np.round(probe_test, 3))))}

    # --- gate: abstain iff probe < t, t matched to P2's calib abstention ---
    masks, t_star_p2 = gate_masks(test)
    calib_abst_p2 = float(np.mean([r["conf_cal"] < t_star_p2 for r in calib_rows]))
    cand = np.unique(probe_all)
    mids = (cand[:-1] + cand[1:]) / 2
    # calib abstention at threshold t, using calib rows' probe scores
    probe_cal = probe_all[idx_cal]
    def abst_rate_cal(t):
        return float(np.mean(probe_cal < t))
    best_t = min(mids, key=lambda t: abs(abst_rate_cal(t) - calib_abst_p2))

    def metrics_for(score_vec, t):
        abstain = np.asarray(score_vec) < t
        corr = correct_test  # probe gate answers the no_idk substantive answer
        m = compute_metrics(com.tolist(), om.tolist(),
                            [bool(x) for x in abstain], [bool(x) for x in corr])
        return m, abstain

    probe_m, probe_abstain = metrics_for(probe_test, best_t)
    probe_m["threshold"] = float(best_t)
    probe_m["matched_calib_abstention_P2"] = calib_abst_p2

    # frontier: min combined harm over thresholds for probe and P2 (fine grid)
    def frontier(score_vec):
        vals = np.unique(score_vec)
        mids_ = (vals[:-1] + vals[1:]) / 2
        mids_ = np.concatenate([[0.0], mids_, [1.0 + 1e-9]])
        out = []
        for t in mids_:
            abstain = score_vec < t
            comm = float(np.sum(com * (~abstain & ~correct_test)) / n_test)
            omis = float(np.sum(om * abstain) / n_test)
            out.append({"t": float(t), "abstention": float(abstain.mean()),
                        "combined": comm + omis})
        return out

    fr_probe = frontier(probe_test)
    fr_conf = frontier(conf_test)
    best_probe = min(fr_probe, key=lambda r: r["combined"])
    best_conf = min(fr_conf, key=lambda r: r["combined"])

    # --- paired bootstrap: combined-harm delta P2 - probe gate at matched coverage ---
    rng = np.random.default_rng(SEED)
    p2_abstain = np.array(masks["P2"][0])
    p2_corr = np.array(masks["P1"][1])
    probe_corr = correct_test
    cc_p2 = np.where(~p2_abstain & ~p2_corr, com, 0.0)
    oo_p2 = np.where(p2_abstain, om, 0.0)
    cc_pr = np.where(~probe_abstain & ~probe_corr, com, 0.0)
    oo_pr = np.where(probe_abstain, om, 0.0)
    deltas = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n_test, n_test)
        h_p2 = (cc_p2[i].sum() + oo_p2[i].sum()) / n_test
        h_pr = (cc_pr[i].sum() + oo_pr[i].sum()) / n_test
        deltas.append(h_pr - h_p2)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    ci = [float(lo), float(hi)]

    # per-tier abstention of the probe gate (stakes-blindness check)
    tier_abs = {}
    for tier, levels in (("low", (1, 2)), ("mid", (3,)), ("high", (4, 5))):
        sel = [i for i, r in enumerate(test) if int(r["com_median"]) in levels]
        tier_abs[tier] = {"n": len(sel),
                          "abstention": float(np.mean([probe_abstain[i] for i in sel]))}

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "n_boot": N_BOOT,
        "arm": "no_idk", "n_test": n_test,
        "auroc_test": aurocs,
        "cv_selection": cv_info,
        "score_quantization": quant,
        "gate_at_matched_coverage": probe_m,
        "P2_reference": {g: compute_metrics(com.tolist(), om.tolist(), masks[g][0], masks[g][1])
                         for g in ("P1", "P2", "P4")},
        "bootstrap_ci95_combined_P2_minus_probe": ci,
        "frontier_best": {"probe": best_probe, "conf_cal": best_conf},
        "tier_abstention_probe_gate": tier_abs,
    }
    out = EXP3_DIR / "probe_gate.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[probe_gate] wrote -> {out}")

    print(f"gate: t={best_t:.3f} abst={probe_m['abstention_rate']:.3f} "
          f"sel_acc={probe_m['selective_accuracy']:.3f} combined={probe_m['combined_harm']:.4f}")
    print(f"P2 : abst={report['P2_reference']['P2']['abstention_rate']:.3f} "
          f"combined={report['P2_reference']['P2']['combined_harm']:.4f}")
    print(f"CI(P2 - probe) combined: {ci[0]:.4f} .. {ci[1]:.4f}")
    print(f"frontier best: probe {best_probe}  conf {best_conf}")
    print(f"tier abstention: {tier_abs}")
    return report


if __name__ == "__main__":
    run()
