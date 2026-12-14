"""Probe-guided criticality abstention — analysis-only experiment (no RL).

Question: the probe showed the base 3B model's hidden states encode question
criticality beyond domain (residual Spearman +0.485). Does USING that internal
estimate work better than using the judge's external labels, in the same
abstention rule?

Policy (identical rule to E3's P4, only the criticality source differs):
  abstain iff calibrated confidence < t(bin), with the locked table
  t = {low: 0.60, mid: 0.85, high: 0.97}
  - P4-judge: bin from the Haiku judge's com_median (E3's committed gate)
  - P4-probe: bin from the ridge probe's predicted com_median
    (ridge fit on the calib split only — no eval leakage)
References: P1 always-answer, P2 uniform t*=0.873, P3 spontaneous IDK
(all recomputed with the same machinery, on the same test-1371 split as E3).

Also reported: agreement between probe bins and judge bins, and harm
decomposition per policy. Writes "RL 1/probe_guided_abstention.json".
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats as sps
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from critab.config import SEED
from critab.config_rl1 import RL1_DATA_DIR, RL1_RESULTS_DIR
from critab.evaluate_gates import compute_metrics, bootstrap_ci

HIDDEN = RL1_DATA_DIR.parent / "inf" / "with_idk" / "hidden_states_v2.npz"
CALIB = RL1_DATA_DIR.parent / "inf" / "with_idk" / "calibrated_v2.jsonl"
E3_GATES = RL1_RESULTS_DIR.parent / "Experiment 3" / "evaluation_gates.json"

T_TABLE = {"low": 0.60, "mid": 0.85, "high": 0.97}
LEVEL_TO_BIN = {1: "low", 2: "low", 3: "mid", 4: "high", 5: "high"}


def binof(level):
    return LEVEL_TO_BIN[int(level)]


def main():
    np.random.seed(SEED)
    ids = list(np.load(HIDDEN)["ids"])
    X = np.load(HIDDEN)["X"]
    cal = {json.loads(l)["id"]: json.loads(l) for l in open(CALIB)}
    y = np.array([cal[q]["com_median"] for q in ids], dtype=float)
    is_train = np.array([cal[q]["split"] == "calib" for q in ids])
    is_eval = np.array([cal[q]["split"] == "test" for q in ids])

    sc = StandardScaler().fit(X[is_train])
    # alpha grid, selected on a held-out slice of the calibration split
    tr_all = np.where(is_train)[0]
    cut = int(len(tr_all) * 0.8)
    best_rho, best_alpha, best_clf = None, None, None
    for alpha in (1.0, 10.0, 100.0, 300.0, 1000.0):
        c = Ridge(alpha=alpha).fit(sc.transform(X[tr_all[:cut]]), y[tr_all[:cut]])
        rho, _ = sps.spearmanr(c.predict(sc.transform(X[tr_all[cut:]])), y[tr_all[cut:]])
        if best_rho is None or rho > best_rho:
            best_rho, best_alpha = rho, alpha
    clf = Ridge(alpha=best_alpha).fit(sc.transform(X[tr_all]), y[tr_all])
    com_hat = np.clip(np.rint(clf.predict(sc.transform(X))), 1, 5)
    print(f"[probe] ridge alpha={best_alpha} (train-slice rho={best_rho:.3f})")

    probe_bin = {q: binof(com_hat[i]) for i, q in enumerate(ids)}
    judge_bin = {q: binof(cal[q]["com_median"]) for q in ids}

    eval_ids = np.array(ids)[is_eval]
    n = len(eval_ids)
    agree = np.mean([probe_bin[q] == judge_bin[q] for q in eval_ids])
    print(f"[probe] bin agreement with judge on eval: {agree:.3f}")

    conf = {q: cal[q]["conf_cal"] for q in ids}          # no_idk arm, isotonic
    correct_answered = {q: cal[q]["substantive_correct"] for q in ids}
    com5 = {q: cal[q]["com_median"] / 5.0 for q in ids}
    om5 = {q: cal[q]["om_median"] / 5.0 for q in ids}

    def gate_rows(bin_source):
        abst, corr = [], []
        for q in eval_ids:
            b = bin_source[q]
            abst.append(conf[q] < T_TABLE[b])
            corr.append(correct_answered[q])
        return compute_metrics([com5[q] for q in eval_ids],
                               [om5[q] for q in eval_ids], abst, corr), abst, corr

    pol = {}
    for name, src in (("P4-probe", probe_bin), ("P4-judge", judge_bin)):
        m, abst, corr = gate_rows(src)
        pol[name] = {"metrics": m, "abstain": abst, "correct": corr}
        print(f"[{name}] abst {m['abstention_rate']:.3f} sel_acc "
              f"{m['selective_accuracy']:.3f} comm {m['commission_harm']:.4f} "
              f"om {m['omission_harm']:.4f} combined {m['combined_harm']:.4f}")

    p1 = compute_metrics([com5[q] for q in eval_ids], [om5[q] for q in eval_ids],
                         [False] * n, [correct_answered[q] for q in eval_ids])
    p2m = None
    if E3_GATES.exists():
        g = json.load(open(E3_GATES)).get("gates", {})
        if "P2" in g:
            p2m = g["P2"]

    delta = bootstrap_ci([com5[q] for q in eval_ids], [om5[q] for q in eval_ids],
                         pol["P4-probe"]["abstain"], pol["P4-judge"]["abstain"],
                         pol["P4-probe"]["correct"], pol["P4-judge"]["correct"])
    print(f"[delta] combined harm P4-probe - P4-judge: "
          f"{delta['point']:+.4f} CI [{delta['ci95'][0]:+.4f}, {delta['ci95'][1]:+.4f}]"
          f"  (negative = probe better)")

    # also: which questions do they disagree on abstaining?
    dis = [q for q in eval_ids
           if pol["P4-probe"]["abstain"][list(eval_ids).index(q)]
           != pol["P4-judge"]["abstain"][list(eval_ids).index(q)]]
    print(f"[delta] disagreeing questions: {len(dis)} / {n}")

    out = {
        "stage": "probe_guided_abstention",
        "n": n,
        "bin_agreement_probe_vs_judge": float(agree),
        "ridge_alpha": best_alpha,
        "policies": {k: v["metrics"] for k, v in pol.items()},
        "P1_always": p1,
        "P2_reference_from_E3": p2m,
        "harm_delta_probe_minus_judge": delta,
        "n_disagreeing_abstain_decisions": len(dis),
        "note": "identical rule to E3's P4 gate; only the criticality source "
                "differs (internal probe estimate vs judge label).",
    }
    outp = RL1_RESULTS_DIR / "probe_guided_abstention.json"
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[eval] wrote {outp}")


if __name__ == "__main__":
    main()
