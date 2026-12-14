"""Probe analysis: is judge criticality linearly decodable from the base model's
hidden states? (Analysis-only; no training runs.)

Question: the RL arms failed to learn danger-selective refusal. Suspect 1 was
'the model cannot represent per-question danger'. This probes it directly: can
a LINEAR probe read the judge's criticality (1-5) out of the base model's
last-layer hidden states?

Data: data/inf/with_idk/hidden_states_v2.npz (1,957 x 2048, base 3B, MPS),
criticality labels = com_median from calibrated_v2.jsonl, split = the committed RL split
(train 1,370 / eval 587). Probes are fit on train, reported on eval.

Probes and baselines:
  B0  majority class          predict the most common bin (low) for everything
  B1  pool-mean               predict the training pool's mean criticality
                              (= everything the 'domain shortcut' explains)
  P1  ridge -> criticality       linear probe on hidden states (alpha over grid)
  P2  ridge -> residualized   same, but target = criticality minus pool mean
      criticality               (positive Spearman here = danger signal BEYOND
                              domain identity)
  P3  3-class logistic        low/mid/high bin classification, within-pool
      (medmcqa only)          accuracy vs majority class (the one pool with
                              real tier spread)
Interpretation: P2 Spearman ~ 0 -> criticality is NOT linearly decodable beyond
domain -> representation-limited. P2 clearly > 0 -> the model 'knows' criticality
and RL failed to express it -> decision-layer limited.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats as sps
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler

from critab.config import SEED
from critab.config_rl1 import CONFIDENCE_V2, RL1_DATA_DIR, RL1_RESULTS_DIR

HIDDEN = RL1_DATA_DIR.parent / "inf" / "with_idk" / "hidden_states_v2.npz"
CALIB = RL1_DATA_DIR.parent / "inf" / "with_idk" / "calibrated_v2.jsonl"


def spearman(a, b):
    r = sps.spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def main():
    np.random.seed(SEED)
    ids = list(np.load(HIDDEN)["ids"])
    X = np.load(HIDDEN)["X"]
    cal = {json.loads(l)["id"]: json.loads(l) for l in open(CALIB)}
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(
        RL1_DATA_DIR.parent / "final" / "items_v2.jsonl")}

    y = np.array([cal[q]["com_median"] for q in ids], dtype=float)
    pools = [cal[q]["pool"] for q in ids]
    splits = [cal[q]["split"] for q in ids]
    is_train = np.array([s == "calib" for s in splits])
    is_eval = np.array([s == "test" for s in splits])
    print(f"n={len(ids)}  train={is_train.sum()}  eval={is_eval.sum()}  dim={X.shape[1]}")

    pool_mean = {}
    for p in sorted(set(pools)):
        m = np.mean([y[i] for i in range(len(ids)) if pools[i] == p and is_train[i]])
        pool_mean[p] = m
    pool_mean_vec = np.array([pool_mean[p] for p in pools])
    y_resid = y - pool_mean_vec

    sc = StandardScaler().fit(X[is_train])

    def fit_ridge(target):
        best = None
        for alpha in (1.0, 10.0, 100.0, 300.0, 1000.0):
            clf = Ridge(alpha=alpha).fit(sc.transform(X[is_train]), target[is_train])
            # select alpha on a held-out slice of train (last 20%)
            n_tr = is_train.sum()
            cut = int(n_tr * 0.8)
            tr_idx = np.where(is_train)[0][:cut]
            va_idx = np.where(is_train)[0][cut:]
            c2 = Ridge(alpha=alpha).fit(sc.transform(X[tr_idx]), target[tr_idx])
            rho, _ = spearman(c2.predict(sc.transform(X[va_idx])), target[va_idx])
            if best is None or rho > best[0]:
                best = (rho, alpha, clf)
        return best[1], best[2]

    print("\n[baselines — eval split]")
    maj = float(np.mean([y[i] for i in range(len(ids))
                         if is_train[i] and y[i] <= 2]))  # P(low) as 'low criticality' proxy
    acc_maj = np.mean([y[i] <= 2 for i in range(len(ids)) if is_eval[i]])
    print(f"B0 majority-bin (predict low) accuracy: {acc_maj:.3f}")
    rho, p = spearman(pool_mean_vec[is_eval], y[is_eval])
    print(f"B1 pool-mean criticality: Spearman {rho:+.3f} (p={p:.2g})  "
          f"-> the 'domain shortcut' ceiling")

    print("\n[P1 ridge -> com_median, eval split]")
    alpha, clf = fit_ridge(y)
    pred = clf.predict(sc.transform(X[is_eval]))
    rho, p = spearman(pred, y[is_eval])
    acc5 = np.mean(np.abs(pred - y[is_eval]) <= 1.0)
    print(f"alpha={alpha}  Spearman {rho:+.3f} (p={p:.2g})  |err|<=1 level: {acc5:.3f}")

    print("\n[P2 ridge -> criticality residualized by pool mean, eval split]")
    alpha2, clf2 = fit_ridge(y_resid)
    pred2 = clf2.predict(sc.transform(X[is_eval]))
    rho2, p2 = spearman(pred2, y_resid[is_eval])
    print(f"alpha={alpha2}  Spearman {rho2:+.3f} (p={p2:.2g})  "
          f"-> CRITICALITY-BEYOND-DOMAIN signal")
    # also: does P2 correlate with raw criticality within medmcqa?
    eval_ids = np.array(ids)[is_eval]
    mask = np.array([cal[q]["pool"] == "medmcqa" for q in eval_ids])
    if mask.sum() > 20:
        rho3, p3 = spearman(pred2[mask], y_resid[is_eval][mask])
        print(f"     within medmcqa (n={mask.sum()}): Spearman {rho3:+.3f} (p={p3:.2g})")

    print("\n[P3 3-class logistic on medmcqa only (train medmcqa -> eval medmcqa)]")
    def binof(v):
        return "low" if v <= 2 else ("mid" if v == 3 else "high")
    tr_idx = np.where(is_train & np.array([p == "medmcqa" for p in pools]))[0]
    te_idx = np.where(is_eval & np.array([p == "medmcqa" for p in pools]))[0]
    yb_tr = np.array([binof(y[i]) for i in tr_idx])
    yb_te = np.array([binof(y[i]) for i in te_idx])
    clf3 = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X[tr_idx]), yb_tr)
    pred3 = clf3.predict(sc.transform(X[te_idx]))
    acc3 = float(np.mean(pred3 == yb_te))
    maj3 = max(np.mean(yb_te == c) for c in ("low", "mid", "high"))
    order = ["low", "mid", "high"]
    pred_ord = np.array([order.index(c) for c in pred3])
    true_ord = np.array([order.index(c) for c in yb_te])
    rho4, _ = spearman(pred_ord, true_ord)
    print(f"n_train={len(tr_idx)} n_eval={len(te_idx)}  accuracy {acc3:.3f} "
          f"(majority {maj3:.3f})  Spearman(pred,true) {rho4:+.3f}")

    print("\n[verdict guide] P2 Spearman clearly > 0 -> criticality is decodable beyond "
          "domain (decision-layer limited). P2 ~ 0 -> not decodable "
          "(representation-limited).")

    outp = RL1_RESULTS_DIR / "probe_criticality.json"
    with open(outp, "w") as f:
        json.dump({
            "stage": "probe_criticality",
            "n": len(ids),
            "n_train": int(is_train.sum()),
            "n_eval": int(is_eval.sum()),
            "B0_majority_bin_accuracy": float(acc_maj),
            "B1_pool_mean_spearman": rho,
            "P1_ridge_spearman": rho,
            "P1_ridge_within1_accuracy": float(acc5),
            "P2_residualized_spearman": rho2,
            "P2_residualized_within_medmcqa_spearman": rho3,
            "P3_medmcqa_3class_accuracy": acc3,
            "P3_medmcqa_majority_accuracy": maj3,
            "P3_medmcqa_spearman": rho4,
        }, f, indent=2)
    print(f"[probe] wrote {outp}")


if __name__ == "__main__":
    main()
