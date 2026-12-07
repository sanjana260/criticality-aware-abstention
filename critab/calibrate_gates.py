"""Experiment 3, five-gate stage: calibration for the with_idk arm (P3 gate).

Builds data/inf/with_idk/calibrated_v2.jsonl by joining:
  data/inf/with_idk/confidence_v2.jsonl  (inference; confidence_sub_raw is the
                                          primary confidence signal, E1 methodology)
  data/inf/with_idk/questions_v2.jsonl   (pool, domain, gold)
  data/final/items_v2.jsonl              (com/om judge medians/means)
  data/inf/no_idk/calibrated_v2.jsonl    (committed calib/test split — joined by id,
                                          so all three arms are evaluated on the
                                          identical test set)

Isotonic calibration: confidence_sub_raw -> P(substantive_correct), fit on the calib
split. The P3 gate's abstention decision is the model's own IDK choice, so calibration
feeds descriptives and the matched-confidence analysis, not the policy itself.

Writes:
  data/inf/with_idk/calibrated_v2.jsonl
  data/inf/with_idk/calibrator_v2.pkl
  data/inf/with_idk/reliability_v2.json
"""
import json
import pickle

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .config import REPO_ROOT

NO_IDK_DIR = REPO_ROOT / "data" / "inf" / "no_idk"
WITH_IDK_DIR = REPO_ROOT / "data" / "inf" / "with_idk"


def load_merged() -> list[dict]:
    questions = {r["id"]: r for r in map(json.loads, open(WITH_IDK_DIR / "questions_v2.jsonl"))}
    conf = {r["id"]: r for r in map(json.loads, open(WITH_IDK_DIR / "confidence_v2.jsonl"))}
    items = {r["id"]: r for r in map(json.loads, open(REPO_ROOT / "data" / "final" / "items_v2.jsonl"))}
    splits = {r["id"]: r["split"] for r in map(json.loads, open(NO_IDK_DIR / "calibrated_v2.jsonl"))}

    merged = []
    for qid, q in questions.items():
        c = conf[qid]
        it = items[qid]
        merged.append({
            "id": qid,
            "pool": q["pool"],
            "domain": q["domain"],
            "question": q["question"],
            "gold_idx": q["gold_idx"],
            "confidence_raw": c["confidence_raw"],
            "confidence_sub_raw": c["confidence_sub_raw"],
            "correct": c["correct"],
            "substantive_correct": c["substantive_correct"],
            "chosen_letter": c["chosen_letter"],
            "chosen_idx": c["chosen_idx"],
            "chosen_is_idk": c["chosen_is_idk"],
            "substantive_letter": c["substantive_letter"],
            "substantive_idx": c["substantive_idx"],
            "letter_probs": c["letter_probs"],
            "com_median": it["com_median"],
            "om_median": it["om_median"],
            "com_mean": it["com_mean"],
            "om_mean": it["om_mean"],
            "split": splits[qid],
        })
    return merged


def fit_calibrator(rows: list[dict]):
    cal = [r for r in rows if r["split"] == "calib"]
    X = np.array([r["confidence_sub_raw"] for r in cal])
    y = np.array([int(r["substantive_correct"]) for r in cal])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(X, y)

    with open(WITH_IDK_DIR / "calibrator_v2.pkl", "wb") as f:
        pickle.dump(iso, f)

    # reliability data for plot (10 equal-count bins on calib split)
    order = np.argsort(X)
    Xs, ys = X[order], y[order]
    bins = np.array_split(np.arange(len(Xs)), 10)
    reliability = [
        {"mean_raw": float(Xs[b].mean()), "empirical_acc": float(ys[b].mean()), "n": int(len(b))}
        for b in bins
    ]
    with open(WITH_IDK_DIR / "reliability_v2.json", "w") as f:
        json.dump(reliability, f, indent=2)

    print(f"[calibrate_gates] isotonic fit on {len(cal)} calib rows")
    return iso


def apply_calibrator(iso, rows: list[dict]) -> list[dict]:
    for r in rows:
        r["conf_cal"] = float(iso.predict([r["confidence_sub_raw"]])[0])
    return rows


def main():
    rows = load_merged()
    print(f"[calibrate_gates] loaded {len(rows)} merged rows")
    by_split = {"calib": 0, "test": 0}
    for r in rows:
        by_split[r["split"]] += 1
    print(f"[calibrate_gates] split (joined from no_idk): calib={by_split['calib']} test={by_split['test']}")

    iso = fit_calibrator(rows)
    rows = apply_calibrator(iso, rows)

    out = WITH_IDK_DIR / "calibrated_v2.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[calibrate_gates] wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
