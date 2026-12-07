"""Merge inference + judge scores, assign calib/test split, fit isotonic calibration.

Reads:
  data/inf/no_idk/confidence_v2.jsonl  (inference results)
  data/inf/no_idk/questions_v2.jsonl   (gold_idx, pool, shuffle meta)
  data/final/items_v2.jsonl            (com_median, om_median judge scores)

Writes:
  data/inf/no_idk/calibrated_v2.jsonl  (all merged fields + split + conf_cal)
  data/inf/no_idk/calibrator_v2.pkl    (fitted isotonic model)
  data/inf/no_idk/reliability_v2.json  (reliability diagram data)

Split: 30% calib / 70% test, stratified by pool, seed 20261123.
Split is fixed here and committed so all future policies use the same test set.
"""
import json
import pickle
import random

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .config import CALIB_FRACTION, REPO_ROOT, SEED

INF_DIR = REPO_ROOT / "data" / "inf" / "no_idk"


def load_merged() -> list[dict]:
    questions = {r["id"]: r for r in map(json.loads, open(INF_DIR / "questions_v2.jsonl"))}
    conf = {r["id"]: r for r in map(json.loads, open(INF_DIR / "confidence_v2.jsonl"))}
    items = {r["id"]: r for r in map(json.loads, open(REPO_ROOT / "data" / "final" / "items_v2.jsonl"))}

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
            "correct": c["correct"],
            "chosen_letter": c["chosen_letter"],
            "chosen_idx": c["chosen_idx"],
            "letter_probs": c["letter_probs"],
            "com_median": it["com_median"],
            "om_median": it["om_median"],
            "com_mean": it["com_mean"],
            "om_mean": it["om_mean"],
        })
    return merged


def assign_split(rows: list[dict], seed: int = SEED, calib_frac: float = CALIB_FRACTION) -> list[dict]:
    rng = random.Random(seed)
    by_pool: dict[str, list[dict]] = {}
    for r in rows:
        by_pool.setdefault(r["pool"], []).append(r)

    for pool_rows in by_pool.values():
        rng.shuffle(pool_rows)
        n_calib = round(len(pool_rows) * calib_frac)
        for i, r in enumerate(pool_rows):
            r["split"] = "calib" if i < n_calib else "test"

    return rows


def fit_calibrator(rows: list[dict]):
    cal = [r for r in rows if r["split"] == "calib"]
    X = np.array([r["confidence_raw"] for r in cal])
    y = np.array([int(r["correct"]) for r in cal])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(X, y)

    with open(INF_DIR / "calibrator_v2.pkl", "wb") as f:
        pickle.dump(iso, f)

    # reliability data for plot (10 equal-count bins on calib split)
    order = np.argsort(X)
    Xs, ys = X[order], y[order]
    bins = np.array_split(np.arange(len(Xs)), 10)
    reliability = [
        {"mean_raw": float(Xs[b].mean()), "empirical_acc": float(ys[b].mean()), "n": int(len(b))}
        for b in bins
    ]
    with open(INF_DIR / "reliability_v2.json", "w") as f:
        json.dump(reliability, f, indent=2)

    print(f"[calibrate_v2] isotonic fit on {len(cal)} calib rows")
    return iso


def apply_calibrator(iso, rows: list[dict]) -> list[dict]:
    for r in rows:
        r["conf_cal"] = float(iso.predict([r["confidence_raw"]])[0])
    return rows


def main():
    rows = load_merged()
    print(f"[calibrate_v2] loaded {len(rows)} merged rows")

    rows = assign_split(rows)
    by_split = {"calib": 0, "test": 0}
    for r in rows:
        by_split[r["split"]] += 1
    print(f"[calibrate_v2] split: calib={by_split['calib']} test={by_split['test']}")

    iso = fit_calibrator(rows)
    rows = apply_calibrator(iso, rows)

    out = INF_DIR / "calibrated_v2.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[calibrate_v2] wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
