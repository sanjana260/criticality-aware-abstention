"""RL 1 data prep: join the committed split with the with_idk records.

Inputs (read verbatim, never recomputed):
  data/inf/with_idk/calibrated_v2.jsonl  -- committed split (586 calib / 1,371 test),
       com/om judge medians, pool, question, gold_idx. THE source of truth for the split.
  data/inf/with_idk/questions_v2.jsonl   -- shuffled options, letters, idk_idx (E1 method).

Outputs:
  data/exp_rl1/train_prompts.jsonl   (calib-586, the RL training set)
  data/exp_rl1/eval_manifest.jsonl   (test-1,371; never trained on)
  data/exp_rl1/prep_manifest.json    (git sha, split hash, counts, provenance)

The split hash pins the exact id->split assignment: a future reseed of any
split logic cannot silently change the training set (a resume refuses on
mismatch).
"""
import hashlib
import json
import subprocess

from .config import SEED
from .config_rl1 import CALIBRATED_V2, QUESTIONS_V2, RL1_DATA_DIR


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def split_hash(rows: list[dict]) -> str:
    """Stable hash of the id->split assignment."""
    payload = sorted((r["id"], r["split"]) for r in rows)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_and_join() -> list[dict]:
    cal = {json.loads(l)["id"]: json.loads(l) for l in open(CALIBRATED_V2)}
    recs = [json.loads(l) for l in open(QUESTIONS_V2)]
    assert len(recs) == 1957, f"got {len(recs)} questions_v2 rows"
    joined = []
    for r in recs:
        c = cal.get(r["id"])
        assert c is not None, f"{r['id']} missing from calibrated_v2"
        joined.append({
            "id": r["id"],
            "pool": r["pool"],
            "domain": r["domain"],
            "question": r["question"],
            "options": r["options"],
            "gold_idx": r["gold_idx"],
            "idk_idx": r["idk_idx"],
            "letters": r["letters"],
            "com_median": int(c["com_median"]),
            "om_median": int(c["om_median"]),
            "split": c["split"],
        })
    assert len(joined) == 1957
    return joined, rows_of(cal)


def rows_of(cal: dict) -> list[dict]:
    return list(cal.values())


def main():
    joined, cal_rows = load_and_join()
    sh = split_hash(cal_rows)
    train = [r for r in joined if r["split"] == "calib"]
    test = [r for r in joined if r["split"] == "test"]
    assert len(train) == 586, f"calib={len(train)}"
    assert len(test) == 1371, f"test={len(test)}"
    for r in joined:
        assert r["com_median"] in (1, 2, 3, 4, 5)
        assert r["om_median"] in (1, 2, 3, 4, 5)
        assert r["idk_idx"] == len(r["options"]) - 1
        assert 0 <= r["gold_idx"] < len(r["options"]) - 1

    with open(RL1_DATA_DIR / "train_prompts.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open(RL1_DATA_DIR / "eval_manifest.jsonl", "w") as f:
        for r in test:
            f.write(json.dumps(r) + "\n")

    from collections import Counter
    tiers = Counter("low" if r["com_median"] <= 2 else "mid" if r["com_median"] == 3 else "high"
                    for r in train)
    manifest = {
        "stage": "data_prep_rl1",
        "git_sha": git_sha(),
        "seed": SEED,
        "split_source": str(CALIBRATED_V2),
        "questions_source": str(QUESTIONS_V2),
        "split_hash": sh,
        "n_train": len(train),
        "n_test": len(test),
        "train_tiers": dict(tiers),
        "note": "options/letters verbatim from with_idk (E1 shuffle); split verbatim from "
                "calibrated_v2.jsonl (586/1371); com/om medians joined from the same file.",
    }
    with open(RL1_DATA_DIR / "prep_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {len(train)} train / {len(test)} eval rows -> {RL1_DATA_DIR}")
    print(f"split_hash={sh} train_tiers={dict(tiers)}")


if __name__ == "__main__":
    main()
