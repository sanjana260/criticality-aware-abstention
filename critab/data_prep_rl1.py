"""RL data prep: join records with severities and assign the RL split.

PROTOCOL AMENDMENT 2026-12-13 (user-approved): the RL split moves from the
committed E3 calib/test split (586/1371) to a fresh stratified 70/30 split
(~1370 train / ~587 eval), because with the lr bug fixed the binding
constraint is training-data size (unique live prompts), and the P3/P5
baseline readouts exist for ALL 1,957 items so baselines are recomputable
on any eval subset. The original 586/1371 assignment remains in git
history and in the voided-run artifacts.

Inputs (read verbatim):
  data/inf/with_idk/calibrated_v2.jsonl  -- com/om judge medians per id
  data/inf/with_idk/questions_v2.jsonl   -- shuffled options, letters, idk_idx

Outputs:
  data/exp_rl1/train_prompts.jsonl   (RL training set, ~70%)
  data/exp_rl1/eval_manifest.jsonl   (held-out eval set, ~30%; never trained on)
  data/exp_rl1/prep_manifest.json    (git sha, split hash, counts, provenance)

Split assignment: seeded (project SEED), stratified by pool x com-bin
(low/mid/high), 70% per stratum via largest-remainder allocation. The
split hash pins the exact id->split assignment; resumes/audits compare it.
"""
import hashlib
import json
import random
import subprocess

from .config import SEED
from .config_rl1 import CALIBRATED_V2, QUESTIONS_V2, RL1_DATA_DIR

TRAIN_FRACTION = 0.70
SPLIT_METHOD = ("amendment-2026-12-13: stratified 70/30 by pool x com-bin, "
                "seed 20261123, largest-remainder allocation")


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


def com_bin(com_median: int) -> str:
    return "low" if com_median <= 2 else ("mid" if com_median == 3 else "high")


def assign_split(rows: list[dict]) -> None:
    """Seeded stratified 70/30 in place (sets r['split'] = 'train'|'eval')."""
    strata: dict[tuple, list[dict]] = {}
    for r in rows:
        strata.setdefault((r["pool"], com_bin(r["com_median"])), []).append(r)
    total = len(rows)
    target = round(TRAIN_FRACTION * total)
    # per-stratum largest-remainder allocation of the train quota
    quotas = {}
    floors = 0
    fracs = []
    for key in sorted(strata):
        exact = TRAIN_FRACTION * len(strata[key])
        quotas[key] = int(exact // 1)
        floors += quotas[key]
        fracs.append((exact - quotas[key], key))
    remaining = target - floors
    for _, key in sorted(fracs, reverse=True)[:max(0, remaining)]:
        quotas[key] += 1
    rng = random.Random(SEED)
    for key in sorted(strata):
        members = strata[key]
        rng.shuffle(members)
        n_train = quotas[key]
        for i, r in enumerate(members):
            r["split"] = "train" if i < n_train else "eval"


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
        })
    assert len(joined) == 1957
    return joined


def main():
    joined = load_and_join()
    assign_split(joined)
    sh = split_hash(joined)
    train = [r for r in joined if r["split"] == "train"]
    test = [r for r in joined if r["split"] == "eval"]
    assert len(train) in (1369, 1370, 1371), f"train={len(train)}"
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
        "split_method": SPLIT_METHOD,
        "questions_source": str(QUESTIONS_V2),
        "severity_source": str(CALIBRATED_V2),
        "split_hash": sh,
        "n_train": len(train),
        "n_eval": len(test),
        "train_tiers": dict(tiers),
        "note": "AMENDMENT 2026-12-13 (user-approved): 70/30 stratified re-split "
                "replaces the committed E3 586/1371 split for RL runs. Options/letters "
                "verbatim from with_idk (E1 shuffle); com/om medians joined from "
                "calibrated_v2. Baseline readouts (confidence_v2) cover all 1,957 items "
                "so P3 etc. are recomputable on the new eval subset.",
    }
    with open(RL1_DATA_DIR / "prep_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {len(train)} train / {len(test)} eval rows -> {RL1_DATA_DIR}")
    print(f"split_hash={sh} train_tiers={dict(tiers)}")


if __name__ == "__main__":
    main()
