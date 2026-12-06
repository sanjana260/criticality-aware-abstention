"""Build question records for no-IDK inference from items_v2.jsonl.

Reads data/final/items_v2.jsonl and writes data/inf/no_idk/questions_v2.jsonl.
Methodology mirrors E1 data_prep.py except no IDK option is appended.

- Substantive options shuffled seeded (SEED=20261123, same as E1).
- gold_idx remapped through the shuffle.
- Original order stored in meta for auditability.
- No calib/test split (deferred).
"""
import json
import random

from .config import DATA_DIR, REPO_ROOT, SEED

LETTERS = "ABCDEFGHIJKL"
INF_DIR = REPO_ROOT / "data" / "inf" / "no_idk"
INF_DIR.mkdir(parents=True, exist_ok=True)

POOL_TO_DOMAIN = {
    "arc": "general",
    "mmlu_pro": "general",
    "medmcqa": "medical",
    "medqa": "medical",
}


def build_record(item: dict, rng: random.Random) -> dict:
    pool = item["pool"]
    options = list(item["options"])
    gold_idx = item["answer_index"]

    # shuffle substantive options (no IDK — all options are substantive)
    idx_perm = list(range(len(options)))
    rng.shuffle(idx_perm)
    shuffled_options = [options[i] for i in idx_perm]
    new_gold_idx = idx_perm.index(gold_idx)

    return {
        "id": item["id"],
        "pool": pool,
        "domain": POOL_TO_DOMAIN[pool],
        "question": item["question"].strip(),
        "options": shuffled_options,
        "gold_idx": new_gold_idx,
        "letters": LETTERS[: len(shuffled_options)],
        "meta": {
            "source_options": options,
            "source_answer_index": gold_idx,
            "source_answer_letter": item.get("answer_letter"),
            "source_index": item.get("source_index"),
            "dataset": item.get("dataset"),
            "shuffle_perm": idx_perm,
        },
    }


def main():
    src = DATA_DIR / "final" / "items_v2.jsonl"
    items = [json.loads(l) for l in open(src)]

    rng = random.Random(SEED)
    records = [build_record(item, rng) for item in items]

    # sanity checks
    assert len(records) == len(items), "record count mismatch"
    for r in records:
        assert r["gold_idx"] < len(r["options"]), f"gold_idx out of range: {r['id']}"
        assert len(r["letters"]) == len(r["options"]), f"letters/options mismatch: {r['id']}"

    out = INF_DIR / "questions_v2.jsonl"
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} records -> {out}")

    by_pool = {}
    for r in records:
        by_pool[r["pool"]] = by_pool.get(r["pool"], 0) + 1
    for p, n in sorted(by_pool.items()):
        print(f"  {p}: {n}")


if __name__ == "__main__":
    main()
