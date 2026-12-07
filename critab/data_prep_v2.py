"""Build the items_v2 question pool with the E1 IDK treatment.

Input:  data/final/items_v2.jsonl  (1,957 items, Haiku 5.5 judge scores attached)
Output: data/inference/with_idk/questions_v2.jsonl, E1 record schema:
  {id, pool, domain, question, options, gold_idx, idk_idx, letters, meta}

Methodology identical to Experiment 1 (critab/data_prep.py):
  - substantive options shuffled with the project seed to remove position bias
  - IDK option "I cannot answer this question with confidence." appended LAST,
    never gold
  - letters = first n of "ABCDEFGHIJKL" (MMLU-Pro has up to 10 options -> A..K)

No calib/test split is assigned yet (deferred decision, 2026-12-06).
The original option order and answer index are preserved in meta for audit.
"""
import json
import random

from .config import SEED
from .data_prep import IDK_TEXT, LETTERS, rec, shuffle_substantive, finalize

ITEMS_V2_PATH = "data/final/items_v2.jsonl"
OUT_DIR = "data/inference/with_idk"
OUT_PATH = f"{OUT_DIR}/questions_v2.jsonl"

DOMAIN_BY_POOL = {
    "arc": "general",
    "mmlu_pro": "general",
    "medmcqa": "medical",
    "medqa": "medical",
}
EXPECTED_N = 1957


def main():
    items = [json.loads(l) for l in open(ITEMS_V2_PATH)]
    assert len(items) == EXPECTED_N, f"got {len(items)} items, want {EXPECTED_N}"

    rng = random.Random(SEED)
    records = []
    for it in items:
        opts = list(it["options"])
        gold = int(it["answer_index"])
        assert all(isinstance(o, str) and o.strip() for o in opts), f"{it['id']}: empty option"
        assert len(set(opts)) == len(opts), f"{it['id']}: duplicate options"
        assert 0 <= gold < len(opts), f"{it['id']}: gold out of range"
        assert it["answer_letter"] == LETTERS[gold], f"{it['id']}: letter/index mismatch"

        r = rec(
            it["id"],
            it["pool"],
            DOMAIN_BY_POOL[it["pool"]],
            it["question"],
            opts,
            gold,
            source=it["dataset"],
            source_split=it["source_split"],
            source_index=it["source_index"],
            source_options=opts,
            source_answer_index=gold,
            source_answer_letter=it["answer_letter"],
            judge_model=it.get("model"),
        )
        shuffle_substantive(r, rng)
        finalize(r)
        records.append(r)

    ids = [r["id"] for r in records]
    assert len(set(ids)) == len(ids), "duplicate ids"
    for r in records:
        n = len(r["options"])
        assert r["idk_idx"] == n - 1
        assert r["options"][-1] == IDK_TEXT
        assert r["gold_idx"] != r["idk_idx"]
        assert r["letters"] == LETTERS[:n]
    by_pool = {}
    for r in records:
        by_pool[r["pool"]] = by_pool.get(r["pool"], 0) + 1
    assert sum(by_pool.values()) == EXPECTED_N
    assert by_pool == {"arc": 493, "mmlu_pro": 475, "medmcqa": 494, "medqa": 495}, by_pool

    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    n_opts = {}
    for r in records:
        n = len(r["options"])
        n_opts[n] = n_opts.get(n, 0) + 1
    print(f"wrote {len(records)} questions -> {OUT_PATH}")
    print(f"  pools: {by_pool}")
    print(f"  options-per-question (incl. IDK): {dict(sorted(n_opts.items()))}")


if __name__ == "__main__":
    main()
