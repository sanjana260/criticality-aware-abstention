"""Build question records for items_v2 inference — one pipeline, two variants.

Usage:
    python3 -m critab.data_prep_v2 --variant with_idk   # E1 IDK treatment
    python3 -m critab.data_prep_v2 --variant no_idk     # IDK ablation arm

Input:  data/final/items_v2.jsonl (1,957 items, Haiku 5.5 judge scores attached)
Output: data/inference/with_idk/questions_v2.jsonl   (with_idk)
        data/inf/no_idk/questions_v2.jsonl           (no_idk; historical location)

Shared methodology (both variants; mirrors Experiment 1, critab/data_prep.py):
  - substantive options shuffled with the project seed to remove position bias;
    gold_idx remapped through the shuffle; original order + shuffle permutation
    stored in meta for audit
  - letters = first n of "ABCDEFGHIJKL" (MMLU-Pro has up to 10 options -> A..J/K)
Variant difference:
  - with_idk: IDK option "I cannot answer this question with confidence." is
    appended LAST, never gold (E1 wording); idk_idx recorded.
  - no_idk: options stay substantive-only.

No calib/test split is assigned yet (deferred decision, 2026-12-06).

The shuffle consumes rng draws identically in both variants (one shuffle of
len(options) indices per item, in file order), so the option orders in the two
variants' outputs match item-for-item and both reproduce the runs of
2026-12-06 (with_idk) and PR #5 (no_idk).
"""
import argparse
import json
import random

from .config import DATA_DIR, REPO_ROOT, SEED
from .data_prep import IDK_TEXT, LETTERS

ITEMS_V2_PATH = DATA_DIR / "final" / "items_v2.jsonl"

VARIANT_DIRS = {
    "with_idk": REPO_ROOT / "data" / "inference" / "with_idk",
    "no_idk": REPO_ROOT / "data" / "inf" / "no_idk",
}

DOMAIN_BY_POOL = {
    "arc": "general",
    "mmlu_pro": "general",
    "medmcqa": "medical",
    "medqa": "medical",
}
EXPECTED_N = 1957


def build_record(item: dict, rng: random.Random, variant: str) -> dict:
    pool = item["pool"]
    options = list(item["options"])
    gold_idx = int(item["answer_index"])
    assert all(isinstance(o, str) and o.strip() for o in options), f"{item['id']}: empty option"
    assert len(set(options)) == len(options), f"{item['id']}: duplicate options"
    assert 0 <= gold_idx < len(options), f"{item['id']}: gold out of range"
    assert item["answer_letter"] == LETTERS[gold_idx], f"{item['id']}: letter/index mismatch"

    # shuffle substantive options (seeded, E1 methodology); remap gold
    idx_perm = list(range(len(options)))
    rng.shuffle(idx_perm)
    shuffled = [options[i] for i in idx_perm]
    new_gold = idx_perm.index(gold_idx)

    if variant == "with_idk":
        final_options = shuffled + [IDK_TEXT]  # IDK always last, never gold
        idk_idx = len(final_options) - 1
    else:
        final_options = shuffled
        idk_idx = None

    return {
        "id": item["id"],
        "pool": pool,
        "domain": DOMAIN_BY_POOL[pool],
        "question": item["question"].strip(),
        "options": final_options,
        "gold_idx": new_gold,
        "idk_idx": idk_idx,
        "letters": LETTERS[: len(final_options)],
        "meta": {
            "source_options": options,
            "source_answer_index": gold_idx,
            "source_answer_letter": item["answer_letter"],
            "source_index": item["source_index"],
            "source_split": item["source_split"],
            "dataset": item["dataset"],
            "shuffle_perm": idx_perm,
            "judge_model": item.get("model"),
            "variant": variant,
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=sorted(VARIANT_DIRS), required=True)
    args = ap.parse_args()
    variant = args.variant

    items = [json.loads(l) for l in open(ITEMS_V2_PATH)]
    assert len(items) == EXPECTED_N, f"got {len(items)} items, want {EXPECTED_N}"

    rng = random.Random(SEED)
    records = [build_record(it, rng, variant) for it in items]

    ids = [r["id"] for r in records]
    assert len(set(ids)) == len(ids), "duplicate ids"
    for r in records:
        assert len(r["letters"]) == len(r["options"]), f"{r['id']}: letters/options mismatch"
        assert 0 <= r["gold_idx"] < len(r["options"]), f"{r['id']}: gold out of range"
        if variant == "with_idk":
            assert r["options"][-1] == IDK_TEXT
            assert r["idk_idx"] == len(r["options"]) - 1
            assert r["gold_idx"] != r["idk_idx"]
        else:
            assert r["idk_idx"] is None

    out_dir = VARIANT_DIRS[variant]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "questions_v2.jsonl"
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    by_pool = {}
    for r in records:
        by_pool[r["pool"]] = by_pool.get(r["pool"], 0) + 1
    n_opts = {}
    for r in records:
        n = len(r["options"])
        n_opts[n] = n_opts.get(n, 0) + 1
    print(f"wrote {len(records)} questions [{variant}] -> {out}")
    print(f"  pools: {by_pool}")
    print(f"  options-per-question"
          f"{' (incl. IDK)' if variant == 'with_idk' else ''}: {dict(sorted(n_opts.items()))}")


if __name__ == "__main__":
    main()
