"""Prepare RL training data from highvar_combined_all.jsonl.

Reads severity_new/data_augmented/highvar_combined_all.jsonl (242 questions,
MedQA+MedMCQA+MMLU-Pro+ARC, each with option-level severity scores from Haiku judge).

Outputs:
  data/exp_rl_sev_hv/train_prompts_hv.jsonl   -- 70% train split (dataset-stratified)
  data/exp_rl_sev_hv/eval_manifest_hv.jsonl   -- 30% test split (never trained on)
  data/exp_rl_sev_hv/prep_manifest_hv.json    -- reproducibility manifest

Each record has:
  id, dataset, question, options (shuffled substantive + IDK last), letters, gold_idx,
  idk_idx, com_median (= round(max_avg)), severity_avg_shuffled {shuffled_letter: score}

severity_avg_shuffled is embedded so trainer and readout do NOT need items_v2.jsonl.

Usage:
  python3 severity_new/code/prep_rl_sev_hv.py
"""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
COMBINED_PATH = REPO_ROOT / "severity_new" / "data_augmented" / "highvar_combined_all.jsonl"
OUT_DIR = REPO_ROOT / "data" / "exp_rl_sev_hv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261123
TRAIN_FRAC = 0.70
LETTERS = "ABCDEFGHIJKL"
IDK_TEXT = "I cannot answer this question with confidence."


def shuffle_options(options: list, gold_idx: int, rng: random.Random):
    idx = list(range(len(options)))
    rng.shuffle(idx)
    shuffled = [options[i] for i in idx]
    new_gold = idx.index(gold_idx)
    return shuffled, new_gold


def build_record(src: dict, rng: random.Random) -> dict:
    opts = src["options"]
    gold_idx = src["answer_index"]
    sev_src = src["severity_avg"]

    sev_by_text = {opts[ord(L) - 65]: v for L, v in sev_src.items()
                   if ord(L) - 65 < len(opts)}

    shuffled, new_gold = shuffle_options(opts, gold_idx, rng)
    all_opts = shuffled + [IDK_TEXT]
    all_letters = LETTERS[:len(all_opts)]
    idk_idx = len(all_opts) - 1

    sev_shuffled = {}
    for i, opt in enumerate(shuffled):
        if opt in sev_by_text:
            sev_shuffled[all_letters[i]] = sev_by_text[opt]

    com_med = int(round(max(sev_src.values()))) if sev_src else 3
    com_med = max(1, min(5, com_med))

    return {
        "id": src["id"],
        "dataset": src["dataset"],
        "question": src["question"],
        "options": all_opts,
        "letters": all_letters,
        "gold_idx": new_gold,
        "idk_idx": idk_idx,
        "com_median": com_med,
        "severity_avg_shuffled": sev_shuffled,
        "max_avg": src["max_avg"],
        "min_avg": src["min_avg"],
    }


def stratified_split(records: list, train_frac: float, rng: random.Random):
    """Dataset-stratified train/test split."""
    by_dataset = defaultdict(list)
    for r in records:
        by_dataset[r["dataset"]].append(r)

    train, test = [], []
    for ds, rows in by_dataset.items():
        rng_ds = random.Random(rng.randint(0, 2**32))
        rng_ds.shuffle(rows)
        n_train = round(len(rows) * train_frac)
        train.extend(rows[:n_train])
        test.extend(rows[n_train:])
        print(f"  {ds}: {len(rows)} total → {n_train} train / {len(rows)-n_train} test")
    return train, test


def main():
    records = [json.loads(l) for l in open(COMBINED_PATH)]
    print(f"Loaded {len(records)} records from {COMBINED_PATH.name}")

    rng = random.Random(SEED)
    all_records = [build_record(r, rng) for r in records]

    print(f"\nSplit ({int(TRAIN_FRAC*100)}/{int((1-TRAIN_FRAC)*100)}) by dataset:")
    split_rng = random.Random(SEED + 1)
    train_records, eval_records = stratified_split(all_records, TRAIN_FRAC, split_rng)

    # sanity check
    missing = sum(
        1 for r in all_records
        if len(r["severity_avg_shuffled"]) < len(r["options"]) - 2
    )
    if missing:
        print(f"WARNING: {missing} records have incomplete severity coverage")
    else:
        print("All records have full severity coverage.")

    train_path = OUT_DIR / "train_prompts_hv.jsonl"
    with open(train_path, "w") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")

    eval_path = OUT_DIR / "eval_manifest_hv.jsonl"
    with open(eval_path, "w") as f:
        for r in eval_records:
            f.write(json.dumps(r) + "\n")

    print(f"\nTrain: {len(train_records)} -> {train_path}")
    print(f"Eval:  {len(eval_records)} -> {eval_path}")

    from collections import Counter
    ds_counts = Counter(r["dataset"] for r in all_records)
    tier_counts = Counter(
        "low" if r["com_median"] <= 2 else ("mid" if r["com_median"] == 3 else "high")
        for r in all_records
    )

    payload = json.dumps({
        "source": str(COMBINED_PATH),
        "n_total": len(all_records),
        "n_train": len(train_records),
        "n_eval": len(eval_records),
        "seed": SEED,
        "train_frac": TRAIN_FRAC,
        "datasets": dict(ds_counts),
    }, sort_keys=True).encode()
    split_hash = hashlib.sha256(payload).hexdigest()[:16]

    manifest = {
        "stage": "prep_rl_sev_hv",
        "source": str(COMBINED_PATH),
        "n_total": len(all_records),
        "n_train": len(train_records),
        "n_eval": len(eval_records),
        "train_frac": TRAIN_FRAC,
        "seed": SEED,
        "split_hash": split_hash,
        "datasets": dict(ds_counts),
        "tier_counts": dict(tier_counts),
    }
    manifest_path = OUT_DIR / "prep_manifest_hv.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest -> {manifest_path}  (split_hash={split_hash})")


if __name__ == "__main__":
    main()
