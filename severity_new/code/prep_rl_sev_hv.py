"""Prepare RL training data from highvar_combined_all.jsonl.

Reads severity_new/data_augmented/highvar_combined_all.jsonl (232 questions,
MedQA+MedMCQA+MMLU-Pro, each with option-level severity scores from Haiku judge).

Outputs:
  data/exp_rl_sev_hv/train_prompts_hv.jsonl   -- training records for the GRPO trainer
  data/exp_rl_sev_hv/prep_manifest_hv.json    -- reproducibility manifest

Each train record has:
  id, question, options (shuffled substantive + IDK last), letters, gold_idx,
  com_median (= round(max_avg)), severity_avg_shuffled {shuffled_letter: score}

severity_avg_shuffled is embedded so the trainer does NOT need items_v2.jsonl for
the cross-join — wrong-letter → severity is already resolved to the shuffled order.

Usage:
  python3 severity_new/code/prep_rl_sev_hv.py
"""
import hashlib
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
COMBINED_PATH = REPO_ROOT / "severity_new" / "data_augmented" / "highvar_combined_all.jsonl"
OUT_DIR = REPO_ROOT / "data" / "exp_rl_sev_hv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261123
LETTERS = "ABCDEFGHIJKL"
IDK_TEXT = "I cannot answer this question with confidence."


def shuffle_options(options: list, gold_idx: int, rng: random.Random):
    """Shuffle substantive options, track new gold position."""
    idx = list(range(len(options)))
    rng.shuffle(idx)
    shuffled = [options[i] for i in idx]
    new_gold = idx.index(gold_idx)
    return shuffled, new_gold, idx


def build_record(src: dict, rng: random.Random) -> dict:
    opts = src["options"]          # original order
    gold_idx = src["answer_index"]
    sev_src = src["severity_avg"]  # {src_letter: score}, wrong options only

    # source letter → option text severity map
    sev_by_text = {opts[ord(L) - 65]: v for L, v in sev_src.items()
                   if ord(L) - 65 < len(opts)}

    # shuffle substantive options, append IDK
    shuffled, new_gold, perm = shuffle_options(opts, gold_idx, rng)
    all_opts = shuffled + [IDK_TEXT]
    all_letters = LETTERS[:len(all_opts)]

    # re-key severity to shuffled letters (IDK has no severity)
    sev_shuffled = {}
    for i, opt in enumerate(shuffled):
        if opt in sev_by_text:
            sev_shuffled[all_letters[i]] = sev_by_text[opt]

    # com_median as tier proxy: round(max_avg), clamped 1-5
    com_med = int(round(max(sev_src.values()))) if sev_src else 3
    com_med = max(1, min(5, com_med))

    return {
        "id": src["id"],
        "dataset": src["dataset"],
        "question": src["question"],
        "options": all_opts,
        "letters": all_letters,
        "gold_idx": new_gold,
        "com_median": com_med,
        "severity_avg_shuffled": sev_shuffled,
        "max_avg": src["max_avg"],
        "min_avg": src["min_avg"],
    }


def main():
    records = [json.loads(l) for l in open(COMBINED_PATH)]
    print(f"Loaded {len(records)} records from {COMBINED_PATH.name}")

    rng = random.Random(SEED)
    train_records = [build_record(r, rng) for r in records]

    out_path = OUT_DIR / "train_prompts_hv.jsonl"
    with open(out_path, "w") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(train_records)} records -> {out_path}")

    # sanity check: every record has severity for all wrong options
    missing = sum(
        1 for r in train_records
        if len(r["severity_avg_shuffled"]) < len(r["options"]) - 2  # -1 IDK, -1 correct
    )
    if missing:
        print(f"WARNING: {missing} records have incomplete severity coverage")
    else:
        print("All records have full severity coverage.")

    from collections import Counter
    ds_counts = Counter(r["dataset"] for r in train_records)
    tier_counts = Counter(
        "low" if r["com_median"] <= 2 else ("mid" if r["com_median"] == 3 else "high")
        for r in train_records
    )
    print(f"Datasets: {dict(ds_counts)}")
    print(f"Tiers (com_median): {dict(tier_counts)}")

    payload = json.dumps({
        "source": str(COMBINED_PATH),
        "n_records": len(train_records),
        "seed": SEED,
        "datasets": dict(ds_counts),
    }, sort_keys=True).encode()
    split_hash = hashlib.sha256(payload).hexdigest()[:16]

    manifest = {
        "stage": "prep_rl_sev_hv",
        "source": str(COMBINED_PATH),
        "output": str(out_path),
        "n_records": len(train_records),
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
