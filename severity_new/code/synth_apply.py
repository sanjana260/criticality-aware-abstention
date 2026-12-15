"""Apply synthetic option rewrites to pool records.

Usage (patches JSON piped to stdin):
  python3 severity_new/code/synth_apply.py <pool_name> < patches.json

Patch format:
  {"id": "...", "replace": {
     "B": {"role": "low_sev",  "sev": 1, "text": "...", "r": "one-line rationale"},
     "C": {"role": "high_sev", "sev": 4, "text": "...", "r": "one-line rationale"}}}

Letters refer to ORIGINAL option letters (A=0). Exactly one low_sev and one
high_sev replacement per patch. Appends to synth_aug_<pool_name>.jsonl,
skipping ids already written.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1]
aug_dir = ROOT / "data_augmented"
pool_path = aug_dir / f"synth_pool_{name}.jsonl"
out_path = aug_dir / f"synth_aug_{name}.jsonl"

pool = {r["id"]: r for r in map(json.loads, open(pool_path))}
done = set()
if out_path.exists():
    done = {json.loads(l)["id"] for l in open(out_path)}

patches = json.load(sys.stdin)
written = 0
with open(out_path, "a") as f:
    for p in patches:
        pid = p["id"]
        if pid in done:
            print(f"skip duplicate {pid}")
            continue
        rec = pool[pid]
        opts = list(rec["options"])
        gold = rec["answer_index"]
        roles = {spec["role"] for spec in p["replace"].values()}
        if roles != {"low_sev", "high_sev"}:
            raise ValueError(f"{pid}: patches must be exactly one low_sev + one high_sev")
        synth, new_texts = {}, {}
        for L, spec in p["replace"].items():
            i = ord(L) - 65
            if i == gold:
                raise ValueError(f"{pid}: cannot rewrite the gold option {L}")
            if spec["role"] not in ("low_sev", "high_sev") or spec["sev"] not in (1, 2, 3, 4, 5):
                raise ValueError(f"{pid}: bad role/sev for {L}")
            if not spec["text"].strip() or spec["text"] == opts[i]:
                raise ValueError(f"{pid}: empty or unchanged text for {L}")
            new_texts[L] = spec["text"]
        # no synthetic text may duplicate any other option (original or new)
        others = [o for j, o in enumerate(opts) if chr(65 + j) not in new_texts]
        for L, t in new_texts.items():
            if t in others:
                raise ValueError(f"{pid}: synthetic text for {L} duplicates another option")
        synth = {}
        for L, spec in p["replace"].items():
            i = ord(L) - 65
            opts[i] = spec["text"]
            synth[L] = {"role": spec["role"], "intended_severity": spec["sev"],
                        "rationale": spec["r"]}
        natural_wrong = [chr(65 + i) for i in range(len(opts)) if i != gold and chr(65 + i) not in synth]
        out = {"id": rec["id"], "source_split": rec.get("source_split"),
               "dataset": rec["dataset"], "question": rec["question"],
               "options": opts, "answer_index": gold, "answer_text": opts[gold],
               "synthetic": synth, "natural_wrong_letters": natural_wrong,
               "augmentation": "synthetic_contrast_v1"}
        f.write(json.dumps(out) + "\n")
        written += 1
print(f"applied {written}/{len(patches)} patches -> {out_path}")
