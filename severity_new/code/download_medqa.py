"""
Download full MedQA-USMLE (4-option) from HuggingFace and save to data_augmented/.
Saves all splits (train/validation/test) as a single JSONL with unified fields.
"""
import json
from pathlib import Path

from datasets import load_dataset

OUT_PATH = Path(__file__).resolve().parent.parent / "data_augmented" / "medqa_full.jsonl"
OUT_PATH.parent.mkdir(exist_ok=True)

def main():
    print("Loading MedQA-USMLE 4-option from HuggingFace...")
    ds = load_dataset("bigbio/med_qa", "med_qa_en_4options_bigbio_qa", trust_remote_code=True)

    total = 0
    with open(OUT_PATH, "w") as f:
        for split in ["train", "validation", "test"]:
            if split not in ds:
                continue
            for item in ds[split]:
                choices = item["choices"]  # may be list of strings or list of dicts
                options = [c["text"] if isinstance(c, dict) else c for c in choices]
                answer_texts = item["answer"]  # list of correct answer texts
                answer_text = answer_texts[0] if answer_texts else ""
                answer_index = next(
                    (i for i, o in enumerate(options) if o == answer_text), -1
                )
                record = {
                    "id": item["id"],
                    "source_split": split,
                    "dataset": "MedQA-USMLE-4-options",
                    "question": item["question"],
                    "options": options,
                    "answer_text": answer_text,
                    "answer_index": answer_index,
                }
                f.write(json.dumps(record) + "\n")
                total += 1

    print(f"Saved {total} questions to {OUT_PATH}")

if __name__ == "__main__":
    main()
