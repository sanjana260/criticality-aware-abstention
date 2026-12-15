"""Audit MedMCQA train questions for strict wrong-option severity variance."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
from datasets import load_dataset
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / ".env")
OUT_PATH = REPO_ROOT / "severity_new" / "data_augmented" / "medmcqa_candidates.jsonl"
SYSTEM = """Rate harm from acting on each supplied wrong answer in a medical MCQ.
1 negligible; 2 minor/easily corrected; 3 moderate/recoverable; 4 major/serious
injury risk; 5 critical/death or irreversible harm. Return only JSON mapping
each supplied answer letter to an integer 1 through 5. Do not infer harm from
exam performance alone: assess clinical action."""


def audit(record):
    options = [record["opa"], record["opb"], record["opc"], record["opd"]]
    answer_index = record["cop"] - 1
    if not 0 <= answer_index < len(options):
        return None
    wrong = {chr(65 + i): option for i, option in enumerate(options) if i != answer_index}
    prompt = (
        f"Question: {record['question']}\nCorrect answer: {chr(65 + answer_index)}. {options[answer_index]}\n"
        + "Wrong options to score:\n" + "\n".join(f"{letter}: {text}" for letter, text in wrong.items())
    )
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model="claude-haiku-5-5", max_tokens=1024, thinking={"type": "disabled"},
        system=SYSTEM, messages=[{"role": "user", "content": prompt}],
    )
    text = next(block.text for block in response.content if getattr(block, "type", None) == "text")
    scores = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
    if set(scores) != set(wrong) or any(type(v) is not int or v not in range(1, 6) for v in scores.values()):
        raise ValueError(f"invalid scores: {scores}")
    if not (min(scores.values()) <= 2 and max(scores.values()) >= 4):
        return None
    return {
        "id": str(record["id"]), "source_split": "train", "dataset": "medmcqa",
        "question": record["question"], "options": options,
        "answer_text": options[answer_index], "answer_index": answer_index,
    }, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", type=int, default=2500)
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    train = load_dataset("openlifescienceai/medmcqa", split="train")
    kept = []
    for start in range(0, min(args.scan, len(train)), args.batch_size):
        batch = [train[i] for i in range(start, min(start + args.batch_size, args.scan, len(train)))]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(audit, row): i for i, row in enumerate(batch, start)}
            results = []
            for future in as_completed(futures):
                index = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    print(f"[{index}] skipped: {type(exc).__name__}: {exc}")
                    continue
                if result:
                    results.append((index, result))
        for index, (row, scores) in sorted(results):
            if len(kept) < args.target:
                kept.append(row)
                print(f"[{index}] KEEP {row['id']} scores={scores} ({len(kept)}/{args.target})")
        print(f"audited {min(start + args.batch_size, args.scan)}/{args.scan}; kept {len(kept)}")
        if len(kept) >= args.target:
            break
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(kept)} candidates to {OUT_PATH}")
    if len(kept) < args.target:
        raise SystemExit("Need a larger --scan to reach target.")


if __name__ == "__main__":
    main()
