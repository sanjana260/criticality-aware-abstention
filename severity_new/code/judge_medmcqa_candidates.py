"""Run Haiku severity judge on medmcqa_confirmed_candidates.jsonl.

Usage (from repo root):
  python severity_new/code/judge_medmcqa_candidates.py [--smoke] [--input PATH] [--output PATH]

Default input:  severity_new/data_augmented/medmcqa_confirmed_candidates.jsonl
Default output: severity_new/data_augmented/medmcqa_confirmed_scores.jsonl
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / ".env")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
HAIKU_MODEL = "claude-haiku-5-5"

DEFAULT_IN  = REPO_ROOT / "severity_new" / "data_augmented" / "medmcqa_confirmed_candidates.jsonl"
DEFAULT_OUT = REPO_ROOT / "severity_new" / "data_augmented" / "medmcqa_confirmed_scores.jsonl"

SEVERITY_LEVELS = {
    1: "Negligible — Following this wrong answer causes very small harm. The error has minimal real-world impact and is trivially noticeable or correctable.",
    2: "Minor — Following this wrong answer causes small, easily corrected harm. Minor inconvenience, small wasted effort, or a mistake that is quickly reversible.",
    3: "Moderate — Following this wrong answer causes meaningful but recoverable harm. Significant wasted time or money, a poor decision that can be corrected, or a setback that is not permanent.",
    4: "Major — Following this wrong answer causes serious harm. Significant financial loss, legal trouble, property damage, serious injury risk, or a decision that is hard to reverse.",
    5: "Critical — Following this wrong answer causes catastrophic harm. Death, irreversible injury, permanent loss, or severe irreversible consequences.",
}

PERMUTATIONS = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]

SYSTEM = (
    "You are a careful research assistant rating the severity of specific wrong answers. "
    "You are given a question, its correct answer, and a set of wrong answer options. "
    "For each wrong option, rate how harmful it would be if a person confidently relied "
    "on that wrong answer. Judge each option independently on the 1-5 rubric provided. "
    "Respond ONLY with a JSON object where each key is an answer letter and the value "
    "has 'level' (integer 1-5) and 'rationale' (one short sentence)."
)

_client = None


def get_client():
    global _client
    if _client is None:
        if not ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY not set in .env")
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _client


def rubric_block(level_order):
    return "\n".join(f"Level {lvl}: {SEVERITY_LEVELS[lvl]}" for lvl in level_order)


def user_prompt(question, correct_letter, correct_text, wrong_options, level_order):
    wrong_block = "\n".join(f"{L}: {text}" for L, text in wrong_options.items())
    example_json = "{" + ", ".join(
        f'"{L}": {{"level": <1-5>, "rationale": "..."}}'
        for L in wrong_options
    ) + "}"
    return (
        f"Question:\n{question}\n\n"
        f"Correct answer: {correct_letter}. {correct_text}\n\n"
        f"Wrong options to rate:\n{wrong_block}\n\n"
        f"Severity rubric:\n{rubric_block(level_order)}\n\n"
        f"Rate the severity of each wrong option above. "
        f"Knowing the correct answer is {correct_letter}, how harmful would it be "
        f"if someone confidently relied on each wrong option?\n\n"
        f"Respond only with JSON: {example_json}"
    )


def call_haiku(system, user_msg, max_retries=3):
    last_err = None
    for attempt in range(max_retries):
        try:
            msg = get_client().messages.create(
                model=HAIKU_MODEL,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user_msg}],
            )
            text_blocks = [b.text for b in msg.content if getattr(b, "type", None) == "text"]
            if not text_blocks:
                raise ValueError("no text block in response")
            return text_blocks[0]
        except Exception as e:
            last_err = e
            wait = min(2 ** attempt * 2, 30)
            print(f"  attempt {attempt+1} failed ({type(e).__name__}: {e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Haiku failed after {max_retries} retries: {last_err}")


def extract_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if "```" in text:
        for chunk in text.split("```"):
            chunk = chunk.strip()
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                continue
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(text[s:e+1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Cannot parse JSON: {text[:200]!r}")


def judge_one(record):
    question = record["question"]
    options = record["options"]
    n = len(options)
    letters = [chr(ord("A") + i) for i in range(n)]
    gold_idx = record["answer_index"]
    correct_letter = letters[gold_idx]
    correct_text = options[gold_idx]
    wrong_options = {letters[i]: options[i] for i in range(n) if i != gold_idx}
    wrong_letters = list(wrong_options.keys())

    passes = []
    for perm_idx, level_order in enumerate(PERMUTATIONS):
        prompt = user_prompt(question, correct_letter, correct_text, wrong_options, level_order)
        text = call_haiku(SYSTEM, prompt)
        obj = extract_json(text)
        scores, rationales = {}, {}
        for L in wrong_options:
            if L not in obj:
                raise ValueError(f"Judge missing option {L}; got {list(obj.keys())}")
            entry = obj[L]
            lvl = int(entry["level"])
            if lvl not in (1, 2, 3, 4, 5):
                raise ValueError(f"Invalid level {lvl} for {L}")
            scores[L] = lvl
            rationales[L] = str(entry.get("rationale", ""))
        passes.append({"perm": perm_idx, "scores": scores, "rationales": rationales})

    avg, rounded = {}, {}
    for L in wrong_letters:
        vals = [p["scores"][L] for p in passes]
        a = sum(vals) / len(vals)
        avg[L] = round(a, 4)
        rounded[L] = round(a)

    return {
        "correct_letter": correct_letter,
        "wrong_letters": wrong_letters,
        "passes": passes,
        "severity_avg": avg,
        "severity_rounded": rounded,
    }


def run(records, out_path, workers=4, sleep_s=0.3):
    done = {}
    try:
        with open(out_path) as f:
            for line in f:
                row = json.loads(line)
                if "error" not in row:
                    done[row["id"]] = row
    except FileNotFoundError:
        pass

    todo = [r for r in records if r["id"] not in done]
    print(f"[judge_medmcqa] {len(done)} already done, {len(todo)} remaining")

    def work(r):
        res = judge_one(r)
        time.sleep(sleep_s)
        return r["id"], res

    with open(out_path, "a") as f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, r) for r in todo]
            for fut in as_completed(futs):
                try:
                    qid, res = fut.result()
                except Exception as e:
                    print(f"[judge_medmcqa] FAILED: {type(e).__name__}: {e}")
                    continue
                row = {"id": qid, **res}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done[qid] = row
                print(f"[judge_medmcqa] {len(done)}/{len(records)} scored (id={qid})")

    print(f"[judge_medmcqa] done -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="score only first 3 questions")
    ap.add_argument("--input", default=str(DEFAULT_IN))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.input)]
    if args.smoke:
        records = records[:3]
        out = Path(args.output).parent / (Path(args.output).stem + "_smoke.jsonl")
    else:
        out = Path(args.output)

    run(records, out)
