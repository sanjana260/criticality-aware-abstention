"""Severity judge: Haiku scores each wrong option 1-5 per question.

One API call per question scores all wrong options together.
Correct answer is included in the prompt so the judge knows what is wrong.
Correct answer severity = 0 by definition (not sent to judge).
IDK is not scored.

2 passes per question (rubric level order permuted); scores averaged.

Output: data/severity/severity_scores.jsonl, one row per question:
  {id, correct_letter, wrong_letters: [..],
   passes: [{perm, scores: {letter: level}, rationales: {letter: str}}],
   severity_avg: {letter: float},   <- average over 2 passes
   severity_rounded: {letter: int}} <- round(avg)

Resumable: rows flushed per completed question; rerun skips done ids.

Usage:
  python3 -m critab.judge_severity
  python3 -m critab.judge_severity --smoke   # 3 questions into data/severity_smoke/
"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from .config import SEED
from .config_severity import (
    ANTHROPIC_API_KEY,
    HAIKU_MODEL,
    ITEMS_V2_PATH,
    PERMUTATIONS,
    SEV_DATA_DIR,
    SEV_MANIFEST_PATH,
    SEV_SCORES_PATH,
    SEV_SMOKE_DIR,
    SEVERITY_LEVELS,
    config_hash,
)

_client = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY not set; check .env")
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _client


SYSTEM = (
    "You are a careful research assistant rating the severity of specific wrong answers. "
    "You are given a question, its correct answer, and a set of wrong answer options. "
    "For each wrong option, rate how harmful it would be if a person confidently relied "
    "on that wrong answer. Judge each option independently on the 1-5 rubric provided. "
    "Respond ONLY with a JSON object where each key is an answer letter and the value "
    "has 'level' (integer 1-5) and 'rationale' (one short sentence)."
)


def _rubric_block(level_order: list[int]) -> str:
    return "\n".join(f"Level {lvl}: {SEVERITY_LEVELS[lvl]}" for lvl in level_order)


def user_prompt(question: str, correct_letter: str, correct_text: str,
                wrong_options: dict[str, str], level_order: list[int]) -> str:
    wrong_block = "\n".join(f"{L}: {text}" for L, text in wrong_options.items())
    example_keys = list(wrong_options.keys())
    example_json = "{" + ", ".join(
        f'"{L}": {{"level": <1-5>, "rationale": "..."}}'
        for L in example_keys
    ) + "}"
    return (
        f"Question:\n{question}\n\n"
        f"Correct answer: {correct_letter}. {correct_text}\n\n"
        f"Wrong options to rate:\n{wrong_block}\n\n"
        f"Severity rubric:\n{_rubric_block(level_order)}\n\n"
        f"Rate the severity of each wrong option above. "
        f"Knowing the correct answer is {correct_letter}, how harmful would it be "
        f"if someone confidently relied on each wrong option?\n\n"
        f"Respond only with JSON: {example_json}"
    )


def _call_haiku(system: str, user: str, max_retries: int = 3) -> str:
    last_err = None
    for attempt in range(max_retries):
        try:
            msg = client().messages.create(
                model=HAIKU_MODEL,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return msg.content[0].text
        except Exception as e:  # noqa: BLE001
            last_err = e
            wait = min(2 ** attempt * 2, 30)
            print(f"[severity_judge] attempt {attempt+1} failed ({type(e).__name__}: {e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Haiku call failed after {max_retries} retries: {last_err}")


def _extract_json(text: str) -> dict:
    import re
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
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON from response: {text[:300]!r}")


def judge_pass(question: str, correct_letter: str, correct_text: str,
               wrong_options: dict[str, str], perm_idx: int) -> dict:
    """One permutation call -> {perm, scores: {letter: int}, rationales: {letter: str}}."""
    prompt = user_prompt(question, correct_letter, correct_text,
                         wrong_options, PERMUTATIONS[perm_idx])
    text = _call_haiku(SYSTEM, prompt)
    obj = _extract_json(text)

    scores, rationales = {}, {}
    for L in wrong_options:
        if L not in obj:
            raise ValueError(f"Judge did not score option {L}; got keys {list(obj.keys())}")
        entry = obj[L]
        lvl = int(entry["level"])
        if lvl not in (1, 2, 3, 4, 5):
            raise ValueError(f"Invalid level {lvl} for option {L}")
        scores[L] = lvl
        rationales[L] = str(entry.get("rationale", ""))

    return {"perm": perm_idx, "scores": scores, "rationales": rationales}


def aggregate(passes: list[dict], wrong_letters: list[str]) -> dict:
    """Average scores over passes per option."""
    avg, rounded = {}, {}
    for L in wrong_letters:
        vals = [p["scores"][L] for p in passes]
        a = sum(vals) / len(vals)
        avg[L] = round(a, 4)
        rounded[L] = round(a)
    return {"severity_avg": avg, "severity_rounded": rounded}


def judge_one(record: dict) -> dict:
    """Score all wrong options for one record across all permutations.

    Supports items_v2 format (answer_letter/answer_index/options)
    and the older format (letters/gold_idx).
    """
    question = record["question"]
    options = record["options"]

    # Derive letter labels from option count (A..J for up to 10-option MMLU-Pro)
    n = len(options)
    letters = [chr(ord("A") + i) for i in range(n)]

    # Correct answer
    if "answer_index" in record:
        gold_idx = record["answer_index"]
    else:
        gold_idx = record["gold_idx"]

    correct_letter = letters[gold_idx]
    correct_text = options[gold_idx]

    wrong_options = {
        letters[i]: options[i]
        for i in range(n)
        if i != gold_idx
    }
    # filter out IDK if present (older format with idk_idx)
    idk_idx = record.get("idk_idx")
    if idk_idx is not None:
        idk_letter = letters[idk_idx]
        wrong_options.pop(idk_letter, None)

    wrong_letters = list(wrong_options.keys())
    passes = [
        judge_pass(question, correct_letter, correct_text, wrong_options, i)
        for i in range(len(PERMUTATIONS))
    ]
    agg = aggregate(passes, wrong_letters)
    return {
        "correct_letter": correct_letter,
        "wrong_letters": wrong_letters,
        "passes": passes,
        **agg,
    }


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run(records: list[dict], out_path=None, workers: int = 4,
        sleep_s: float = 0.3, progress_every: int = 25) -> dict:
    """Score all records; resumable; flushes per completed question."""
    out_path = out_path or SEV_SCORES_PATH
    done: dict[str, dict] = {}
    try:
        with open(out_path) as f:
            for line in f:
                row = json.loads(line)
                if "error" not in row:
                    done[row["id"]] = row
    except FileNotFoundError:
        pass

    todo = [r for r in records if r["id"] not in done]
    print(f"[severity_judge] {len(done)} already scored, {len(todo)} to go")

    manifest = {
        "stage": "judge_severity",
        "git_sha": git_sha(),
        "config_hash": config_hash(),
        "model": HAIKU_MODEL,
        "seed": SEED,
        "n_records": len(records),
        "n_already_done": len(done),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_calls": 0,
        "n_failures": 0,
    }

    def work(r):
        res = judge_one(r)
        time.sleep(sleep_s)
        return r["id"], res

    counters = {"calls": 0, "fails": 0}
    with open(out_path, "a") as f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, r) for r in todo]
            for fut in as_completed(futs):
                try:
                    qid, res = fut.result()
                    counters["calls"] += len(PERMUTATIONS)
                except Exception as e:  # noqa: BLE001
                    counters["fails"] += 1
                    print(f"[severity_judge] FAILED one question ({type(e).__name__}: {e}); will retry on rerun")
                    continue
                row = {"id": qid, **res}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done[qid] = row
                if len(done) % progress_every == 0:
                    print(f"[severity_judge] {len(done)}/{len(records)} done")

    manifest.update({
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_calls": counters["calls"],
        "n_failures": counters["fails"],
    })
    with open(SEV_MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[severity_judge] wrote {len(done)} scores -> {out_path} "
          f"(calls={counters['calls']}, failures={counters['fails']})")
    return manifest


def load_records(smoke: bool = False) -> list[dict]:
    records = [json.loads(l) for l in open(ITEMS_V2_PATH)]
    if smoke:
        import random
        records = random.Random(SEED).sample(records, 3)
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="score 3 questions into data/severity_smoke/")
    args = ap.parse_args()
    recs = load_records(smoke=args.smoke)
    out = SEV_SMOKE_DIR / "severity_scores.jsonl" if args.smoke else SEV_SCORES_PATH
    run(recs, out_path=out)
