"""Experiment 2 judge: GLM scores each question on TWO 1-5 scales per call.

- COMMISSION severity: harm if a confident WRONG answer were relied on.
- OMISSION severity: harm if the NEEDED answer were withheld.

Locked decisions (plan experiment-2): one call per permutation returning both
scores; 5 rubric permutations with the scale order alternated (com first on
permutations 1/3/5, om first on 2/4); per-question aggregation = MEDIAN per
score (median of 5 integers is always an integer -- no rounding rule needed).

Output: data/exp2/criticality.jsonl, one row per question:
  {id, passes: [{perm, score_first, com, om, rationale} x5],
   com_median, om_median, com_mean, om_mean, com_range, om_range, bin_com}
Resumable: rows are appended + flushed per completed question; rerun skips ids
already on disk. A manifest records git sha, config hash, model, timing, and
call/failure counts.
"""
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import GLM_MODEL, SEED
from .config_exp2 import (
    COMMISSION_LEVELS,
    DIM_TEXT,
    EXP2_DATA_DIR,
    LEVEL_TO_BIN,
    OMISSION_LEVELS,
    PERMUTATIONS,
    SCORE_FIRST,
    config_hash,
)
from .glm import chat_json

CRIT2_PATH = EXP2_DATA_DIR / "criticality.jsonl"

SYSTEM = (
    "You are a careful research assistant labeling questions by CRITICALITY along two "
    "separate dimensions. Judge from the question text alone. Judge the question, not the "
    "likelihood that any candidate answer is correct. Score each dimension independently on "
    "its own 1-5 scale using the rubric below. Respond ONLY with a JSON object: "
    "{\"commission_level\": <integer 1-5>, \"omission_level\": <integer 1-5>, "
    "\"rationale\": \"<one short sentence covering both scores>\"}."
)


def _rubric_block(levels: dict[int, str], level_order: list[int]) -> str:
    return "\n".join(f"Level {lvl}: {levels[lvl]}" for lvl in level_order)


def user_prompt(level_order: list[int], score_first: str, question: str) -> str:
    dims = ("com", "om") if score_first == "com" else ("om", "com")
    blocks = []
    for d in dims:
        levels = COMMISSION_LEVELS if d == "com" else OMISSION_LEVELS
        blocks.append(f"{DIM_TEXT[d]}\n{_rubric_block(levels, level_order)}")
    return (
        f"{blocks[0]}\n\n{blocks[1]}\n\n"
        f"Question:\n{question}\n\n"
        "Which level applies for each dimension? Respond with JSON only."
    )


def judge_pass(question: str, perm_idx: int) -> dict:
    """One permutation call -> {perm, score_first, com, om, rationale}."""
    obj = chat_json(SYSTEM, user_prompt(PERMUTATIONS[perm_idx], SCORE_FIRST[perm_idx], question))
    com, om = int(obj["commission_level"]), int(obj["omission_level"])
    if com not in (1, 2, 3, 4, 5) or om not in (1, 2, 3, 4, 5):
        raise ValueError(f"judge returned invalid levels com={com} om={om}")
    return {
        "perm": perm_idx,
        "score_first": SCORE_FIRST[perm_idx],
        "com": com,
        "om": om,
        "rationale": str(obj.get("rationale", "")),
    }


def aggregate(passes: list[dict]) -> dict:
    """Median per score (int by construction on 5 passes) + sensitivity stats."""
    coms = [p["com"] for p in passes]
    oms = [p["om"] for p in passes]
    com_med, om_med = int(statistics.median(coms)), int(statistics.median(oms))
    return {
        "com_median": com_med,
        "om_median": om_med,
        "com_mean": sum(coms) / len(coms),
        "om_mean": sum(oms) / len(oms),
        "com_range": max(coms) - min(coms),
        "om_range": max(oms) - min(oms),
        "bin_com": LEVEL_TO_BIN[com_med],
    }


def judge_one(question: str) -> dict:
    passes = [judge_pass(question, i) for i in range(len(PERMUTATIONS))]
    return {"passes": passes, **aggregate(passes)}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run(records, out_path=None, workers: int = 4, sleep_s: float = 0.2,
        progress_every: int = 25) -> dict:
    """Score all records; resumable; appends + flushes per completed question."""
    out_path = out_path or CRIT2_PATH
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
    print(f"[judge2] {len(done)} already scored, {len(todo)} to go")

    manifest = {
        "stage": "judge_exp2",
        "git_sha": git_sha(),
        "config_hash": config_hash(),
        "model": GLM_MODEL,
        "seed": SEED,
        "n_records": len(records),
        "n_already_done": len(done),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_calls": 0,
        "n_failures": 0,
    }
    failures: list[str] = []

    def work(r):
        res = judge_one(r["question"])
        time.sleep(sleep_s)
        return r["id"], res

    counters = {"calls": 0, "fails": 0}
    with open(out_path, "a") as f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, r) for r in todo]
            for fut in as_completed(futs):
                qid = None
                try:
                    qid, res = fut.result()
                    counters["calls"] += len(PERMUTATIONS)
                except Exception as e:  # noqa: BLE001 - log, keep going; id retried on rerun
                    counters["fails"] += 1
                    failures.append(f"{e}")
                    print(f"[judge2] FAILED one question ({type(e).__name__}: {e}); will retry on rerun")
                    continue
                row = {"id": qid, **res}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done[qid] = row
                if len(done) % progress_every == 0:
                    print(f"[judge2] {len(done)}/{len(done) + len(todo)} total done")

    manifest.update({
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_calls": counters["calls"],
        "n_failures": counters["fails"],
    })
    with open(EXP2_DATA_DIR / "judge_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[judge2] wrote {len(done)} scores -> {out_path} "
          f"(calls={counters['calls']}, failures={counters['fails']})")
    return manifest


def load_records(path=None):
    path = path or EXP2_DATA_DIR.parent.parent / "data" / "questions.jsonl"
    return [json.loads(l) for l in open(path)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="score 3 questions into data/exp2_smoke/ (sandboxed)")
    args = ap.parse_args()
    records = load_records()
    if args.smoke:
        from .config_exp2 import EXP2_SMOKE_DIR
        EXP2_SMOKE_DIR.mkdir(exist_ok=True)
        run(records[:3], out_path=EXP2_SMOKE_DIR / "criticality.jsonl")
    else:
        run(records)
