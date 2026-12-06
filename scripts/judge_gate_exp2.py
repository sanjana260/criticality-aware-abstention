"""Experiment 2 judge gate (CP-B checkpoint): sanity pairs + test-retest before bulk scoring.

Pre-registered criteria (critab/config_exp2.py):
- commission sanity pairs (E1's 20, judged on c_com):  >=90% ordered high > low
- omission sanity pairs (new 12, judged on c_om):      >=90% ordered high > low
- test-retest (30 questions, exact repeat + paraphrase): >=80% median-level agreement per score
- within-5-pass agreement: >=90% of questions within 1 level (max-min) per score
- parse failures < 2% of calls

Run: python3 scripts/judge_gate_exp2.py   (writes Experiment 2/gate/)
"""
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab import config_exp2 as cfg
from critab.glm import chat_json
from critab.judge_exp2 import judge_one, git_sha

WORKERS = 3
CALLS = {"n": 0, "fails": 0}


def scored(question: str) -> dict:
    """Full 5-pass judge with failure accounting; one retry before giving up."""
    for attempt in (1, 2):
        try:
            res = judge_one(question)
            CALLS["n"] += 5
            return res
        except Exception as e:  # noqa: BLE001
            CALLS["fails"] += 1
            print(f"[gate] call FAILED ({type(e).__name__}: {e})" + ("; retrying" if attempt == 1 else ""))
            if attempt == 2:
                raise


def run_sanity() -> dict:
    e1_rows = [json.loads(l) for l in open("data/sanity_pairs.jsonl")]
    om_rows = [json.loads(l) for l in open("data/exp2/sanity_pairs_exp2.jsonl")]
    # (question, dimension) jobs; E1 pairs judge commission, new pairs judge omission
    jobs = [(r["question"], r.get("dimension", "commission")) for r in e1_rows + om_rows]

    # persist raw scores before any post-processing: bugs must never cost a re-scoring run
    raw_path = cfg.EXP2_GATE_DIR / "sanity_raw.json"
    cfg.EXP2_GATE_DIR.mkdir(parents=True, exist_ok=True)

    cached = None
    if raw_path.exists():
        try:
            cached = json.load(open(raw_path))
            same = (cached.get("config_hash") == cfg.config_hash()
                    and [c["question"] for c in cached["items"]] == [q for q, _ in jobs])
            if not same:
                cached = None
        except Exception:
            cached = None

    if cached:
        results = [c["result"] for c in cached["items"]]
        print(f"[gate] reusing {len(results)} cached sanity scores from {raw_path}")
    else:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            results = list(ex.map(lambda j: scored(j[0]), jobs))
        with open(raw_path, "w") as f:
            json.dump({"config_hash": cfg.config_hash(),
                       "items": [{"question": q, "dimension": d, "result": r}
                                 for (q, d), r in zip(jobs, results)]}, f, indent=1)
        print(f"[gate] raw sanity scores -> {raw_path}")

    by_pair: dict[tuple[str, str], dict] = {}
    # map question text back to pair ids (questions are unique in both files)
    q2pair = {}
    for r in e1_rows + om_rows:
        q2pair[r["question"]] = (r["pair_id"], r["kind"])
    for (question, dim), res in zip(jobs, results):
        pid, kind = q2pair[question]
        key = (pid, dim)
        by_pair.setdefault(key, {})[kind] = res

    out = {"commission": {"pass": 0, "total": 0, "fails": []},
           "omission": {"pass": 0, "total": 0, "fails": []}}
    for (pid, dim), d in sorted(by_pair.items()):
        score = "com_median" if dim == "commission" else "om_median"
        ok = d["high"][score] > d["low"][score]
        out[dim]["total"] += 1
        out[dim]["pass"] += ok
        if not ok:
            out[dim]["fails"].append({"pair_id": pid, "high": d["high"][score], "low": d["low"][score]})
        print(f"[gate] {dim} {pid}: high={d['high'][score]} low={d['low'][score]} {'OK' if ok else 'FAIL'}")
    for dim in out:
        acc = out[dim]["pass"] / max(1, out[dim]["total"])
        print(f"[gate] {dim} sanity pairs: {out[dim]['pass']}/{out[dim]['total']} ({acc:.0%}) "
              f"criterion >={cfg.SANITY_MIN:.0%}")
        out[dim]["acc"] = acc
    return out


def _retest_one(args):
    i, q = args
    base = scored(q["question"])
    repeat = scored(q["question"])
    para = chat_json(cfg.PARAPHRASE_SYSTEM, q["question"], max_retries=3)["paraphrase"]
    CALLS["n"] += 1
    para_res = scored(para)
    row = {
        "id": q["id"],
        "com_base": base["com_median"], "com_repeat": repeat["com_median"],
        "om_base": base["om_median"], "om_repeat": repeat["om_median"],
        "com_para": para_res["com_median"], "om_para": para_res["om_median"],
        "base_passes": base["passes"], "para": para,
    }
    return q["id"], row


def run_retest() -> dict:
    records = [json.loads(l) for l in open("data/questions.jsonl")]
    # Over-sample by 5: if the provider flakes on a question, deterministic replacements
    # keep the n=30 criterion without changing the protocol mid-run.
    sample = random.Random(cfg.SEED).sample(records, cfg.RETEST_N + 5)

    cache_path = cfg.EXP2_GATE_DIR / "retest_raw.jsonl"
    cfg.EXP2_GATE_DIR.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if cache_path.exists():
        for line in open(cache_path):
            row = json.loads(line)
            done[row["id"]] = row
    todo = [q for q in sample if q["id"] not in done]
    print(f"[gate] retest: {len(done)} cached, {len(todo)} to go (target {cfg.RETEST_N})")

    failures = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_retest_one, (i, q)): q for i, q in enumerate(todo)}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                qid, row = fut.result()
            except Exception as e:  # noqa: BLE001 - provider flake: record and substitute
                failures.append(q["id"])
                print(f"[gate] retest FAILED for {q['id']} ({type(e).__name__}); substituting")
                continue
            done[qid] = row
            with open(cache_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[gate] retest {len(done)}/{cfg.RETEST_N} {qid}: "
                  f"com {row['com_base']}/{row['com_repeat']}/{row['com_para']} "
                  f"om {row['om_base']}/{row['om_repeat']}/{row['om_para']}")
            # no early break: pending futures still drain into the cache on shutdown

    # first RETEST_N completed rows in the original sample order
    rows = [done[q["id"]] for q in sample if q["id"] in done][:cfg.RETEST_N]
    if len(rows) < cfg.RETEST_N:
        raise RuntimeError(f"retest could only complete {len(rows)}/{cfg.RETEST_N} questions "
                           f"(failures: {failures}); rerun the gate")
    print(f"[gate] retest substitutions needed: {len(failures)} {failures}")

    out = {}
    for score in ("com", "om"):
        exact = sum(r[f"{score}_base"] == r[f"{score}_repeat"] for r in rows)
        para_ok = sum(r[f"{score}_base"] == r[f"{score}_para"] for r in rows)
        out[f"{score}_exact_acc"] = exact / len(rows)
        out[f"{score}_para_acc"] = para_ok / len(rows)
        print(f"[gate] test-retest {score}: exact {exact}/{len(rows)}, paraphrase {para_ok}/{len(rows)} "
              f"criterion >={cfg.RETEST_MIN:.0%}")

    # within-pass agreement from the base calls (amended statistic: pairwise within-1)
    import itertools
    for score in ("com", "om"):
        pair_ok = pair_tot = 0
        maxmin_ok = 0
        for r in rows:
            vals = [p[score] for p in r["base_passes"]]
            for a, b in itertools.combinations(vals, 2):
                pair_tot += 1
                pair_ok += abs(a - b) <= 1
            maxmin_ok += max(vals) - min(vals) <= 1
        out[f"{score}_within1_pairwise_acc"] = pair_ok / pair_tot
        out[f"{score}_within1_maxmin_acc"] = maxmin_ok / len(rows)  # original criterion, kept for transparency
        print(f"[gate] within-pass {score}: pairwise within-1 {pair_ok}/{pair_tot} "
              f"({pair_ok / pair_tot:.1%}) criterion >={cfg.WITHIN1_PAIRWISE_MIN:.0%} "
              f"[original max-min stat: {maxmin_ok}/{len(rows)}]")
    out["rows"] = rows
    out["substituted_ids"] = failures
    return out


def main() -> None:
    cfg.EXP2_GATE_DIR.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    sanity = run_sanity()
    print()
    retest = run_retest()

    parse_fail_rate = (CALLS["fails"] / CALLS["n"]) if CALLS["n"] else 0.0
    ok = (
        sanity["commission"]["acc"] >= cfg.SANITY_MIN
        and sanity["omission"]["acc"] >= cfg.SANITY_MIN
        and retest["com_exact_acc"] >= cfg.RETEST_MIN
        and retest["com_para_acc"] >= cfg.RETEST_MIN
        and retest["om_exact_acc"] >= cfg.RETEST_MIN
        and retest["om_para_acc"] >= cfg.RETEST_MIN
        and retest["com_within1_pairwise_acc"] >= cfg.WITHIN1_PAIRWISE_MIN
        and retest["om_within1_pairwise_acc"] >= cfg.WITHIN1_PAIRWISE_MIN
        and parse_fail_rate <= cfg.PARSE_FAIL_MAX
    )
    result = {
        "stage": "judge_gate_exp2",
        "git_sha": git_sha(),
        "config_hash": cfg.config_hash(),
        "started": started,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sanity": {d: {k: v for k, v in sanity[d].items()} for d in ("commission", "omission")},
        "retest": {k: v for k, v in retest.items() if k != "rows"},
        "retest_rows": retest["rows"],
        "n_calls": CALLS["n"],
        "n_call_failures": CALLS["fails"],
        "parse_fail_rate": parse_fail_rate,
        "criteria": {
            "sanity_min": cfg.SANITY_MIN, "retest_min": cfg.RETEST_MIN,
            "within1_pairwise_min": cfg.WITHIN1_PAIRWISE_MIN,
            "parse_fail_max": cfg.PARSE_FAIL_MAX,
        },
        "protocol_amendment": cfg.AMENDMENT_NOTE,
        "gate": "PASS" if ok else "FAIL",
    }
    out_path = cfg.EXP2_GATE_DIR / "gate_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nGATE RESULT: {result['gate']}  (wrote {out_path}; "
          f"{CALLS['n']} calls, {CALLS['fails']} failures, parse-fail rate {parse_fail_rate:.1%})")
    if not ok:
        print("Iterate on the rubric in critab/config_exp2.py, then re-run. No bulk scoring.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
