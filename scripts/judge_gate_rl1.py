"""RL 1 stage 1: judge cross-check — GLM (E2 rubric) vs Haiku medians on items_v2.

The Haiku 5.5 judge labels attached to data/final/items_v2.jsonl were never
compared against our validated GLM E2 pipeline. RL 1's reward is built from
those labels, so before training we re-judge a small stratified sample with
GLM and compare.

Sampling: 60 questions, 15 per pool, spread across the com_median levels
available in that pool (arc has almost no L4/L5; medqa has almost no L1).
Seeded (project SEED), cached + resumable (data/exp_rl1/gate/).

PRE-REGISTERED PASS CRITERIA (config_rl1, frozen before this run):
  within-1-level agreement (com) >= 0.80  AND  Spearman(com) >= 0.80.
Om statistics reported alongside (descriptive).

Writes: RL 1/gate_rl1.json  (verdict + full comparison table).
"""
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab.config import SEED  # noqa: E402
from critab.config_rl1 import (  # noqa: E402
    GATE_N, GATE_RHO_MIN, GATE_WITHIN1_MIN, RL1_DATA_DIR, RL1_RESULTS_DIR,
)
from critab.judge_exp2 import judge_pass, git_sha  # noqa: E402
from critab.config_exp2 import LEVEL_TO_BIN  # noqa: E402

ITEMS = RL1_DATA_DIR.parent / "final" / "items_v2.jsonl"
GATE_DIR = RL1_DATA_DIR / "gate"


def stratified_sample(rows: list[dict], per_pool: int = 15) -> list[dict]:
    by_pool = defaultdict(list)
    for r in rows:
        by_pool[r["pool"]].append(r)
    rng = random.Random(SEED)
    out = []
    for pool in sorted(by_pool):
        by_level = defaultdict(list)
        for r in by_pool[pool]:
            by_level[r["com_median"]].append(r)
        levels = sorted(by_level)
        picks = []
        i = 0
        while len(picks) < per_pool and any(by_level[l] for l in levels):
            l = levels[i % len(levels)]
            if by_level[l]:
                picks.append(by_level[l].pop(rng.randrange(len(by_level[l]))))
            i += 1
        out.extend(picks)
    return out


def judge_row(row: dict) -> dict:
    passes = [judge_pass(row["question"], i) for i in range(5)]
    coms = [p["com"] for p in passes]
    oms = [p["om"] for p in passes]
    com_med = int(sorted(coms)[2])
    om_med = int(sorted(oms)[2])
    return {"id": row["id"], "pool": row["pool"],
            "com_median_glm": com_med, "om_median_glm": om_med,
            "com_median_haiku": row["com_median"], "om_median_haiku": row["om_median"],
            "passes": passes}


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx and vy else float("nan")


def main():
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    cache = GATE_DIR / "judged.jsonl"
    done = {}
    if cache.exists():
        for line in open(cache):
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except json.JSONDecodeError:
                break

    items = [json.loads(l) for l in open(ITEMS)]
    sample = stratified_sample(items, per_pool=GATE_N // 4)
    todo = [r for r in sample if r["id"] not in done]
    print(f"[gate] {len(done)} cached, {len(todo)} to judge "
          f"(GLM {5} passes x {len(todo)} questions)")

    if todo:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(judge_row, r): r["id"] for r in todo}
            n = 0
            for fut in as_completed(futs):
                res = fut.result()
                done[res["id"]] = res
                with open(cache, "a") as f:
                    f.write(json.dumps(res) + "\n")
                n += 1
                if n % 10 == 0:
                    print(f"[gate] {n}/{len(todo)}")

    rows = [done[r["id"]] for r in sample]
    com_d = [abs(r["com_median_glm"] - r["com_median_haiku"]) for r in rows]
    om_d = [abs(r["om_median_glm"] - r["om_median_haiku"]) for r in rows]
    com_exact = sum(d == 0 for d in com_d) / len(rows)
    com_within1 = sum(d <= 1 for d in com_d) / len(rows)
    om_within1 = sum(d <= 1 for d in om_d) / len(rows)
    bin_agree = sum(LEVEL_TO_BIN[r["com_median_glm"]] == LEVEL_TO_BIN[r["com_median_haiku"]]
                    for r in rows) / len(rows)
    rho_com = spearman([r["com_median_glm"] for r in rows],
                       [r["com_median_haiku"] for r in rows])
    rho_om = spearman([r["om_median_glm"] for r in rows],
                      [r["om_median_haiku"] for r in rows])
    passed = com_within1 >= GATE_WITHIN1_MIN and rho_com >= GATE_RHO_MIN

    out = {
        "stage": "judge_gate_rl1",
        "git_sha": git_sha(),
        "n": len(rows),
        "criteria": {"within1_min": GATE_WITHIN1_MIN, "rho_min": GATE_RHO_MIN},
        "com_exact_agreement": com_exact,
        "com_within1": com_within1,
        "com_bin_agreement": bin_agree,
        "om_within1": om_within1,
        "spearman_com": rho_com,
        "spearman_om": rho_om,
        "passed": passed,
        "rows": rows,
    }
    with open(RL1_RESULTS_DIR / "gate_rl1.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[gate] com exact {com_exact:.3f} | within1 {com_within1:.3f} "
          f"(min {GATE_WITHIN1_MIN}) | bin {bin_agree:.3f} | rho {rho_com:.3f} "
          f"(min {GATE_RHO_MIN}) | om within1 {om_within1:.3f}")
    print(f"[gate] VERDICT: {'PASS' if passed else 'FAIL'} -> {RL1_RESULTS_DIR / 'gate_rl1.json'}")


if __name__ == "__main__":
    main()
