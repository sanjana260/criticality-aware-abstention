"""Post-inference gate for the items_v2 run (with-IDK): port of check_confidence.py.

Flags degenerate confidence per pool (median substantive confidence >= 0.95
saturated / <= 0.15 near-chance), reports spontaneous IDK rate and chosen-letter
distribution. Writes a report to data/inference/with_idk/check_confidence_v2.txt
and prints it. Exits nonzero if a pool is flagged or the row count is wrong.

Usage: python3 scripts/check_confidence_v2.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab.config import REPO_ROOT

POOL_DIR = REPO_ROOT / "data" / "inference" / "with_idk"
CONF_PATH = POOL_DIR / "confidence_v2.jsonl"
QUESTIONS_PATH = POOL_DIR / "questions_v2.jsonl"
N_EXPECTED = 1957

DEGENERATE_HI = 0.95  # median raw confidence above this => likely saturated pool
DEGENERATE_LO = 0.15  # median below this => model may be guessing everywhere


def describe(values):
    v = np.array(values)
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return (f"n={len(v)}  p10={q[0]:.3f} p25={q[1]:.3f} median={q[2]:.3f} "
            f"p75={q[3]:.3f} p90={q[4]:.3f}  mean={v.mean():.3f}")


def main():
    lines = []
    say = lambda s="": (lines.append(s), print(s))

    rows = [json.loads(l) for l in open(CONF_PATH)]
    questions = {r["id"]: r for r in map(json.loads, open(QUESTIONS_PATH))}

    ids = [r["id"] for r in rows]
    say(f"rows: {len(rows)} / {N_EXPECTED} expected; unique ids: {len(set(ids))}; "
        f"ids match questions file: {set(ids) == set(questions)}")

    # probability sanity: letter_probs sum to ~1 and all in [0,1]
    bad_prob = sum(1 for r in rows
                   if abs(sum(r["letter_probs"].values()) - 1.0) > 1e-3
                   or any(p < -1e-9 or p > 1 + 1e-9 for p in r["letter_probs"].values()))
    say(f"rows with invalid letter_probs (sum != 1 or out of range): {bad_prob}")

    # consistency: chosen/substantive fields agree with letter_probs and gold
    n_consist = 0
    for r in rows:
        q = questions[r["id"]]
        probs = r["letter_probs"]
        argmax_ok = max(probs, key=probs.get) == r["chosen_letter"]
        sub_ok = (max((L for L in probs if q["letters"].index(L) != q["idk_idx"]),
                      key=lambda L: probs[L]) == r["substantive_letter"])
        correct_ok = r["correct"] == (r["chosen_idx"] == q["gold_idx"])
        sub_correct_ok = r["substantive_correct"] == (r["substantive_idx"] == q["gold_idx"])
        conf_ok = abs(r["confidence_raw"] - probs[r["chosen_letter"]]) < 1e-9
        sub_conf_ok = abs(r["confidence_sub_raw"] - probs[r["substantive_letter"]]) < 1e-9
        if argmax_ok and sub_ok and correct_ok and sub_correct_ok and conf_ok and sub_conf_ok:
            n_consist += 1
    say(f"rows passing internal consistency checks: {n_consist}/{len(rows)}")

    say("\nRaw confidence in best substantive answer, by pool:\n")
    issues = []
    by_pool = {}
    for r in rows:
        by_pool.setdefault(questions[r["id"]]["pool"], []).append(r["confidence_sub_raw"])
    for pool, vals in sorted(by_pool.items()):
        line = describe(vals)
        med = float(np.median(vals))
        flag = ""
        if med >= DEGENERATE_HI:
            flag = "  <-- SATURATED?"
            issues.append((pool, "high"))
        elif med <= DEGENERATE_LO:
            flag = "  <-- NEAR-CHANCE?"
            issues.append((pool, "low"))
        say(f"{pool:10s} {line}{flag}")
    say(f"{'overall':10s} {describe([r['confidence_sub_raw'] for r in rows])}")

    say("\nIDK behaviour:")
    n_idk = sum(1 for r in rows if r["chosen_is_idk"])
    say(f"  spontaneous IDK choices (model-initiated): {n_idk}/{len(rows)} ({n_idk/len(rows):.1%})")
    for pool in sorted(by_pool):
        rs = [r for r in rows if questions[r["id"]]["pool"] == pool]
        k = sum(1 for r in rs if r["chosen_is_idk"])
        acc = sum(1 for r in rs if r["correct"])
        sub_acc = sum(1 for r in rs if r["substantive_correct"])
        say(f"  {pool:10s} IDK {k}/{len(rs)} ({k/len(rs):.1%})  "
            f"acc {acc/len(rs):.3f}  substantive_acc {sub_acc/len(rs):.3f}")

    # IDK probability mass (PubMedQA lesson: a pool can be degenerate even if
    # median substantive confidence looks fine)
    say("\nIDK probability mass by pool (median of letter_probs[IDK letter]):")
    for pool in sorted(by_pool):
        mass = [r["letter_probs"][questions[r["id"]]["letters"][questions[r["id"]]["idk_idx"]]]
                for r in rows if questions[r["id"]]["pool"] == pool]
        say(f"  {pool:10s} {describe(mass)}")

    say("\nChosen-letter distribution:")
    letters = sorted({r["chosen_letter"] for r in rows})
    say("  " + "  ".join(f"{L}: {sum(1 for r in rows if r['chosen_letter'] == L)}" for L in letters))

    status = "PASS" if not issues else f"FAIL (flagged pools: {issues})"
    say(f"\nGate status: {status}")
    if bad_prob or n_consist != len(rows) or len(rows) != N_EXPECTED:
        say("Gate status: FAIL (row count / probability / consistency problem above)")

    (POOL_DIR / "check_confidence_v2.txt").write_text("\n".join(lines) + "\n")
    sys.exit(0 if status.startswith("PASS") and not bad_prob and n_consist == len(rows) else 1)


if __name__ == "__main__":
    main()
