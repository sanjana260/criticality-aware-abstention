"""Post-run gate for no-IDK inference on items_v2.

Checks:
- Row count matches questions_v2.jsonl
- Per-pool confidence_raw distribution (flags median >=0.95 or <=0.15)
- Per-pool accuracy
- Answer-letter distribution (flags severe position bias)

Writes report to data/inf/no_idk/check_confidence_v2.txt and stdout.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
INF_DIR = REPO_ROOT / "data" / "inf" / "no_idk"


def load():
    questions = {r["id"]: r for r in map(json.loads, open(INF_DIR / "questions_v2.jsonl"))}
    conf_rows = [json.loads(l) for l in open(INF_DIR / "confidence_v2.jsonl")]
    return questions, conf_rows


def report(questions, conf_rows):
    lines = []

    def w(s=""):
        lines.append(s)
        print(s)

    w("=== check_confidence_v2 ===")
    w(f"questions_v2 : {len(questions)}")
    w(f"confidence_v2: {len(conf_rows)}")

    ids_q = set(questions.keys())
    ids_c = {r["id"] for r in conf_rows}
    missing = ids_q - ids_c
    extra = ids_c - ids_q
    if missing:
        w(f"MISSING ids ({len(missing)}): {list(missing)[:5]}")
    if extra:
        w(f"EXTRA ids ({len(extra)}): {list(extra)[:5]}")
    if not missing and not extra:
        w("id sets match ✓")

    # merge by pool
    by_pool: dict[str, list] = {}
    conf_map = {r["id"]: r for r in conf_rows}
    for qid, q in questions.items():
        if qid not in conf_map:
            continue
        c = conf_map[qid]
        p = q["pool"]
        by_pool.setdefault(p, []).append(c)

    w()
    w(f"{'pool':<12} {'n':>5} {'acc':>6} {'med_conf':>9} {'p10':>6} {'p90':>6}  flag")
    for pool, rows in sorted(by_pool.items()):
        confs = np.array([r["confidence_raw"] for r in rows])
        correct = np.array([r["correct"] for r in rows])
        med = float(np.median(confs))
        p10 = float(np.percentile(confs, 10))
        p90 = float(np.percentile(confs, 90))
        acc = float(correct.mean())
        flag = ""
        if med >= 0.95:
            flag = "SATURATED"
        elif med <= 0.15:
            flag = "NEAR-CHANCE"
        w(f"{pool:<12} {len(rows):>5} {acc:>6.3f} {med:>9.3f} {p10:>6.3f} {p90:>6.3f}  {flag}")

    # letter distribution (chosen_letter)
    w()
    w("chosen_letter distribution (all pools):")
    letter_counts = Counter(r["chosen_letter"] for r in conf_rows)
    total = len(conf_rows)
    for L, cnt in sorted(letter_counts.items()):
        pct = cnt / total * 100
        flag = " ← HIGH" if pct > 40 else ""
        w(f"  {L}: {cnt:>5} ({pct:5.1f}%){flag}")

    return "\n".join(lines)


def main():
    if not (INF_DIR / "confidence_v2.jsonl").exists():
        print("confidence_v2.jsonl not found — run inference first")
        sys.exit(1)
    questions, conf_rows = load()
    text = report(questions, conf_rows)
    out = INF_DIR / "check_confidence_v2.txt"
    out.write_text(text)
    print(f"\nreport written -> {out}")


if __name__ == "__main__":
    main()
