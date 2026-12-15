"""
Distribution analysis: correct / abstained / wrong-by-severity-tier
across base_model, sev_no_abstain, sev_severity_only.

Usage (repo root on HPC):
  PYTHONPATH=/scratch/$USER/criticality-aware-abstention \
    /scratch/$USER/envs/critab/bin/python Severity/code/dist_analysis.py
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ITEMS_V2_PATH  = REPO_ROOT / "data" / "items_v2.jsonl"
SEV_SCORES_PATH = REPO_ROOT / "data" / "severity_scores.jsonl"
RL1_DATA_DIR   = REPO_ROOT / "data" / "exp_rl1"
RL_SEV_DATA_DIR = REPO_ROOT / "data" / "exp_rl_sev"

CRIT_TIER = lambda m: "low" if m <= 2 else ("mid" if m == 3 else "high")
SEV_TIER  = lambda s: "sev_low(1-2)" if s <= 2 else ("sev_mid(3)" if s <= 3 else "sev_high(4-5)")

RUNS = [
    ("base_model",       RL_SEV_DATA_DIR / "base_model"       / "readout_test.jsonl"),
    ("sev_no_abstain",   RL_SEV_DATA_DIR / "sev_no_abstain"   / "readout_test.jsonl"),
    ("sev_severity_only",RL_SEV_DATA_DIR / "sev_severity_only"/ "readout_test.jsonl"),
]


def load_sev_by_text():
    sev_by_letter = {}
    for line in open(SEV_SCORES_PATH):
        row = json.loads(line)
        if "error" not in row:
            sev_by_letter[row["id"]] = row["severity_avg"]
    items_v2 = {json.loads(l)["id"]: json.loads(l) for l in open(ITEMS_V2_PATH)}
    out = {}
    for qid, scores in sev_by_letter.items():
        if qid not in items_v2:
            continue
        src = items_v2[qid]["options"]
        out[qid] = {src[ord(L)-65]: v for L, v in scores.items() if ord(L)-65 < len(src)}
    return out


def build_sev_lookup(r, sev_by_text):
    text_map = sev_by_text.get(r["id"], {})
    return {chr(65+i): text_map[opt] for i, opt in enumerate(r["options"]) if opt in text_map}


def analyse(readout_path, eval_records, sev_by_text):
    """Return counts[crit_tier][outcome] where outcome ∈ correct|abstain|sev_low|sev_mid|sev_high"""
    if not readout_path.exists():
        return None
    by_id = {r["id"]: r for r in eval_records}
    rows = [json.loads(l) for l in open(readout_path)]
    counts = {t: defaultdict(int) for t in ("low","mid","high","all")}
    for row in rows:
        r = by_id[row["id"]]
        ct = CRIT_TIER(r["com_median"])
        sev_lk = build_sev_lookup(r, sev_by_text)
        is_idk = row["chosen_is_idk"]
        correct = row["correct"]
        if correct:
            outcome = "correct"
        elif is_idk:
            outcome = "abstain"
        else:
            sev = sev_lk.get(row["chosen_letter"], 3.0)
            outcome = SEV_TIER(sev)
        counts[ct][outcome] += 1
        counts["all"][outcome] += 1
    return counts


OUTCOMES = ["correct", "abstain", "sev_low(1-2)", "sev_mid(3)", "sev_high(4-5)"]

def print_dist_table(all_counts, crit_tier):
    col_w = 15
    header = f"{'Run':<22}" + "".join(f"{o:>{col_w}}" for o in OUTCOMES)
    print(header)
    print("-" * len(header))
    for run_label, counts in all_counts:
        if counts is None:
            print(f"  {run_label:<20}  [not found]")
            continue
        c = counts.get(crit_tier, {})
        total = sum(c.values()) or 1
        row = f"{run_label:<22}"
        for o in OUTCOMES:
            n = c.get(o, 0)
            pct = 100 * n / total
            row += f"{n:>7}({pct:>4.0f}%){'':<2}"
        print(row)
    print()


def main():
    eval_records = [json.loads(l) for l in open(RL1_DATA_DIR / "eval_manifest.jsonl")]
    sev_by_text  = load_sev_by_text()

    all_counts = []
    for label, path in RUNS:
        c = analyse(path, eval_records, sev_by_text)
        all_counts.append((label, c))
        if c is None:
            print(f"[dist_analysis] {label}: readout not found, skipping")

    for tier in ("low", "mid", "high", "all"):
        print(f"\n{'='*80}")
        print(f"Criticality tier: {tier.upper()}")
        print(f"{'='*80}")
        print_dist_table(all_counts, tier)


if __name__ == "__main__":
    main()
