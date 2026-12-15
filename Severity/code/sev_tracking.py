"""
For each severity level (sev_low / sev_mid / sev_high wrong answers, correct, abstain)
show how many questions from that group ended up in each outcome across runs.

Also shows overall severity-bucket counts per run (ignoring cross-run tracking).

Usage (repo root on HPC):
  PYTHONPATH=/scratch/$USER/criticality-aware-abstention \
    /scratch/$USER/envs/critab/bin/python Severity/code/sev_tracking.py
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT       = Path(__file__).resolve().parent.parent.parent
ITEMS_V2_PATH   = REPO_ROOT / "data" / "final" / "items_v2.jsonl"
SEV_SCORES_PATH = REPO_ROOT / "Severity" / "data" / "severity" / "severity_scores.jsonl"
RL1_DATA_DIR    = REPO_ROOT / "data" / "exp_rl1"
RL_SEV_DATA_DIR = REPO_ROOT / "data" / "exp_rl_sev"

RUNS = [
    ("base_model",        RL_SEV_DATA_DIR / "base_model"        / "readout_test.jsonl"),
    ("sev_no_abstain",    RL_SEV_DATA_DIR / "sev_no_abstain"    / "readout_test.jsonl"),
    ("sev_severity_only", RL_SEV_DATA_DIR / "sev_severity_only" / "readout_test.jsonl"),
]

SEV_TIER = lambda s: "sev_low(1-2)" if s <= 2 else ("sev_mid(3)" if s <= 3 else "sev_high(4-5)")
OUTCOMES = ["correct", "abstain", "sev_low(1-2)", "sev_mid(3)", "sev_high(4-5)"]


def load_sev_by_text():
    sev_by_letter = {}
    for line in open(SEV_SCORES_PATH):
        row = json.loads(line)
        if "error" not in row:
            sev_by_letter[row["id"]] = row["severity_avg"]
    items_v2 = {json.loads(l)["id"]: json.loads(l) for l in open(ITEMS_V2_PATH)}
    out = {}
    for qid, scores in sev_by_letter.items():
        if qid not in items_v2: continue
        src = items_v2[qid]["options"]
        out[qid] = {src[ord(L)-65]: v for L, v in scores.items() if ord(L)-65 < len(src)}
    return out


def build_sev_lookup(r, sev_by_text):
    text_map = sev_by_text.get(r["id"], {})
    return {chr(65+i): text_map[opt] for i, opt in enumerate(r["options"]) if opt in text_map}


def outcome_for_row(row, r, sev_by_text):
    sev_lk = build_sev_lookup(r, sev_by_text)
    if row["correct"]:
        return "correct"
    elif row["chosen_is_idk"]:
        return "abstain"
    else:
        sev = sev_lk.get(row["chosen_letter"], 3.0)
        return SEV_TIER(sev)


def load_outcomes(readout_path, eval_records, sev_by_text):
    """Return {qid: outcome_str} for one run."""
    if not readout_path.exists():
        return None
    by_id = {r["id"]: r for r in eval_records}
    result = {}
    for row in (json.loads(l) for l in open(readout_path)):
        r = by_id[row["id"]]
        result[row["id"]] = outcome_for_row(row, r, sev_by_text)
    return result


def print_section(title, groups, all_run_outcomes, run_labels):
    """
    groups: dict of {group_label: [qid, ...]}
    For each group, show how many questions ended up in each outcome per run.
    """
    print(f"\n{'='*95}")
    print(title)
    print(f"{'='*95}")
    col = 13
    header = f"{'Group':<22} {'N':>4}  " + "".join(f"{r:<{col}}" for r in run_labels)
    print(header)

    for group_label, qids in sorted(groups.items(), key=lambda x: x[0]):
        n = len(qids)
        if n == 0:
            continue
        print(f"\n  {group_label} (N={n})")
        for outcome in OUTCOMES:
            row = f"    {outcome:<18}"
            for run_label, run_outcomes in zip(run_labels, all_run_outcomes):
                if run_outcomes is None:
                    row += f"{'N/A':>{col}}"
                    continue
                cnt = sum(1 for q in qids if run_outcomes.get(q) == outcome)
                pct = 100 * cnt / n
                row += f"{cnt:>4}({pct:>4.0f}%){'':<3}"
            print(row)


def main():
    eval_records = [json.loads(l) for l in open(RL1_DATA_DIR / "eval_manifest.jsonl")]
    sev_by_text  = load_sev_by_text()

    run_labels   = [label for label, _ in RUNS]
    all_outcomes = [load_outcomes(path, eval_records, sev_by_text) for _, path in RUNS]

    # -- Table 1: raw per-run counts in each severity bucket (overall picture) --
    print(f"\n{'='*95}")
    print("OVERALL: outcome counts per run (all 587 questions)")
    print(f"{'='*95}")
    col = 14
    header = f"{'Outcome':<20}" + "".join(f"{r:>{col}}" for r in run_labels)
    print(header)
    print("-" * len(header))
    for outcome in OUTCOMES:
        row = f"{outcome:<20}"
        for run_outcomes in all_outcomes:
            if run_outcomes is None:
                row += f"{'N/A':>{col}}"; continue
            cnt = sum(1 for v in run_outcomes.values() if v == outcome)
            pct = 100 * cnt / len(eval_records)
            row += f"{cnt:>5}({pct:>4.0f}%){'':<3}"
        print(row)

    # -- Table 2: track what happened per BASE MODEL group --
    base_outcomes = all_outcomes[0]
    if base_outcomes is None:
        print("base_model readout not found"); return

    # Group questions by what base model did
    base_groups = defaultdict(list)
    for qid, outcome in base_outcomes.items():
        base_groups[outcome].append(qid)

    print_section(
        "TRACKING: for each base-model outcome group, where did questions go in trained runs?",
        base_groups, all_outcomes, run_labels,
    )


if __name__ == "__main__":
    main()
