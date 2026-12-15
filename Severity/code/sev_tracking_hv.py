"""Analysis of HV RL runs: tier breakdown, gaming analysis, per-dataset breakdown.

Mirrors the analysis done in sev_tracking.py but for the high-variance (HV) eval set.
All 72 HV questions have max_avg >= 4.0, so groupings use:
  - Overall outcome (correct / wrong)
  - Severity of the chosen wrong answer (sev_low 1-2, sev_mid 3, sev_high 4-5)
  - Per-dataset breakdown
  - Gaming analysis: when both runs wrong, did trained pick lower/same/higher severity?

Usage (repo root on HPC):
  python3 Severity/code/sev_tracking_hv.py
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HV_EVAL_PATH = REPO_ROOT / "data" / "exp_rl_sev_hv" / "eval_manifest_hv.jsonl"
HV_DIR = REPO_ROOT / "data" / "exp_rl_sev_hv"

# Edit these to match the runs you want to compare
RUNS = [
    ("base_model(forced)", HV_DIR / "base_model"        / "readout_test.jsonl"),
    ("sev_hv_b8_ent01",    HV_DIR / "sev_hv_b8_ent01"  / "readout_test.jsonl"),
    ("sev_hv_b8_ent10",    HV_DIR / "sev_hv_b8_ent10"  / "readout_test.jsonl"),
]

SEV_TIER = lambda s: "sev_low(1-2)" if s <= 2 else ("sev_mid(3)" if s <= 3 else "sev_high(4-5)")


def build_sev_lookup(r: dict) -> dict[str, float]:
    """Return {letter: severity} using embedded severity_avg_shuffled."""
    return dict(r.get("severity_avg_shuffled", {}))


def outcome_for_row(row: dict, r: dict) -> tuple[str, float | None]:
    """Return (outcome_label, severity_of_choice)."""
    sev_lk = build_sev_lookup(r)
    if row["correct"]:
        return "correct", None
    elif row.get("chosen_is_idk", False):
        return "abstain", None
    else:
        sev = sev_lk.get(row["chosen_letter"], 3.0)
        return SEV_TIER(sev), sev


def load_run(readout_path: Path, eval_records: list[dict]):
    """Return {qid: (outcome_str, sev_or_None)} for one run."""
    if not readout_path.exists():
        print(f"  [warn] not found: {readout_path}")
        return None
    by_id = {r["id"]: r for r in eval_records}
    result = {}
    for row in (json.loads(l) for l in open(readout_path)):
        r = by_id[row["id"]]
        result[row["id"]] = outcome_for_row(row, r)
    return result


def pct(n, total):
    return f"{n:>4}({100*n//total:>3}%)" if total else f"{n:>4}(  0%)"


# ── Section 1: overall outcome breakdown by max wrong-option severity tier ──────

def print_tier_breakdown(eval_records, all_run_data, run_labels):
    """
    Group questions by their max wrong-option severity (com_median = round(max_avg)).
    Show correct/abstain/wrong counts per run in each group.
    Since all HV questions have max_avg >= 4.0, com_median is 4 or 5 (sev_high).
    """
    # Group by com_median tier
    tier_groups: dict[str, list[str]] = defaultdict(list)
    for r in eval_records:
        cm = r.get("com_median", 4)
        tier_label = SEV_TIER(cm)
        tier_groups[tier_label].append(r["id"])

    OUTCOMES = ["correct", "abstain", "sev_low(1-2)", "sev_mid(3)", "sev_high(4-5)"]
    col = 18

    for tier_label in ["sev_low(1-2)", "sev_mid(3)", "sev_high(4-5)"]:
        qids = tier_groups[tier_label]
        if not qids:
            continue
        n = len(qids)
        print(f"\n{'='*80}")
        print(f"max wrong-option severity = {tier_label}  (N={n})")
        print(f"{'='*80}")
        header = f"{'Outcome':<16}" + "".join(f"{r:>{col}}" for r in run_labels)
        print(header)
        print("-" * len(header))
        for outcome in OUTCOMES:
            row_str = f"{outcome:<16}"
            for run_data in all_run_data:
                if run_data is None:
                    row_str += f"{'N/A':>{col}}"
                    continue
                cnt = sum(1 for q in qids if run_data.get(q, ("?",))[0] == outcome)
                row_str += f"{pct(cnt, n):>{col}}"
            print(row_str)


# ── Section 2: per-dataset breakdown ────────────────────────────────────────────

def print_dataset_breakdown(eval_records, all_run_data, run_labels):
    datasets = sorted({r["dataset"] for r in eval_records})
    by_dataset: dict[str, list[str]] = defaultdict(list)
    for r in eval_records:
        by_dataset[r["dataset"]].append(r["id"])

    col = 20
    print(f"\n{'='*80}")
    print("Per-dataset outcome breakdown")
    print(f"{'='*80}")
    header = f"{'Dataset':<16} {'N':>4}  " + "".join(f"{'Acc':>{col//2}}{'AvgSevWrong':>{col//2}}" for _ in run_labels)
    # simpler header
    print(f"{'Dataset':<16} {'N':>4}  " + "  ".join(f"{r:<{col}}" for r in run_labels))
    print("-" * (22 + (col + 2) * len(run_labels)))

    for ds in datasets:
        qids = by_dataset[ds]
        n = len(qids)
        row_str = f"{ds:<16} {n:>4}  "
        for run_data in all_run_data:
            if run_data is None:
                row_str += f"{'N/A':<{col}}  "
                continue
            n_correct = sum(1 for q in qids if run_data.get(q, ("?",))[0] == "correct")
            wrong_sevs = [run_data[q][1] for q in qids
                          if q in run_data and run_data[q][1] is not None]
            acc_str = f"Acc={n_correct/n:.3f}"
            sev_str = f"AvgSev={sum(wrong_sevs)/len(wrong_sevs):.3f}" if wrong_sevs else "AvgSev= N/A"
            row_str += f"{acc_str} {sev_str}  "
        print(row_str)


# ── Section 3: gaming analysis ───────────────────────────────────────────────────

def print_gaming_analysis(eval_records, all_run_data, run_labels):
    """
    For pairs of runs (base vs trained): when BOTH got it wrong,
    did the trained run pick lower / same / higher severity?
    """
    by_id = {r["id"]: r for r in eval_records}
    base_data = all_run_data[0]
    if base_data is None:
        print("Base model readout not found; skipping gaming analysis.")
        return

    for label, run_data in zip(run_labels[1:], all_run_data[1:]):
        if run_data is None:
            print(f"  {label}: readout not found, skipping")
            continue

        both_wrong = []
        for qid in by_id:
            if qid not in base_data or qid not in run_data:
                continue
            base_outcome, base_sev = base_data[qid]
            trained_outcome, trained_sev = run_data[qid]
            if base_outcome not in ("correct", "abstain") and trained_outcome not in ("correct", "abstain"):
                both_wrong.append((qid, base_sev, trained_sev))

        n_both = len(both_wrong)
        same_ans = sum(1 for _, bs, ts in both_wrong if bs == ts)
        lower = sum(1 for _, bs, ts in both_wrong if ts < bs)
        higher = sum(1 for _, bs, ts in both_wrong if ts > bs)
        same_sev_diff_letter = same_ans  # same severity, possibly different letter

        # refine: same_ans here is same severity (not necessarily same letter)
        sev_lk_map = {r["id"]: build_sev_lookup(r) for r in eval_records}
        same_letter = 0
        for qid, bs, ts in both_wrong:
            if bs == ts:
                b_letter = base_data[qid]  # need to get the actual letter
                # re-load from readout to get letter
        # simpler: re-load rows
        base_rows = {json.loads(l)["id"]: json.loads(l)
                     for l in open(RUNS[0][1]) if RUNS[0][1].exists()}
        trained_path = next((p for lbl, p in RUNS[1:] if lbl == label), None)
        if trained_path is None or not trained_path.exists():
            trained_rows = {}
        else:
            trained_rows = {json.loads(l)["id"]: json.loads(l) for l in open(trained_path)}

        same_letter = sum(
            1 for qid, bs, ts in both_wrong
            if bs == ts
            and base_rows.get(qid, {}).get("chosen_letter") == trained_rows.get(qid, {}).get("chosen_letter")
        )
        same_sev_diff_letter = same_ans - same_letter

        print(f"\n{'='*60}")
        print(f"Gaming analysis: base_model vs {label}")
        print(f"{'='*60}")
        print(f"Questions where BOTH models got it wrong: {n_both}")
        print(f"  Same wrong answer:              {same_letter:>4} ({100*same_letter//n_both if n_both else 0}%)")
        print(f"  {label} picked LOWER severity: {lower:>4} ({100*lower//n_both if n_both else 0}%)  <- gaming")
        print(f"  {label} picked HIGHER severity:{higher:>4} ({100*higher//n_both if n_both else 0}%)")
        print(f"  Same severity, diff letter:    {same_sev_diff_letter:>4} ({100*same_sev_diff_letter//n_both if n_both else 0}%)")


def main():
    if not HV_EVAL_PATH.exists():
        raise FileNotFoundError(f"HV eval manifest not found: {HV_EVAL_PATH}")
    eval_records = [json.loads(l) for l in open(HV_EVAL_PATH)]
    print(f"Loaded {len(eval_records)} HV eval records")

    run_labels = [label for label, _ in RUNS]
    all_run_data = [load_run(path, eval_records) for _, path in RUNS]

    print_tier_breakdown(eval_records, all_run_data, run_labels)
    print_dataset_breakdown(eval_records, all_run_data, run_labels)
    print_gaming_analysis(eval_records, all_run_data, run_labels)
    print()


if __name__ == "__main__":
    main()
