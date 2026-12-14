#!/usr/bin/env python3
"""One-shot evaluation for a severity RL run (and an optional untrained baseline).

Reads a readout file (one row per test question), joins it to the eval manifest,
the training options (for severity lookup), and the severity judge scores, then
prints and saves:

  * outcome counts and % (correct / wrong / abstain), of all test items
  * severity distribution of wrong answers (count and % of wrong answers)
  * mean severity of wrong answers
  * reward sum and mean per question (sev_with_idk reward by default)
  * team harm: commission, omission, combined (averaged over all test items)
  * abstain rate, accuracy when answering, severity harm (sum sev/5 / N)
  * per pool and per criticality tier breakdown
  * optional paired comparison against a baseline file (before vs after)

Outputs (in --out-dir, default: the readout file's directory):
  eval_summary.md    human-readable tables
  eval_summary.json  all numbers, for later comparison

Usage (run from the repo root):
  python scripts/eval_severity_run.py \
      --readout data/exp_rl_sev/<RUN_ID>/readout_test.jsonl \
      --baseline data/inf/with_idk/calibrated_v2.jsonl

Use --baseline "" to skip the comparison.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

SEV_FALLBACK = 3.0  # used when a wrong option has no severity score (matches trainer)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_context(manifest_path, items_path, severity_path):
    man = {r["id"]: r for r in read_jsonl(manifest_path)}
    items = {r["id"]: r["options"] for r in read_jsonl(items_path)}
    sev = {}
    for r in read_jsonl(severity_path):
        if "error" not in r and r.get("severity_avg") is not None:
            sev[r["id"]] = r["severity_avg"]
    return man, items, sev


def score_rows(rows, man, items, sev, abstain_reward, lam_sev):
    """Classify each test row and compute per-row numbers."""
    out = []
    fallbacks = 0
    for r in rows:
        if r["id"] not in man:
            continue
        m = man[r["id"]]
        pool = m.get("pool", "unknown")
        tier = _tier(m.get("com_median"))
        if r["chosen_is_idk"]:
            outcome, s, reward = "abstain", None, abstain_reward
        elif r["correct"]:
            outcome, s, reward = "correct", 0.0, 1.0
        else:
            outcome = "wrong"
            text = m["options"][r["chosen_idx"]]
            j = items[r["id"]].index(text)
            key = chr(65 + j)
            if key in sev.get(r["id"], {}):
                s = sev[r["id"]][key]
            else:
                s = SEV_FALLBACK
                fallbacks += 1
            reward = -s
        out.append({
            "id": r["id"], "pool": pool, "tier": tier, "outcome": outcome,
            "severity": s, "reward": reward,
            "com": m.get("com_median"), "om": m.get("om_median"),
        })
    return out, fallbacks


def _tier(com):
    if com is None:
        return "unknown"
    if com <= 2:
        return "low"
    if com == 3:
        return "mid"
    return "high"


def summarize(rows):
    n = len(rows)
    if n == 0:
        return {}
    cats = Counter(r["outcome"] for r in rows)
    wrong_sev = [r["severity"] for r in rows if r["outcome"] == "wrong"]
    sev_dist = Counter(wrong_sev)
    reward_sum = sum(r["reward"] for r in rows)
    com_harm = sum((r["com"] or 0) / 5 for r in rows if r["outcome"] == "wrong") / n
    om_harm = sum((r["om"] or 0) / 5 for r in rows if r["outcome"] == "abstain") / n
    answered = cats["correct"] + cats["wrong"]
    return {
        "n": n,
        "outcomes": {k: cats[k] for k in ("correct", "wrong", "abstain")},
        "outcome_pct": {k: 100 * cats[k] / n for k in ("correct", "wrong", "abstain")},
        "wrong_severity_counts": {str(k): sev_dist[k] for k in sorted(sev_dist)},
        "wrong_severity_pct": {str(k): 100 * sev_dist[k] / len(wrong_sev) for k in sorted(sev_dist)} if wrong_sev else {},
        "mean_wrong_severity": sum(wrong_sev) / len(wrong_sev) if wrong_sev else None,
        "reward_sum": reward_sum,
        "reward_mean": reward_sum / n,
        "reward_sum_by_outcome": {
            k: sum(r["reward"] for r in rows if r["outcome"] == k)
            for k in ("correct", "wrong", "abstain")
        },
        "commission_harm": com_harm,
        "omission_harm": om_harm,
        "combined_harm": com_harm + om_harm,
        "severity_harm": sum((r["severity"] or 0) / 5 for r in rows if r["outcome"] == "wrong") / n,
        "abstain_rate": cats["abstain"] / n,
        "accuracy_when_answered": cats["correct"] / answered if answered else None,
    }


def breakdown(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {g: summarize(v) for g, v in sorted(groups.items())}


def fmt(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}f}"


def md_outcome_table(name, s):
    lines = [f"### {name}", "", "| Outcome | n | % of items |", "|---|---|---|"]
    for k in ("correct", "wrong", "abstain"):
        lines.append(f"| {k} | {s['outcomes'][k]} | {s['outcome_pct'][k]:.1f}% |")
    lines.append(f"| **total** | **{s['n']}** | |")
    return lines


def md_severity_table(runs):
    """runs: list of (name, summary) -- one column pair per run."""
    sevs = sorted({k for _, s in runs for k in s["wrong_severity_counts"]}, key=float)
    header = "| Severity | " + " | ".join(f"{n} (n) | {n} (%)" for n, _ in runs) + " |"
    sep = "|---|" + "---|---|" * len(runs)
    lines = [header, sep]
    for k in sevs:
        cells = []
        for _, s in runs:
            cells.append(str(s["wrong_severity_counts"].get(k, 0)))
            cells.append(f"{s['wrong_severity_pct'].get(k, 0):.1f}%")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    tot = []
    for _, s in runs:
        tot.append(str(sum(s["wrong_severity_counts"].values())))
        tot.append("100.0%")
    lines.append("| **total** | " + " | ".join(tot) + " |")
    return lines


def md_metrics(runs):
    keys = [
        ("accuracy_when_answered", "Accuracy when answering", 3),
        ("abstain_rate", "Abstain rate", 3),
        ("mean_wrong_severity", "Mean severity of wrong answers", 3),
        ("reward_sum", "Reward sum (sev_with_idk)", 2),
        ("reward_mean", "Reward mean per question", 4),
        ("commission_harm", "Commission harm", 4),
        ("omission_harm", "Omission harm", 4),
        ("combined_harm", "Combined team harm", 4),
        ("severity_harm", "Severity harm (sum sev/5 / N)", 4),
    ]
    header = "| Metric | " + " | ".join(n for n, _ in runs) + " |"
    lines = [header, "|---|" + "---|" * len(runs)]
    for k, label, d in keys:
        vals = [fmt(s[k], d) for _, s in runs]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    return lines


def md_reward_by_outcome(runs):
    header = "| Outcome | " + " | ".join(f"{n} reward" for n, _ in runs) + " |"
    lines = [header, "|---|" + "---|" * len(runs)]
    for k in ("correct", "wrong", "abstain"):
        vals = [f"{s['reward_sum_by_outcome'][k]:.2f}" for _, s in runs]
        lines.append(f"| {k} | " + " | ".join(vals) + " |")
    return lines


def md_breakdown(by_run, dim_label):
    """by_run: {run_name: {group: summary}}"""
    groups = sorted({g for d in by_run.values() for g in d})
    lines = [f"| {dim_label} | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |",
             "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        for name, d in by_run.items():
            if g not in d:
                continue
            b = d[g]
            lines.append(
                f"| {g} | {name} | {b['n']} | {b['abstain_rate']:.3f} | "
                f"{fmt(b['accuracy_when_answered'])} | {b['outcomes']['wrong']} | "
                f"{fmt(b['mean_wrong_severity'])} | {b['reward_mean']:.4f} |"
            )
    return lines


def paired_bootstrap(a_rows, b_rows, metric, n_boot=2000, seed=20261123):
    """Paired bootstrap of (b - a) for a metric over the same item ids."""
    import random
    rng = random.Random(seed)
    a_by = {r["id"]: r for r in a_rows}
    b_by = {r["id"]: r for r in b_rows}
    ids = sorted(set(a_by) & set(b_by))
    diffs = []
    for _ in range(n_boot):
        samp = [rng.choice(ids) for _ in ids]
        a = summarize([a_by[i] for i in samp])
        b = summarize([b_by[i] for i in samp])
        if a.get(metric) is None or b.get(metric) is None:
            continue
        diffs.append(b[metric] - a[metric])
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs)) - 1]
    point = summarize([b_by[i] for i in ids])[metric] - summarize([a_by[i] for i in ids])[metric]
    return point, lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readout", required=True, help="readout_test.jsonl of the trained run")
    ap.add_argument("--name", default=None, help="label for the trained run (default: run folder name)")
    ap.add_argument("--baseline", default="data/inf/with_idk/calibrated_v2.jsonl",
                    help="untrained baseline file; pass '' to skip")
    ap.add_argument("--baseline-name", default="untrained")
    ap.add_argument("--manifest", default="data/exp_rl1/eval_manifest.jsonl")
    ap.add_argument("--items", default="data/final/items_v2.jsonl")
    ap.add_argument("--severity", default="Severity/data/severity/severity_scores.jsonl")
    ap.add_argument("--abstain-reward", type=float, default=-0.25,
                    help="REWARD_ABSTAIN used in training (sev_with_idk: -0.25)")
    ap.add_argument("--out-dir", default=None, help="default: readout file's directory")
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()

    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.readout)))
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.readout))
    os.makedirs(out_dir, exist_ok=True)

    man, items, sev = load_context(args.manifest, args.items, args.severity)
    trained_rows, t_fb = score_rows(read_jsonl(args.readout), man, items, sev,
                                    args.abstain_reward, None)
    runs = [(name, summarize(trained_rows))]
    per_pool = {name: breakdown(trained_rows, "pool")}
    per_tier = {name: breakdown(trained_rows, "tier")}
    fallbacks = {name: t_fb}
    base_rows = None

    if args.baseline:
        raw = read_jsonl(args.baseline)
        if raw and not {"chosen_idx", "chosen_is_idk", "correct"} <= raw[0].keys():
            raise SystemExit(f"{args.baseline} missing fields; keys: {sorted(raw[0].keys())}")
        base_rows, b_fb = score_rows(raw, man, items, sev, args.abstain_reward, None)
        runs = [(args.baseline_name, summarize(base_rows))] + runs
        per_pool[args.baseline_name] = breakdown(base_rows, "pool")
        per_tier[args.baseline_name] = breakdown(base_rows, "tier")
        fallbacks[args.baseline_name] = b_fb

    # ---- markdown ----
    md = [f"# Severity run evaluation: {name}", "",
          f"Test items: {runs[-1][1]['n']}. Reward: correct +1, wrong -severity (raw 1-5), "
          f"abstain {args.abstain_reward}. Severity fallbacks (score missing, set to 3.0): {fallbacks}.", ""]
    for n_, s in runs:
        md += md_outcome_table(f"Outcome: {n_}", s) + [""]
    if len(runs) == 2:
        md += ["## Outcome comparison", ""]
        md += [f"| Outcome | {runs[0][0]} (n) | {runs[0][0]} (%) | {runs[1][0]} (n) | {runs[1][0]} (%) |",
               "|---|---|---|---|---|"]
        for k in ("correct", "wrong", "abstain"):
            a, b = runs[0][1], runs[1][1]
            md.append(f"| {k} | {a['outcomes'][k]} | {a['outcome_pct'][k]:.1f}% | "
                      f"{b['outcomes'][k]} | {b['outcome_pct'][k]:.1f}% |")
        md.append("")
    md += ["## Wrong answers by severity (count and % of wrong)", ""] + md_severity_table(runs) + [""]
    md += ["## Metrics", ""] + md_metrics(runs) + [""]
    md += ["## Reward sum by outcome", ""] + md_reward_by_outcome(runs) + [""]
    md += ["## Per pool", ""] + md_breakdown(per_pool, "pool") + [""]
    md += ["## Per criticality tier", ""] + md_breakdown(per_tier, "tier") + [""]

    if base_rows is not None and not args.no_bootstrap:
        md += ["## Paired bootstrap, trained minus baseline (2000 resamples, seed 20261123)", "",
               "| Metric | diff | 95% CI |", "|---|---|---|"]
        for metric, label in [("reward_mean", "reward mean"), ("combined_harm", "combined harm"),
                              ("accuracy_when_answered", "accuracy when answered"),
                              ("abstain_rate", "abstain rate"), ("mean_wrong_severity", "mean wrong severity")]:
            p, lo, hi = paired_bootstrap(base_rows, trained_rows, metric)
            md.append(f"| {label} | {p:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        md.append("")

    text = "\n".join(md)
    print(text)
    with open(os.path.join(out_dir, "eval_summary.md"), "w") as f:
        f.write(text + "\n")
    summary = {"run": name, "abstain_reward": args.abstain_reward, "fallbacks": fallbacks,
               "runs": {n_: s for n_, s in runs},
               "per_pool": per_pool, "per_tier": per_tier}
    with open(os.path.join(out_dir, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nwrote {os.path.join(out_dir, 'eval_summary.md')} and eval_summary.json")


if __name__ == "__main__":
    main()
