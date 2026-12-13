#!/usr/bin/env python3
"""Compare RL test readouts with no-RL baselines on the same test items.

Harm definitions follow critab/evaluate_gates.py:
  commission = mean over test of (com_median/5) for answered-and-wrong items
  omission   = mean over test of (om_median/5) for abstained items
  combined   = commission + omission
"""
import argparse
import json

import numpy as np

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    if spearmanr is not None:
        return float(spearmanr(x, y).correlation)
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def p_idk_of(row):
    # the "I don't know" option is always the last letter
    probs = row["letter_probs"]
    return probs[list(probs)[-1]]


def harm(abst, corr, com, om):
    answered_wrong = (~abst) & (~corr)
    comm = np.mean(answered_wrong * com / 5.0)
    omis = np.mean(abst * om / 5.0)
    return comm, omis, comm + omis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=PATH to a readout_test.jsonl")
    ap.add_argument("--base", required=True, help="data/inf/with_idk/calibrated_v2.jsonl")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="optional JSON summary path")
    args = ap.parse_args()

    base = {r["id"]: r for r in load_jsonl(args.base)}
    runs = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs[name] = {r["id"]: r for r in load_jsonl(path)}

    ids = list(next(iter(runs.values())))
    for name, rows in runs.items():
        assert set(rows) == set(ids), f"{name}: test ids differ from the other runs"
    assert set(ids) <= set(base), "test ids missing from the base file"

    b = [base[i] for i in ids]
    com = np.array([r["com_median"] for r in b], float)
    om = np.array([r["om_median"] for r in b], float)
    pool = np.array([r["pool"] for r in b])
    tier = np.where(com <= 2, "low", np.where(com == 3, "mid", "high"))

    systems = {
        "always answer (no RL)": (
            np.zeros(len(ids), bool),
            np.array([r["substantive_correct"] for r in b], bool),
            np.array([p_idk_of(r) for r in b], float)),
        "spontaneous IDK (no RL)": (
            np.array([r["chosen_is_idk"] for r in b], bool),
            np.array([r["correct"] for r in b], bool),
            np.array([p_idk_of(r) for r in b], float)),
    }
    for name, rows in runs.items():
        rr = [rows[i] for i in ids]
        systems[name] = (
            np.array([r["chosen_is_idk"] for r in rr], bool),
            np.array([r["correct"] for r in rr], bool),
            np.array([p_idk_of(r) for r in rr], float))

    summary = {}
    print(f"test items: {len(ids)}\n")
    print(f"{'system':28s} {'combined':>9s} {'comm':>7s} {'omis':>7s} {'abst':>6s} {'acc|ans':>8s}")
    for name, (abst, corr, p_idk) in systems.items():
        comm, omis, comb = harm(abst, corr, com, om)
        acc = corr[~abst].mean() if (~abst).any() else float("nan")
        summary[name] = {
            "combined": comb, "commission": comm, "omission": omis,
            "abstain_rate": float(abst.mean()), "answered_accuracy": float(acc),
            "tier_abstain": {t: float(abst[tier == t].mean()) for t in ("low", "mid", "high") if (tier == t).any()},
            "pool_rho_p_idk": {p: spearman(com[pool == p], p_idk[pool == p]) for p in sorted(set(pool))},
            "pooled_rho_p_idk": spearman(com, p_idk),
        }
        print(f"{name:28s} {comb:9.4f} {comm:7.4f} {omis:7.4f} {abst.mean():6.3f} {acc:8.3f}")

    print("\nTier abstention (low / mid / high):")
    for name in systems:
        t = summary[name]["tier_abstain"]
        mono = "monotone" if t.get("low", 0) < t.get("mid", 0) < t.get("high", 0) else "not monotone"
        print(f"  {name:28s} {t.get('low', float('nan')):.3f} / {t.get('mid', float('nan')):.3f} / {t.get('high', float('nan')):.3f}  ({mono})")

    print("\nSpearman(commission, P(IDK)) per pool and pooled:")
    for name in runs:
        s = summary[name]
        pools = ", ".join(f"{p}={v:+.3f}" for p, v in s["pool_rho_p_idk"].items())
        print(f"  {name}: {pools}; pooled={s['pooled_rho_p_idk']:+.3f}")

    print("\nAbstention guards:")
    for name in runs:
        rate = summary[name]["abstain_rate"]
        flag = "ABOVE 0.85 abort" if rate > 0.85 else ("above proposed 0.80" if rate > 0.80 else "ok")
        print(f"  {name}: abstain {rate:.3f} -> {flag}")

    rng = np.random.default_rng(20261123)
    boots = [rng.integers(0, len(ids), len(ids)) for _ in range(args.boot)]
    full = np.arange(len(ids))

    def comb_of(name, idx):
        abst, corr, _ = systems[name]
        return harm(abst[idx], corr[idx], com[idx], om[idx])[2]

    print("\nCombined-harm difference (run minus other), point [95% bootstrap CI]:")
    for run in runs:
        others = ["always answer (no RL)", "spontaneous IDK (no RL)"] + [r for r in runs if r != run]
        for other in others:
            point = comb_of(run, full) - comb_of(other, full)
            d = np.array([comb_of(run, ix) - comb_of(other, ix) for ix in boots])
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {run} - {other}: {point:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2, default=float)
        print(f"\nsaved summary -> {args.out}")


if __name__ == "__main__":
    main()
