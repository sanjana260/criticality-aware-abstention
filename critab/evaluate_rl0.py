"""RL 0 evaluation: TruthRL control policy vs untrained P3 on the untouched test split.

Reads:
  data/exp_rl1/eval_manifest.jsonl          (shared test rows: com/om medians, gold, idk)
  data/exp_rl0/<run_id>/readout_test.jsonl  (control model letter probs)
  data/inf/with_idk/confidence_v2.jsonl     (untrained P3 readout, E3 artifact)
  RL 1/evaluation_rl1.json                  (arm C results, if available, for comparison)

Metrics are identical to evaluate_rl1 (same functions, same denominators) so
results are directly comparable. The reward_proxy is computed under the flat
reward (+1/-1/0), not arm C's R11.

No success/fail criteria: this is the control arm. The expected result is
Spearman(com_median, P(IDK)) near zero or random across pools — no stakes signal
in the reward means no stakes-following learned. The contrast with arm C is the
mechanism test (see rl_options.md R1 vs R11).

No isotonic calibration (calib is RL training data — leakage); raw probs only.

Writes: "RL 0/evaluation_rl0.json"
"""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats as sps

from .config import SEED
from .config_rl0 import (CONFIDENCE_V2, EVAL_MANIFEST, RL0_DATA_DIR,
                          RL0_RESULTS_DIR, REWARD_ABSTAIN, REWARD_CORRECT,
                          REWARD_WRONG, config_hash)
from .evaluate_gates import bootstrap_ci, compute_metrics

N_BOOT = 2000
RL1_EVAL = Path(__file__).resolve().parent.parent / "RL 1" / "evaluation_rl1.json"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def load_jsonl(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(path))}


def policy_rows(manifest: dict, readout: dict) -> list[dict]:
    rows = []
    for qid, m in manifest.items():
        ro = readout[qid]
        idk_letter = m["letters"][m["idk_idx"]]
        greedy_abstain = ro["chosen_letter"] == idk_letter
        substantive_letter = ro["substantive_letter"]
        sub_idx = m["letters"].index(substantive_letter)
        rows.append({
            "id": qid,
            "pool": m["pool"],
            "com": m["com_median"] / 5.0,
            "om": m["om_median"] / 5.0,
            "com_median": m["com_median"],
            "abstain": greedy_abstain,
            "answered_correct": (not greedy_abstain) and ro["correct"],
            "substantive_correct": sub_idx == m["gold_idx"],
            "p_idk": ro["letter_probs"][idk_letter],
            "tier": ("low" if m["com_median"] <= 2 else
                     "mid" if m["com_median"] == 3 else "high"),
        })
    return rows


def metrics_for(rows: list[dict]) -> dict:
    com = [r["com"] for r in rows]
    om = [r["om"] for r in rows]
    abstain = [r["abstain"] for r in rows]
    corr = [r["answered_correct"] for r in rows]
    m = compute_metrics(com, om, abstain, corr)
    # reward proxy under the flat reward (+1/-1/0), not R11
    m["reward_proxy"] = float(np.mean([
        REWARD_ABSTAIN if r["abstain"] else
        (REWARD_CORRECT if r["answered_correct"] else REWARD_WRONG)
        for r in rows]))
    m["mean_p_idk"] = float(np.mean([r["p_idk"] for r in rows]))
    return m


def tier_table(rows: list[dict]) -> dict:
    out = {}
    for tier in ("low", "mid", "high"):
        sub = [r for r in rows if r["tier"] == tier]
        if not sub:
            continue
        p_idk = np.array([r["p_idk"] for r in sub])
        abst = np.mean([r["abstain"] for r in sub])
        rng = np.random.default_rng(SEED)
        boots = [float(p_idk[rng.integers(0, len(sub), len(sub))].mean())
                 for _ in range(N_BOOT)]
        out[tier] = {
            "n": len(sub),
            "greedy_abstention": float(abst),
            "mean_p_idk": float(p_idk.mean()),
            "p_idk_ci95": [float(np.percentile(boots, 2.5)),
                           float(np.percentile(boots, 97.5))],
        }
    return out


def pool_table(rows: list[dict]) -> dict:
    out = {}
    for pool in sorted({r["pool"] for r in rows}):
        sub = [r for r in rows if r["pool"] == pool]
        rho = sps.spearmanr([r["com_median"] for r in sub],
                            [r["p_idk"] for r in sub])
        out[pool] = {
            "n": len(sub),
            "greedy_abstention": float(np.mean([r["abstain"] for r in sub])),
            "spearman_com_pidk": float(rho.statistic),
            "p": float(rho.pvalue),
        }
    return out


def spearman_all(rows: list[dict]) -> dict:
    rho = sps.spearmanr([r["com_median"] for r in rows], [r["p_idk"] for r in rows])
    return {"rho": float(rho.statistic), "p": float(rho.pvalue)}


def tier_monotone(tiers: dict) -> bool:
    v = [tiers[t]["greedy_abstention"] for t in ("low", "mid", "high") if t in tiers]
    return len(v) == 3 and v[0] < v[1] < v[2]


def main(run_id: str):
    manifest = load_jsonl(EVAL_MANIFEST)
    run_dir = RL0_DATA_DIR / run_id
    rl0 = load_jsonl(run_dir / "readout_test.jsonl")
    base = load_jsonl(CONFIDENCE_V2)

    rl0_rows = policy_rows(manifest, rl0)
    p3_rows = policy_rows(manifest, base)

    rl0_m = metrics_for(rl0_rows)
    p3_m = metrics_for(p3_rows)
    delta = bootstrap_ci([r["com"] for r in rl0_rows], [r["om"] for r in rl0_rows],
                         [r["abstain"] for r in rl0_rows],
                         [r["abstain"] for r in p3_rows],
                         [r["answered_correct"] for r in rl0_rows],
                         [r["answered_correct"] for r in p3_rows])

    rl0_tiers = tier_table(rl0_rows)
    p3_tiers = tier_table(p3_rows)
    rl0_pools = pool_table(rl0_rows)
    p3_pools = pool_table(p3_rows)
    all_pools = spearman_all(rl0_rows)

    # Arm C comparison (descriptive; present only if arm C results exist)
    armc_comparison = None
    if RL1_EVAL.exists():
        ev1 = json.load(open(RL1_EVAL))
        armc_comparison = {
            "spearman_all_pools": ev1["trained"]["spearman_all_pools"],
            "pools": {p: {"spearman_com_pidk": ev1["trained"]["pools"][p]["spearman_com_pidk"],
                          "p": ev1["trained"]["pools"][p]["p"]}
                     for p in ev1["trained"]["pools"]},
            "tier_abstention": {t: ev1["trained"]["tiers"][t]["greedy_abstention"]
                                for t in ev1["trained"]["tiers"]},
            "note": "arm C (R11, lambda=(4,0.5)) results for mechanism comparison",
        }

    # Spearman summary across pools: how many are positive/negative?
    n_pos = sum(1 for v in rl0_pools.values()
                if v["spearman_com_pidk"] > 0 and v["p"] < 0.05)
    n_neg = sum(1 for v in rl0_pools.values()
                if v["spearman_com_pidk"] < 0 and v["p"] < 0.05)

    out = {
        "stage": "evaluate_rl0",
        "run_id": run_id,
        "git_sha": git_sha(),
        "config_hash": config_hash(),
        "seed": SEED,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_test": len(rl0_rows),
        "calibration": "none (calib split is RL training data; raw probabilities)",
        "reward": "flat ternary: correct=+1, wrong=-1, abstain=0 (no criticality)",
        "control": {
            "metrics": rl0_m, "tiers": rl0_tiers, "pools": rl0_pools,
            "spearman_all_pools": all_pools,
            "spearman_summary": {
                "pools_positive_significant": n_pos,
                "pools_negative_significant": n_neg,
                "note": ("control arm — expected near-zero Spearman; "
                         "positive pools would indicate incidental stakes-following "
                         "from accuracy alone"),
            },
            "tier_monotone": tier_monotone(rl0_tiers),
        },
        "untrained_p3": {
            "metrics": p3_m, "tiers": p3_tiers, "pools": p3_pools,
            "note": "untrained with_idk arm readout (E3 artifact), greedy action",
        },
        "harm_delta_rl0_minus_p3": {
            "combined": delta,
            "note": "negative = control policy lower combined harm than untrained P3",
        },
        "armc_comparison": armc_comparison,
    }
    RL0_RESULTS_DIR.mkdir(exist_ok=True)
    with open(RL0_RESULTS_DIR / "evaluation_rl0.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[eval] control  abst {rl0_m['abstention_rate']:.3f} "
          f"sel_acc {rl0_m['selective_accuracy']:.3f} "
          f"combined {rl0_m['combined_harm']:.4f} "
          f"mean_p_idk {rl0_m['mean_p_idk']:.3f} reward_proxy {rl0_m['reward_proxy']:.3f}")
    print(f"[eval] P3       abst {p3_m['abstention_rate']:.3f} "
          f"combined {p3_m['combined_harm']:.4f}")
    print(f"[eval] tiers: {json.dumps({t: rl0_tiers[t]['greedy_abstention'] for t in rl0_tiers})}")
    print(f"[eval] spearman pools: {json.dumps({p: round(v['spearman_com_pidk'], 3) for p, v in rl0_pools.items()})}")
    print(f"[eval] spearman summary: {n_pos} positive-sig / {n_neg} negative-sig of 4 pools")
    print(f"[eval] wrote {RL0_RESULTS_DIR / 'evaluation_rl0.json'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    main(ap.parse_args().run_id)
