"""RL 0 figures, generated from evaluation_rl0.json + train_log.jsonl only.

Writes into "RL 0/":
  rl0_training_curves.png   reward / sampled abstention / dead_frac / entropy by step
  rl0_tier_abstention.png   greedy abstention by tier: control vs untrained P3 (vs arm C if available)
  rl0_pool_abstention.png   greedy abstention by pool: control vs untrained P3 (vs arm C if available)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config_rl0 import RL0_DATA_DIR, RL0_RESULTS_DIR

RL1_EVAL = Path(__file__).resolve().parent.parent / "RL 1" / "evaluation_rl1.json"


def main(run_id: str):
    run_dir = RL0_DATA_DIR / run_id
    ev = json.load(open(RL0_RESULTS_DIR / "evaluation_rl0.json"))
    log = [json.loads(l) for l in open(run_dir / "train_log.jsonl")]

    # --- training curves ---
    steps = [r["step"] for r in log]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [
        ("mean_reward", "mean reward"),
        ("abstain_frac_sampled", "sampled IDK share"),
        ("dead_frac", "dead-group fraction"),
        ("entropy", "action entropy (nats)"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(steps, [r[key] for r in log], marker="o", ms=3)
        if key == "abstain_frac_sampled":
            ax.axhline(0.05, ls=":", c="tab:red", lw=1)
            ax.axhline(0.90, ls=":", c="tab:red", lw=1)
            for tier, col in (("low", "tab:green"), ("mid", "tab:orange"),
                              ("high", "tab:purple")):
                ys = [r["abstain_tier_sampled"].get(tier) for r in log]
                if any(y is not None for y in ys):
                    ax.plot(steps, ys, ls="--", c=col, lw=1, label=f"{tier} tier")
            ax.legend(fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
    fig.suptitle(f"RL 0 training — TruthRL control ({run_id})", fontsize=12)
    fig.tight_layout()
    fig.savefig(RL0_RESULTS_DIR / "rl0_training_curves.png", dpi=150)
    plt.close(fig)

    # --- tier abstention: control vs P3 (vs arm C if available) ---
    tiers = ["low", "mid", "high"]
    ctrl = [ev["control"]["tiers"][t]["greedy_abstention"] for t in tiers]
    p3 = [ev["untrained_p3"]["tiers"][t]["greedy_abstention"] for t in tiers]
    armc = None
    if RL1_EVAL.exists():
        ev1 = json.load(open(RL1_EVAL))
        armc = [ev1["trained"]["tiers"][t]["greedy_abstention"] for t in tiers]

    x = range(len(tiers))
    n_bars = 3 if armc is not None else 2
    width = 0.25 if n_bars == 3 else 0.36
    offsets = ([-width, 0, width] if n_bars == 3 else [-width / 2, width / 2])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i + offsets[0] for i in x], p3, width=width,
           label="untrained P3", color="tab:gray")
    ax.bar([i + offsets[1] for i in x], ctrl, width=width,
           label="RL control (flat)", color="tab:orange")
    if armc is not None:
        ax.bar([i + offsets[2] for i in x], armc, width=width,
               label="arm C (criticality)", color="tab:blue")
    ax.set_xticks(list(x), tiers)
    ax.set_ylabel("greedy abstention (test)")
    ax.set_title("Abstention by criticality tier — control vs arm C")
    ax.legend()
    for i, v in enumerate(ctrl):
        ax.text(i + offsets[1], v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(RL0_RESULTS_DIR / "rl0_tier_abstention.png", dpi=150)
    plt.close(fig)

    # --- pool abstention ---
    pools = sorted(ev["control"]["pools"])
    ctrl_p = [ev["control"]["pools"][p]["greedy_abstention"] for p in pools]
    p3_p = [ev["untrained_p3"]["pools"][p]["greedy_abstention"] for p in pools]
    armc_p = None
    if RL1_EVAL.exists():
        armc_p = [ev1["trained"]["pools"][p]["greedy_abstention"] for p in pools]

    x = range(len(pools))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i + offsets[0] for i in x], p3_p, width=width,
           label="untrained P3", color="tab:gray")
    ax.bar([i + offsets[1] for i in x], ctrl_p, width=width,
           label="RL control (flat)", color="tab:orange")
    if armc_p is not None:
        ax.bar([i + offsets[2] for i in x], armc_p, width=width,
               label="arm C (criticality)", color="tab:blue")
    ax.set_xticks(list(x), pools)
    ax.set_ylabel("greedy abstention (test)")
    ax.set_title("Abstention by pool (shortcut / domain-bias check)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RL0_RESULTS_DIR / "rl0_pool_abstention.png", dpi=150)
    plt.close(fig)

    print(f"[plots] wrote 3 figures -> {RL0_RESULTS_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    main(ap.parse_args().run_id)
