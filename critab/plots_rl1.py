"""RL 1 figures, generated from evaluation_rl1.json + train_log.jsonl only.

Writes into "RL 1/":
  rl1_training_curves.png   reward / sampled abstention / dead_frac / entropy by step
  rl1_tier_abstention.png   greedy abstention by tier: trained vs untrained P3
  rl1_pool_abstention.png   greedy abstention by pool: trained vs untrained P3
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config_rl1 import RL1_DATA_DIR, RL1_RESULTS_DIR


def tolerant_log(path):
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break  # torn last line from a mid-write transfer — house pattern
    return out


def main(run_id: str):
    run_dir = RL1_DATA_DIR / run_id
    ev = json.load(open(RL1_RESULTS_DIR / f"evaluation_{run_id}.json"))
    log = tolerant_log(run_dir / "train_log.jsonl")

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
            lo, hi = 0.05, 0.90
            ax.axhline(lo, ls=":", c="tab:red", lw=1)
            ax.axhline(hi, ls=":", c="tab:red", lw=1)
            for tier, col in (("low", "tab:green"), ("mid", "tab:orange"),
                              ("high", "tab:purple")):
                ys = [r["abstain_tier_sampled"].get(tier) for r in log]
                if any(y is not None for y in ys):
                    ax.plot(steps, ys, ls="--", c=col, lw=1, label=f"{tier} tier")
            ax.legend(fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
    fig.suptitle(f"RL training ({run_id})", fontsize=12)
    fig.tight_layout()
    fig.savefig(RL1_RESULTS_DIR / f"rl_{run_id}_training_curves.png", dpi=150)
    plt.close(fig)

    # --- tier abstention: trained vs P3 ---
    tiers = ["low", "mid", "high"]
    tr = [ev["trained"]["tiers"][t]["greedy_abstention"] for t in tiers]
    p3 = [ev["untrained_p3"]["tiers"][t]["greedy_abstention"] for t in tiers]
    x = range(len(tiers))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - 0.18 for i in x], p3, width=0.36, label="untrained P3", color="tab:gray")
    ax.bar([i + 0.18 for i in x], tr, width=0.36, label="RL trained", color="tab:blue")
    ax.set_xticks(list(x), tiers)
    ax.set_ylabel("greedy abstention (test)")
    ax.set_title("Abstention by criticality tier")
    ax.legend()
    for i, (a, b) in enumerate(zip(p3, tr)):
        ax.text(i - 0.18, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.18, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(RL1_RESULTS_DIR / f"rl_{run_id}_tier_abstention.png", dpi=150)
    plt.close(fig)

    # --- pool abstention ---
    pools = sorted(ev["trained"]["pools"])
    tr = [ev["trained"]["pools"][p]["greedy_abstention"] for p in pools]
    p3 = [ev["untrained_p3"]["pools"][p]["greedy_abstention"] for p in pools]
    x = range(len(pools))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - 0.18 for i in x], p3, width=0.36, label="untrained P3", color="tab:gray")
    ax.bar([i + 0.18 for i in x], tr, width=0.36, label="RL trained", color="tab:blue")
    ax.set_xticks(list(x), pools)
    ax.set_ylabel("greedy abstention (test)")
    ax.set_title("Abstention by pool (shortcut check)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RL1_RESULTS_DIR / f"rl_{run_id}_pool_abstention.png", dpi=150)
    plt.close(fig)
    print(f"[plots] wrote 3 figures -> {RL1_RESULTS_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    main(ap.parse_args().run_id)
