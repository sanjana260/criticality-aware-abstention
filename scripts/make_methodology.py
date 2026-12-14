#!/usr/bin/env python3
"""Generate methodology.md: the RL experiments, their specs, and motivations.

Run table is built from data/exp_rl1/*/run_manifest.json at generation time —
never hand-edit numbers into the doc; edit the STATUS/NOTES maps or the prose
templates here and re-run.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RL1 = ROOT / "data" / "exp_rl1"

# hand-authored labels (not derivable from manifests): what each run IS and why
MOTIVATION = {
    "armc_g16":   ("VOIDED", "First treatment attempt; killed by the lr=0 scheduler bug (trained nothing; voided via fingerprint check)."),
    "armc_seed0": ("VOIDED", "Earlier treatment attempt; same lr=0 bug, voided."),
    "armc_g16b":  ("done", "THE TREATMENT: criticality-weighted reward (arm C of the pre-registered R11 family). Round-1 headline arm."),
    "truthrl_g16": ("done", "Flat control (TruthRL-style +1/-1/0). Paired with armc_g16b to test whether the criticality term adds anything over flat reward (RQ1)."),
    "comonly_g16": ("done", "Commission-only decomposition (wrong-answer penalty only, abstain -0.25). Isolates which harm term drives behavior."),
    "com2_g16":   ("done", "Commission-only at weight 2 (vs 4). Dose sensitivity of the commission term."),
    "com0_g16":   ("done", "Free abstention (abstain payoff 0, no stop-refusing pressure). Post-hoc: only arm showing a positive high-minus-low refusal gap."),
    "com0_seed2": ("done", "Seed replication of com0_g16 (seed 20261124 vs 20261123). Pre-registered to test whether com0's refusal-gap pattern replicates or was seed noise."),
    "compos_g16": ("done", "Commission-only with a POSITIVE abstain payoff (+0.25, vs the usual -0.25). Tests whether encouraging refusal reorganizes it by stakes."),
    "armc_s2":    ("done", "Stage-2 curriculum: continue RL with the criticality reward from a converged flat-stage checkpoint, plus an entropy bonus (0.01) to delay policy freeze. Motivated by the round-1 diagnosis that the dominant 'answer more' gradient crowded out the tier signal."),
    "armc_cot":   ("abandoned", "Launched as CoT but silently trained single-token (its git checkout predated the reasoning code); 3 epochs. Declared a fail; never analyzed; results not pushed."),
}

IN_FLIGHT = [
    ("armc_cot2", "Chain-of-thought treatment: same reward/data as armc_g16b but the action is a generated reasoning sentence + 'Answer: X' instead of one token. Tests the single-token mechanism cap from the round-1 diagnosis. EPOCHS set at launch (3 = cheap probe; 10 = dose matched to armc_g16b)."),
    ("armc_7b / truthrl_7b", "Scale replication: the treatment/control pair on Qwen2.5-7B-Instruct (microbatch 2). Tests whether the round-1 null result is a 3B artifact."),
]

PROSE = """# Methodology: the RL experiments

**Setup in one line.** We train Qwen2.5-3B-Instruct with GRPO (group-relative policy
optimization, no critic) to answer or abstain on multiple-choice questions, and ask whether
making the abstain payoff depend on question *criticality* (human-judged harm of being wrong
vs of refusing) teaches the model to refuse more on high-criticality questions — vs a flat
reward that ignores criticality. Model, data, and pipeline details below; results live in
`RL 1/FINDINGS.md`.

## Shared training setup (all runs unless noted)

- **Model:** Qwen/Qwen2.5-3B-Instruct, LoRA r=16, alpha=32, dropout 0, all linear layers.
- **Action space:** single token — the policy's logits over the option letters + an IDK
  letter; one forward pass per prompt yields the full categorical. (Exception: the CoT arm
  generates one reasoning sentence + "Answer: X"; the group advantage applies to the summed
  token log-probs of the completion.)
- **Data:** 1,370 training questions (calib pool, 70%), 587-question test split (30%) —
  disjoint; split hash `73fc91d4db930c2d`, seed 20261123. Each question carries judge-scored
  harm of commission (com) and omission (om), 1-5.
- **GRPO:** G=16 samples/prompt, temperature 1.0, batch 48 prompts (microbatch 4),
  group-mean advantage; entropy bonus off unless noted.
- **Optimizer:** lr 2e-5, linear warmup 5 steps then linear decay, grad clip, gradient
  checkpointing, bf16/fp32 mix; 10 epochs default (29 steps/epoch; 290 steps).
- **Gates before every full run:** (1) CUDA-vs-MPS parity of the untrained readout against
  E3 artifacts, (2) 20-prompt x 5-step smoke, (3) resume exercise. Every run writes a
  manifest (git sha, config hash, seed, reward spec) and per-step JSONL; the config hash
  guards resume against any config drift.
- **Compute:** NYU HPC torch cluster, 1x L40S/H200 per run.

## Rewards (the independent variable)

| Spec | r(correct) | r(wrong) | r(abstain) | Uses om? |
|---|---|---|---|---|
| `r11c` (arm C, treatment) | +1 | -4*(com/5) | -0.5*(om/5) | yes |
| `truthrl` (flat control) | +1 | -1 | 0 | no |
| `com_only` | +1 | -lambda*(com/5) | flat (default -0.25) | no |
| `com_zero` | +1 | -4*(com/5) | 0 | no |

com/om are per-question 1-5 judge severities (normalized by /5). The treatment's abstain
payoff thus falls as the question's omission harm rises — the criticality-aware bit.

## Runs

{run_table}

## In flight

{in_flight}

## Known caveats

- **Two early runs are voided** (lr=0 scheduler bug; the model trained nothing — proven by
  byte-identical readouts to the base model). They are kept on disk with manifests for the
  record and excluded from all comparisons.
- **Judge limitation:** com and om severities are one judge family's opinion and are highly
  correlated (Spearman ~0.95) — rewards effectively collapse to a single severity axis. A
  judge cross-check is still pending.
- **Seeds:** every run uses seed 20261123 except `com0_seed2` (20261124, deliberately).
  Single-seed results otherwise.
- **Environment drift:** arms ran under torch 2.8/transformers 4.57/python 3.11-3.13
  depending on when the cluster env changed; cross-arm comparisons should note this.
- **`armc_cot` incident:** a run intended as CoT silently trained single-token (its code
  checkout predated the reasoning feature). It is excluded from analysis; recorded here so
  the run ID is never misread as a CoT result.
- **3B ceiling:** all completed runs are single-token at 3B; the round-1 diagnosis (analysis
  in FINDINGS.md) motivates the CoT and 7B arms now in flight.
- The stage-2 run's stage-1 checkpoint (`armc_g16c`) was re-trained on the cluster and its
  artifacts were not pushed; only the stage-2 results are in the repo.
"""


def main():
    rows = []
    for mpath in sorted(RL1.glob("*/run_manifest.json")):
        m = json.load(open(mpath))
        rid = m.get("run_id", mpath.parent.name)
        status, why = MOTIVATION.get(rid, ("done", ""))
        model = m.get("model", "Qwen/Qwen2.5-3B-Instruct")
        model_s = "3B" if "3B" in model else ("7B" if "7B" in model else model)
        rew = m.get("reward_spec") or "r11c (intended)"  # voided runs predate the field
        extra = []
        if m.get("lambda_com") is not None:
            extra.append(f"lambda={m['lambda_com']:g}")
        if m.get("abstain_reward") is not None:
            extra.append(f"abstain={m['abstain_reward']:+g}")
        if m.get("entropy_bonus"):
            extra.append(f"ent-bonus={m['entropy_bonus']:g}")
        if m.get("init_adapter"):
            extra.append(f"init={m['init_adapter'].split('/')[0]}")
        if m.get("reasoning"):
            extra.append("CoT")
        rows.append(
            f"| `{rid}` | {status} | {model_s} | {rew} | {m.get('seed')} | "
            f"{m.get('n_steps_planned')} | {'; '.join(extra) or '-'} | {why} |")
    run_table = (
        "| run | status | model | reward | seed | steps | params | what it is / why it ran |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    in_flight = "\n".join(f"- **`{rid}`** — {why}" for rid, why in IN_FLIGHT)
    out = ROOT / "methodology.md"
    out.write_text(PROSE.format(run_table=run_table, in_flight=in_flight))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
