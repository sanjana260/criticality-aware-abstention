# Methodology: the RL experiments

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

| run | status | model | reward | seed | steps | params | what it is / why it ran |
|---|---|---|---|---|---|---|---|
| `armc_g16` | VOIDED | 3B | r11c (intended) | 20261123 | 130 | - | First treatment attempt; killed by the lr=0 scheduler bug (trained nothing; voided via fingerprint check). |
| `armc_g16b` | done | 3B | r11c | 20261123 | 290 | - | THE TREATMENT: criticality-weighted reward (arm C of the pre-registered R11 family). Round-1 headline arm. |
| `armc_s2` | done | 3B | r11c | 20261123 | 145 | ent-bonus=0.01; init=armc_g16c | Stage-2 curriculum: continue RL with the criticality reward from a converged flat-stage checkpoint, plus an entropy bonus (0.01) to delay policy freeze. Motivated by the round-1 diagnosis that the dominant 'answer more' gradient crowded out the tier signal. |
| `armc_seed0` | VOIDED | 3B | r11c (intended) | 20261123 | 65 | - | Earlier treatment attempt; same lr=0 bug, voided. |
| `com0_g16` | done | 3B | com_zero | 20261123 | 290 | - | Free abstention (abstain payoff 0, no stop-refusing pressure). Post-hoc: only arm showing a positive high-minus-low refusal gap. |
| `com0_seed2` | done | 3B | com_zero | 20261124 | 290 | - | Seed replication of com0_g16 (seed 20261124 vs 20261123). Pre-registered to test whether com0's refusal-gap pattern replicates or was seed noise. |
| `com2_g16` | done | 3B | com_only | 20261123 | 290 | lambda=2 | Commission-only at weight 2 (vs 4). Dose sensitivity of the commission term. |
| `comonly_g16` | done | 3B | com_only | 20261123 | 290 | - | Commission-only decomposition (wrong-answer penalty only, abstain -0.25). Isolates which harm term drives behavior. |
| `compos_g16` | done | 3B | com_only | 20261123 | 290 | lambda=4; abstain=+0.25 | Commission-only with a POSITIVE abstain payoff (+0.25, vs the usual -0.25). Tests whether encouraging refusal reorganizes it by stakes. |
| `truthrl_g16` | done | 3B | truthrl | 20261123 | 290 | - | Flat control (TruthRL-style +1/-1/0). Paired with armc_g16b to test whether the criticality term adds anything over flat reward (RQ1). |

## In flight

- **`armc_cot2`** — Chain-of-thought treatment: same reward/data as armc_g16b but the action is a generated reasoning sentence + 'Answer: X' instead of one token. Tests the single-token mechanism cap from the round-1 diagnosis. EPOCHS set at launch (3 = cheap probe; 10 = dose matched to armc_g16b).
- **`armc_7b / truthrl_7b`** — Scale replication: the treatment/control pair on Qwen2.5-7B-Instruct (microbatch 2). Tests whether the round-1 null result is a 3B artifact.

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
