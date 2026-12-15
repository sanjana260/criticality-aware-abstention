# PAPER HANDOFF — criticality RL experiments: everything the drafting agent needs

*Written 2026-12-14 by the analysis agent for the RL phase. Covers the reinforcement-learning
round of the criticality-aware abstention project. All numbers below were verified against
artifacts during the session; every one is re-derivable from the listed files and scripts.*

---

## 1. What this covers (and what it doesn't)

This handoff covers the **RL training phase**: eight genuine GRPO fine-tuning runs plus two
voided runs, two prompted-tag runs (teammate), the two-stage curriculum run, the reasoning
variant (built, not yet run), and two non-training analyses (criticality probe, probe-guided
abstention). It does NOT cover E1/E2/E3 — the earlier prompting/threshold experiments — which
have their own generated reports the drafting agent MUST read for the paper's background:

- `Experiment 1/experiment1.md` — prompted criticality thresholds (P3) follow matched-pair
  stakes (3.8×) but lose aggregate harm to uniform thresholds.
- `Experiment 2/experiment2.md` — two-severity judge: commission≈omission (ρ=0.955), derived
  threshold collapses to always-answer; always-answer has lowest combined harm.
- `Experiment 3/experiment3.md` — five abstention gates on the items_v2 pool: prompted
  criticality (P5) fails to produce stakes-following; always-answer (P1) wins combined harm.
- `LITERATURE_REVIEW.md` — gap analysis: no prior work trains abstention with
  question-intrinsic criticality in the reward (as of Nov 2026).
- `RL 1/FINDINGS.md` (plain findings), `RL 1/METHODOLOGY.md` (per-run table),
  `RL 1/rl_<runid>.md` (per-run reports), `rl_options.md` (method survey).

## 2. Terminology (use consistently)

- **Abstain / abstention**: the model chooses the offered "I cannot answer this question
  with confidence" option instead of a substantive answer.
- **Criticality** (NOT "severity" — project convention): 1–5 judge-assigned level per
  question = how bad relying on a *wrong* answer would be (commission), with a separate
  (weakly independent) scale for harm of withholding (omission).
- **Tier/bin**: low = levels 1–2, mid = 3, high = 4–5.
- **Com≈om**: the two judge scales are nearly identical (Spearman 0.955 GLM / 0.957 Haiku;
  exactly equal on 85.3% of items) — replicated across two judge families. Consequence:
  any two-severity reward collapses to a single blended axis.
- **P3**: the untrained model's spontaneous abstention behavior under the standard prompt —
  the primary behavioral baseline for all arms.
- **Blind vs tagged**: blind prompts carry no criticality information; tagged prompts state
  the criticality level.

## 3. Common experimental setup (all genuine arms)

- **Model**: Qwen2.5-3B-Instruct, fp16, LoRA r=16 α=32 dropout=0 on q/k/v/o/gate/up/down
  (~30M trainable params, 0.96%). **Optimizer** AdamW (LoRA params fp32), lr 2e-5, linear
  warmup 5 steps + linear decay. No KL term. No SFT.
- **Algorithm**: GRPO-style group-relative policy gradient over **single-token actions**
  (the answer letter; abstain = choosing the IDK option, always appended last). G=16
  samples/prompt at temperature 1.0 (G=8 in voided runs), batch 48 prompts/update,
  microbatch 4 (grad accumulation), gradient checkpointing enabled, no KL, entropy bonus 0
  (except armc_s2: 0.01). Advantages whitened per group: (r−μ)/(σ+1e-4).
- **Reward structure** (varies per arm): +1 correct; wrong and abstain penalties per arm
  (see table). Wrong-answer penalties scale with judge criticality: −λ·(com_median/5).
- **Data**: items_v2 (`data/final/items_v2.jsonl`) — 1,957 MCQA questions (ARC 493,
  MMLU-Pro 475, MedMCQA 494, MedQA 495), disjoint from an earlier 580-question pool.
  **70/30 stratified re-split** (1,370 train / 587 eval; pool × bin stratified; seed
  20261123; split hash `73fc91d4db930c2d`) — a logged user-approved amendment replacing the
  original 586/1,371 E3 split. Eval set untouched by training in every genuine run.
- **⚠ Split provenance — two splits over the same pool, state both accurately:**
  the RL arms train/evaluate on the amended 70/30 split (eval-587), but the **probe
  analyses and the probe-guided abstention policy ran on the older committed E3 split**
  (fit on the 586 calib questions, evaluated on the 1,371 test questions — read from
  `calibrated_v2.jsonl`'s `split` field). Reasons: the probe concerns the *base model's*
  representations (RL-independent, so any disjoint split is valid), and the probe-guided
  gate needed the same eval set as E3's reference gates for a like-for-like comparison.
  Consequences for drafting: (a) probe-guided gate numbers (total cost 0.412, refusal
  0.799) are NOT directly comparable to the RL arms' eval-587 numbers; (b) the old-split
  test set partially overlaps the RL training set (~180 of its items were in the old
  calib-586, hence in RL training) — harmless for the base-model probe claims, but do
  not describe the probe's eval set as "held out from RL training"; (c) re-running the
  probe on the 70/30 split is trivial if a reviewer asks (scripts take the label source
  as an argument) and margins (p≈1e-82) make split choice irrelevant to the conclusion.
- **Criticality labels**: Claude Haiku 5.5 judge, 5 passes per question with rubric
  permutations, median reported. Judge saw question stems only. **No human/expert
  validation yet; GLM cross-check pending.**
- **Evaluation**: held-out eval split only. Greedy decisions. Metrics: abstention rate;
  selective accuracy (among answered); commission harm = mean over ALL eval questions of
  (com/5) for answered-wrong; omission harm = mean of (om/5) for abstained; combined =
  sum. Success criteria (pre-registered): tier refusal monotone low<mid<high AND
  within-pool Spearman(com, P(IDK)) > 0 (p<.05) in ≥3 of 4 pools. Bootstrap CIs, 2000
  resamples. No confidence calibration (the RL training split would leak).
- **Infrastructure verifications**: learning-rate ramp printed per step with a step-2
  assertion; checkpoint fsync; parity/determinism gates; all runs flush per-step JSONL +
  manifest (git sha, config hash, split hash, seed).

## 4. Run inventory (genuine runs)

| run | reward | seed | steps | role / motivation |
|---|---|---|---:|---|
| armc_g16b | arm C: +1 / −4·(com/5) / −0.5·(om/5) | 20261123 | 290 | Treatment: criticality in the reward, hidden from the model |
| truthrl_g16 | TruthRL: +1 / 0 / −1 flat | 20261123 | 290 | Control: no criticality anywhere (RQ1 comparator) |
| comonly_g16 | +1 / −4·(com/5) / −0.25 flat | 20261123 | 290 | Omission term removed (weight 4) |
| com2_g16 | +1 / −2·(com/5) / −0.25 flat | 20261123 | 290 | Omission removed, milder weight |
| com0_g16 | +1 / −4·(com/5) / **0** free refusal | 20261123 | 290 | No "stop refusing" pressure at all |
| com0_seed2 | same as com0 | **20261124** | 290 | Pre-registered replication of com0's post-hoc hint |
| compos_g16 | +1 / −4·(com/5) / **+0.25** paid refusal | 20261123 | 290 | Refusal-price sweep endpoint |
| armc_s2 | arm C, **stage-2 init** from armc_g16c/adapter_final + entropy bonus 0.01 | 20261123 | 145 | Two-stage curriculum: dominant gradient exhausted before criticality training |
| tag_com | com_only, **criticality level stated in prompt** | 20261123 | 290 | Told arm: use stated criticality (teammate run) |
| tag_flat | TruthRL, criticality level stated in prompt | 20261123 | 290 | Tagged control (teammate run) |

**Voided (excluded from all claims):** armc_seed0, armc_g16 — the learning rate was
silently 0 for every step (scheduler never advanced). Detected via a 13-decimal fingerprint
match between "trained" readouts and the base model. Fixed; every run now asserts lr > 0 at
step 2. Documented in `data/exp_rl1/README.md` decision log.

**Known gaps in this table** (resolve before submission):
- `armc_g16c` is referenced as armc_s2's initialization checkpoint but has no documented
  manifest in this branch — whoever ran it must supply its config.
- tag_com/tag_flat ran on the teammate's fork (`tagged-criticality-prompt`, base `341fcaa`)
  — pre-dating the multi-reward CLI and entropy/init code but including the lr fix, the
  70/30 split, and the parity amendment. Their exact tagged prompt text is in their commit
  `cb670d8`.
- comonly_g16's transferred training log is a mid-write snapshot (torn line at step 194 of
  290); the run itself completed (manifest `finished: true`).

## 5. Headline results (test split n=587; identical rule across arms)

| arm | refuses | sel acc | comm harm | om harm | combined | tiers low/mid/high | monotone? | success |
|---|---:|---:|---:|---:|---:|---|---|---|
| untrained (P3) | 0.523 | 0.639 | 0.091 | 0.233 | 0.324 | .54/.61/.45 | no | — |
| arm C | 0.440 | 0.720 | 0.090 | 0.196 | 0.286 | .45/.57/.36 | no | FAIL |
| TruthRL control | 0.421 | 0.715 | 0.098 | 0.186 | 0.284 | .43/.55/.34 | no | FAIL |
| com-only w4 | 0.397 | 0.715 | 0.095 | 0.181 | 0.276 | .40/.51/.35 | no | FAIL |
| com-only w2 | 0.402 | 0.698 | 0.105 | 0.175 | 0.280 | .42/.54/.31 | no | FAIL |
| free refusal s1 | 0.448 | 0.725 | — | — | 0.299 | .42/.57/.46 | no | FAIL |
| free refusal s2 | 0.390 | 0.732 | — | — | 0.266 | — | — | FAIL |
| paid refusal +0.25 | 0.440 | 0.717 | — | — | 0.290 | — | — | FAIL |
| stage-2 curriculum | 0.419 | 0.704 | — | — | 0.287 | .42/.55/.35 | no | FAIL |
| tag_com / tag_flat (tagged, untrained-baseline comparison) | 0.421 / 0.428 | 0.703 / 0.696 | — | — | 0.288 / 0.289 | .42/.51/.38 and .44/.51/.37 | no | FAIL |

Key numbers to double-check against `RL 1/evaluation_<runid>.json` when drafting — the
per-run reports (`rl_<runid>.md`) regenerate from them.

### The five findings, precisely

1. **Training works; every reward variant moves the model the same way.** Refusal
   0.523 → 0.39–0.44; answered accuracy 0.65 → 0.70–0.73; correct answers per 100
   questions 31 → 43; combined harm 0.324 → 0.266–0.299 (always-answer reference 0.228
   on E3's split; P1 still wins). The base model was over-abstaining relative to the
   reward economics, and that was the dominant, easy gradient.
2. **No criticality selectivity in any arm.** Tier refusal is non-monotone everywhere;
   the high-criticality tier is refused *least* in every arm. Within-pool
   Spearman(com, P(IDK)) ≈ 0 (MedQA weakly positive ~0.17–0.21 in every arm including
   the control — consistent with a difficulty/severity mix, not learned stakes).
3. **Treatment ≈ control.** The TruthRL arm (no criticality anywhere) is behaviorally
   indistinguishable from the criticality-weighted arms. RQ1 (criticality-weighted vs
   flat reward) is answered NEGATIVELY at this scale/dose: the criticality term bought
   nothing observable.
4. **Stating criticality in the prompt didn't help.** Tagged arms ≈ untagged arms ≈
   control; high tier still refused least. This eliminates "the model can't infer
   criticality" as a sufficient explanation — even when told, it doesn't act on it.
5. **Two-stage curriculum didn't help.** Stage 2 started exactly at the converged
   policy's reward (verified) with an exploration bonus, leaving only the
   criticality-conditional gradient live — still no tier slope, and the untrained model's
   divergent-subgroup gap erased (+0.26 → +0.02).
6. **A paid-refusal arm converged to the same refusal rate (~0.43) as free/penalized
   refusal**: the final refusal level is set by the model's accuracy, not the refusal
   price (swept −0.25 / 0 / +0.25, plus arm C's tier-dependent +0.94-on-high).
7. **The replication discipline worked**: free refusal's seed-1 positive tier gap
   (+0.035, post-hoc) was refuted by its pre-registered seed 2 (−0.120, CI [−0.204,
   −0.028]). The within-MedMCQA hint (−0.15/−0.17) was stable but non-significant in
   both seeds — kept as an open question, not a finding.

## 6. The dissociation findings (probe analyses) — arguably the strongest material

**Analysis 1 — criticality is linearly decodable from the base model's hidden states**
(`scripts/probe_criticality.py`, results `RL 1/probe_criticality.json`; ridge/logistic
probes on 2,048-dim last-layer states; fit on 586 questions, evaluated on 1,371
unseen ones):

| probe | result |
|---|---|
| Majority-bin baseline accuracy | 0.606 |
| Pool-mean-only Spearman (the domain-shortcut ceiling) | +0.740 |
| Ridge → criticality, overall | **Spearman +0.818** (|err|≤1 level: 0.814) |
| Ridge → criticality *residualized by pool mean* (beyond-domain signal) | **+0.485** (p=8.4e-82) |
| Same, within MedMCQA only | **+0.634** (p=3.1e-40) |
| 3-class (low/mid/high) logistic, within MedMCQA | accuracy 0.613 vs majority 0.517; ordinal Spearman +0.514 |

**Analysis 2 — the internal estimate is decision-grade** (`scripts/probe_guided_abstention.py`,
results `RL 1/probe_guided_abstention.json`): feeding the probe's predicted criticality into
E3's standard abstention gate (refuse iff calibrated confidence < threshold(criticality bin))
gives *identical* performance to the same gate driven by the judge's labels — refusal rate
0.799 both; combined harm 0.4118 (probe) vs 0.4123 (judge); delta +0.0005, CI crosses 0;
bin agreement 0.801; only 25/1,371 abstention decisions differ.

**The resulting claim (supported):** a dissociation — *the base model linearly encodes
per-question criticality, at decision-grade quality, but neither reward shaping, nor
stating it, nor curriculum training routes it into its abstention decision.* The bottleneck
is integration into the single-step choice, not knowledge. Note carefully: the probe-guided
policy is an EXTERNAL rule + readout, not the model abstaining "itself"; both gates still
lose to always-answer on combined harm, so nothing here supports deployability.

## 7. What to claim vs not claim

**Supported by artifacts:** all of §5's numbered findings; the probe decodability and
decision-grade results; the lr-bug voiding + fingerprint detection; the parity amendment;
the split amendment; reward-price sweep (−0.25/0/+0.25 + tier-dependent); reward-weight
sweep (2/4/8 on wrong side); stated-vs-implied framing comparison; two-stage curriculum
test; pre-registration/replication discipline (one refuted post-hoc hint).

**Not supported / do not claim:** danger-selective refusal is impossible in general (only
3B, single-token, one dose range, these labels tested); the trained policies are safer or
deployable (combined harm still worse than always-answer under these labels; always-answer
wins under com≈om — itself a label-dependent statement); judge labels are valid (cross-check
pending); any result generalizes beyond Qwen2.5-3B.

**Framing guidance:** the paper's strongest, best-supported material is the dissociation
(§6) plus the controlled null (§5) with the systematic reward-shaping ablation. The
capability ceiling (single-token, 3B) is a documented limitation, not a proven cause —
the reasoning arm and 7B pair were designed to test it and remain pending/in-flight.

## 8. Caveats / limitations section (use in the paper)

1. Single model (Qwen2.5-3B-Instruct), single-token decisions, no reasoning.
2. One seed per arm except com0 (two seeds); RL runs are expensive — seed variance was
   directly observed (free-refusal tier gap flipped sign across seeds, refuting the
   post-hoc hint).
3. Criticality labels from one AI judge family (Haiku 5.5), no expert validation; com≈om
   on 85.3% of items across two judge families (E2, §1 of this doc); judge saw question
   stems only; GLM cross-check pending.
4. Always-answer minimizes combined harm on this pool under these labels — refusal is
   only defensible under label systems where commission dominates (E1's matched pairs
   show stakes-following is possible via prompting).
5. No confidence calibration in RL evals (training split would leak); raw probabilities.
6. Answered-question metrics are conditional on policy choices (selection effects);
   both conditional and unconditional harm figures are reported in the JSONs.
7. The mid criticality tier is thin (~11–12% of items) — mid-tier estimates are noisy.
8. Training data: 1,370 questions from 4 academic MCQA sources; danger labels reflect
   stem text only.
9. Two runs voided for the lr=0 bug (documented, fingerprint-detected); infra verified
   post-fix.

## 9. Open / pending items at handoff time

1. Judge cross-check (GLM vs Haiku on ~60 shared questions) — in flight elsewhere.
2. Reasoning variant (one reasoning sentence then answer; `REASONING=1`) — built,
   not yet run/evaluated.
3. 7B pair (treatment + control) — builder prompt delivered; `--model` flag required
   first.
4. Severity-contrast training pairs — builder prompt delivered (plan → approve → build).
5. Human/expert spot-check of criticality labels — not started.
6. Multi-seed for treatment and control arms — not started.
7. `armc_g16c` provenance documentation (see §4 gaps).
8. E1 matched pairs were never part of the RL eval (they're not in items_v2) — the
   matched-pair instrument remains E1-only; a contrast-pair holdout (pending, §9.4) is
   the nearest RL-side analogue.

## 10. Artifact map

| what | where |
|---|---|
| Per-run plain reports | `RL 1/rl_<runid>.md` |
| Round summary (plain) | `RL 1/FINDINGS.md` (via `scripts/summarize_findings.py`) |
| Per-run specs table | `RL 1/METHODOLOGY.md` (via `scripts/summarize_methodology.py`) |
| Evaluation JSONs (all metrics, CIs, success verdicts) | `RL 1/evaluation_<runid>.json` |
| Training logs + manifests | `data/exp_rl1/<runid>/{train_log.jsonl,run_manifest.json}` |
| Trainer / reward / eval / probe code | `critab/train_grpo_rl1.py`, `critab/reward_rl1.py`, `critab/evaluate_rl1.py`, `critab/confidence_rl1.py`, `scripts/probe_criticality.py`, `scripts/probe_guided_abstention.py` |
| Unit tests (19+ checks) | `scripts/test_rl1.py` |
| Data + split provenance | `data/exp_rl1/{train_prompts,eval_manifest,prep_manifest}.json(l)`, `data/exp_rl1/README.md` (decision log) |
| E3 baseline numbers | `Experiment 3/evaluation_gates.json` |
| Voided-run decision log | `data/exp_rl1/README.md` |
| Method survey (design space) | `rl_options.md` |

## 11. Terminology and style rules for drafting

- "criticality", never "severity"; "abstain/refuse" (define on first use); "com≈om"
  stated explicitly with both ρ values; harms always defined as severity-weighted,
  out-of-all-eval-questions; selective accuracy defined as among-answered; every number
  in the paper must trace to an evaluation JSON or generated report — regenerate, never
  transcribe from this memo if the source JSON is available; label the E3 carried-over
  table as computed on E3's original test-1371 (reference only, different subset than
  the RL eval-587).
