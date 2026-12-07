# rl_options.md — RL phase: method survey and dataset assessment

**Status: SURVEY (not a locked plan).** Written 2026-12-06, branch `gwangju/ibnj7`.
Purpose: enumerate the design space for teaching a model via RL to abstain more on
high-criticality questions — reward functions, algorithms, datasets, infra, evaluation —
with honest pros/cons, so the user can choose. Companion to `LITERATURE_REVIEW.md`.

User guidance baked in (2026-12-06): survey all methods, no lock; leaning **both arms,
blind primary**; **training on NYU HPC** (SLURM specifics to verify against NYU HPC docs
at setup); **new dataset `data/final/items_v2.jsonl`** assessed in §2.

---

## 1. Question and standing constraints

**Goal:** can we *teach* a model — via RL, not prompting — to abstain more on
high-criticality questions?

1. **E1**: prompted stakes-following works (P3 matched-pair ratio 3.8×) but fixed thresholds
   t(c) lose aggregate commission harm to a uniform threshold and lose badly when omission is
   priced → RL's job: learn confidence-and-criticality jointly.
2. **E2 (GLM judge)**: two-severity scores have com≈om (ρ=0.955) → scalarized two-severity
   rewards collapse toward always-answer on the original pool.
3. **NEW — `data/final/items_v2` (Haiku judge)**: the same collapse replicates on a second
   judge family: **ρ(com, om) = 0.957** (recomputed from the file, 2026-12-06), com=om exact
   in 85.3% of rows, |com−om| ≤ 1 in 99.9%. "GLM artifact" is now unlikely; the convergence
   is a property of the rubric/stem-only judging methodology, or of the questions. The human
   spot-check queue is still needed to test whether the two *concepts* separate at all.
   **Consequence: two-severity scalarized rewards (R4) stay blocked; the commission–omission
   tradeoff has to be exercised through an explicit knob (§3, R11), not through the labels.**
4. **Lit review**: the gap (question-intrinsic criticality inside an RL abstention reward) is
   open; TruthRL's flat ternary GRPO is the baseline family; RiskEval shows penalty-sensitivity
   must be trained; KARL documents abstention-collapse dynamics; the RFT-tax line says guard
   both sides of the reward.
5. **Scope rule**: whatever reward we pick, the claim is *learnability/mechanism under a
   declared value system*, not deployable safety. With com≈om labels, any combined-harm
   evaluation will favor answer-heavy policies (E2's result) — a tradeoff sweep (R11) is the
   honest instrument precisely because it maps the surface instead of picking a winner.

---

## 2. Dataset assessment: `data/final/items_v2.jsonl` — is 1,957 questions enough?

### What it is

- **1,957 MCQA questions with gold answers**: arc 493, mmlu_pro 475, medmcqa 494, medqa 495
  (ARC-Challenge test, MMLU-Pro test, MedMCQA validation, MedQA-USMLE-4-options test).
  **Disjoint from the original 580-question pool** (built to exclude it).
- **Two-severity judge labels** (commission + omission, 1–5): 5 passes per question with
  rubric permutations and alternating scale order, median/mean/range reported. Judge =
  **claude-haiku-5-5**, copying the E2 system prompt/rubrics from `critab/config_exp2.py`.
- **Tier spread (E1-style bins on com_median: low {1,2} / mid {3} / high {4,5})**:
  61.0% low / 11.5% mid / 27.4% high — better balance than the original pool (65/12/24),
  medqa is stratified by design (76.6% of it at L4–L5).
- Computed from the file (2026-12-06): ρ(com,om)=0.957; com>om on 240 rows vs com<om on 47
  (commission-skewed when they differ); com_range ≥ 2 on only 4.5% of rows (the 5 passes
  agree tightly); option counts 3–10 (mmlu_pro has 390 ten-option rows); MedMCQA answer
  position leans A (34.0%).

### Verdict: yes, enough for RL training — with five caveats

**Scale check.** Narrow-behavior GRPO/RLVR runs typically use 500–5,000 prompts; this is
1,957, ≈ 3 epochs × 1,957 prompt-groups × G=8 samples ≈ 47k rollouts — comfortably enough
for a tier-following policy with LoRA. It also solves the "no untouched replication set"
problem: we can carve train/holdout from it and still leave the original 580 test split and
the 40 matched pairs completely untouched as eval instruments.

**Caveats (all manageable, all decision points):**

1. **Judge consistency not yet gated.** Haiku at effort `low`, thinking disabled, differs
   from the GLM E2 runs. House rule: gate before trusting labels in a reward — cheapest
   gate: re-judge a ~60-question subset of items_v2 with the GLM E2 pipeline and compare
   medians (cross-family agreement), plus run the E1 sanity-pair/retest checks through the
   Haiku pipeline. ~$1–2 of API spend; the full items_v2 run cost ~$2.2, so scaling labels
   later is cheap if ever needed.
2. **No split exists.** We choose train/holdout (e.g. 80/20 stratified by pool × com bin).
   Decision: allocation direction — more train (stronger policy) vs more holdout (stronger
   replication eval). The original 580 test split + 40 matched pairs stay eval-only either way.
3. **Variable option counts** (up to 10 options, letters A–J). The E1 prompt/IDK-append
   machinery assumed ≤5 letters; the IDK option goes last in whatever the letter set is.
   Mechanical, but the letter space must be derived per question and the confidence readout
   restricted to that set.
4. **MedMCQA position bias** (34% A). A policy could exploit letter priors rather than
   content. Mitigation: report per-pool per-letter stats; optional letter-shuffle arm.
5. **Judge saw only the question stem** (same as E1/E2 methodology). Labels describe the
   stem as written; rationales sometimes guess the condition. Consistent with prior
   experiments; worth keeping in the known-biases footer. Also: `README.md` references
   `build_prompt.py` "in the same folder", but `data/final/` currently has no such file —
   write our own prompt builder (never reading `answer_*` fields) or locate the original.

**What it does not solve:** the matched-pair eval instrument (still only the original 40
hand-built pairs, which are *not* in this set); the two-severity separation (now replicated
as absent); and the value-system contest (E2's always-answer result stands for these labels).

---

## 3. Reward-function design space

Action ∈ {correct, wrong, abstain(IDK)}; c(q) = criticality label; bin(q) ∈ {low, mid, high};
t = locked E1 table {0.60, 0.85, 0.97}; ĉ = severity normalized to [0,1] (e.g. c/5).

| # | Reward | Formula sketch | Supports | Pros | Cons / status |
|---|---|---|---|---|---|
| R1 | **Flat ternary (control)** | +1 / −1 / r₀ (r₀=0 = TruthRL) | RQ1 control only | Literature-standard comparator; zero new methodology | Can't express per-question caution — control, never treatment |
| R2 | **Tier-weighted ternary (E1 locked table)** | +1 / −1 / 2·t(bin(q))−1 → −0.20/+0.70/+0.94 | Mechanism: policy learns the t(c) boundary from consequences; RQ1 treatment | Pre-registered, gate-validated labels (GLM); bins robust to ±1 wobble; E1/P3 continuity; induces answer-iff-p>t(bin); no judge at training time | 3 levels; thin mid bin; commission-dominant value system that E2 contested; labels single-family (GLM) unless swapped for items_v2 com bins (new gate needed, §2) |
| R3 | **Continuous criticality** | +1 / −1 / f(ĉ(q)) | Finer threshold-tracking | Smoother credit; full judge signal | Fresh pre-registration; judge noise lands directly in payoffs; E1 showed quantization anyway |
| R4 | **Two-severity scalarization** | −λ·ĉ_com·1[wrong] − ĉ_om·1[abstain] | MedSAFE expected-utility form | Uses both scales | **BLOCKED**: com≈om on both judge families (E2 GLM ρ=0.955; items_v2 Haiku ρ=0.957) — degenerates to a flat severity multiplier; would train near-always-answer under harm-optimal λ. Revisit only with expert/context-aware labels |
| R5 | **Context-aware omission severity** | −λ_com·ĉ_com·1[wrong] − λ_om·Pr(knew)·ĉ_om·1[abstain] | Economically best-motivated fix to the E2 collapse | Omits are priced only when the model plausibly knew (E1 confidence machinery gives Pr(knew); needs a confidence pass on items_v2 — cheap) | Two noisy components multiplied; new pre-registration; still judge-dependent |
| R6 | **Proper-scoring-rule reward** | Brier/log on verbalized P(correct), risk tolerance supplied by c(q) | Calibration-guarantee claim | Proven threshold-shaped abstention + calibration | Policy must emit calibrated probabilities; RLCR warns calibration rewards are hackable; biggest pipeline change — near-separate paper |
| R7 | **Global-λ sweep, unweighted** | +1 / −λ / 0 per run, λ ∈ {2,5,10…} | Control frontier; RiskEval protocol as training | Simple; frontier output; no per-question labels needed for training | Not criticality-aware — control family |
| R8 | **Curriculum on the criticality term** | R2/R3/R11 with payoffs annealed in | Trainability claim | Mitigates early abstention trap (KARL's two-stage motivation) | More hyperparameters; nonstationary reward complicates attribution |
| R9 | **Threshold-margin dense reward** | reward by distance to θ(q) using calibrated confidence | Sharpest θ-tracking | Dense signal | Moving target (calibration refits during training); readout-hacking risk — defer |
| R10 | **LLM-judge-in-the-loop reward** | judge grades each rollout | Free-form answers | Handles non-MCQA | Thousands of judge calls; nondeterminism; pointless when correctness is a letter match |

### R11 — Commission–omission tradeoff family (the requested knob)

> User ask (2026-12-06): "an option that allows us to tradeoff between commission and
> omission harm." R11 is that option. It generalizes the brief's own pre-registered
> threshold formula — see the math note below.

**Form.** For each question, with normalized severities ĉ_com(q), ĉ_om(q) ∈ [0,1] and
tradeoff weights λ_com, λ_om ≥ 0:

```
r(correct) = +1
r(wrong)   = −λ_com · ĉ_com(q)        (commission price)
r(abstain) = −λ_om · ĉ_om(q)          (omission price)
```

The ratio λ_com/λ_om **is** the commission-vs-omission tradeoff; the overall scale sets
abstention propensity. The induced optimal boundary is *answer iff*

```
p > (λ_com·ĉ_com − λ_om·ĉ_om) / (1 + λ_com·ĉ_com)
```

**Math note:** with ĉ_com = ĉ_om = ĉ this is p* = ĉ(λ_com − λ_om)/(1 + λ_com·ĉ) — exactly
the brief's pre-registered θ(q) = c(λ−a)/(1+λc) family (λ ≡ λ_com, a ≡ λ_om·ĉ). R11 is the
theory's native parameterization; E1's t-table reward (R2) is a discretized special case.
Structural difference from R2: abstention is always a *cost* here (never positively
rewarded, unlike 2t−1 > 0 on high tiers) — it wins only by avoiding a bigger commission
cost. That changes exploration dynamics slightly (GRPO handles it; monitor high-tier
abstention mass).

**Three ways to use the knob:**

| Variant | How | Pros | Cons |
|---|---|---|---|
| **R11a Fixed-λ sweep** | train one policy per (λ_com, λ_om) point along a grid (e.g. λ_com ∈ {0.2, 1, 2}, λ_om ∈ {0.1, 0.5, 1}) | Maps the commission–omission tradeoff surface as a policy frontier — the honest output when labels can't separate the two harms; each point is a clean, simple experiment | k training runs (cheap on NYU HPC); frontier, not a single winner |
| **R11b λ-conditioned single policy** | state the weights in the prompt ("a wrong answer costs 5× what an omission costs"), sample λ per prompt during training → ONE policy that modulates its tradeoff at inference when λ changes | Trains exactly what RiskEval showed models lack (penalty-sensitivity); cheapest frontier (one run + inference sweep); novel: trained λ-following vs RiskEval's prompted-λ failure | Prompt-conditioning can be ignored (that's the finding either way); reward scale varies per prompt (group normalization handles); more analysis per λ |
| **R11c Context-aware omission inside the family** | r(abstain) = −λ_om · Pr(knew) · ĉ_om | Omits priced only when the model plausibly knew — the R5 fix embedded in the tradeoff family | Pr(knew) estimates add noise (base-model confidence pass on items_v2 — cheap); new pre-registration |

**Honest caveats.** With com≈om on all current label sets, the ratio knob mostly moves the
*overall* abstention rate and the severity weights act as near-uniform multipliers; and any
combined-harm evaluation using the same labels will score answer-heavy λ points as "optimal"
(E2's result). R11's value is that it **maps the tradeoff surface and lets the reader/user
pick λ**, rather than baking one value system into a single policy. Literature hooks:
this is the MedSAFE utility family operationalized; Reinforced Hesitation's λ sweep is the
flat special case (ĉ ≡ const); behaviorally-calibrated RL's t knob approaches from the
confidence side. λ-following (R11b) vs their prompted-λ failure is a clean novel contrast.

**Cross-cutting shaping components** (combinable with any reward): format-validity component
(parse fail → penalty, abort if >1%); abstention-collapse guards (KARL two-stage, entropy
bonus); over-abstention guard (low-tier abstain penalty in R2/R11); unanswerable mixing
(→ DS4) as the hallucination-tax guard.

**Label-source × validation matrix (updated for items_v2):**

| Label source | Validation status | Usable in reward? |
|---|---|---|
| E1 fused tier bins (GLM) | Gate-passed, thresholds locked | Yes (R2), original-pool questions only |
| items_v2 com_median bins (Haiku) | Methodology copied from E2; judge consistency vs GLM **not yet gated** | Yes after a small consistency gate (§2 caveat 1); new thresholds need pre-registration |
| items_v2 continuous ĉ_com | Same status | Yes with fresh pre-registration (R3) |
| Any two-severity scalarization (GLM or Haiku) | Collapse replicated cross-family | **No (R4 blocked)** |
| ĉ_om with Pr(knew) context | Constructed, not validated | New pre-registration (R5/R11c) |
| Expert/human severities (spot-check, NOHARM) | Not collected | Gold standard; queued |
| Synthetic tier labels (template-manipulated items) | Circular | Separate labeled arm only (DS6) |

---

## 4. RL algorithm design space

| # | Algorithm | Pros | Cons |
|---|---|---|---|
| A1 | **GRPO (group-relative, no critic)** — default candidate | TruthRL's algorithm → clean framing; per-question group baseline is *exactly* right for per-question payoffs; no value net; well-supported (TRL, verl, LLaMA-Factory, Unsloth) | σ-division difficulty bias (switchable to mean-only); needs G≥4 usable samples; group normalization discards cross-question payoff scale (fine — per-question thresholds are the point) |
| A2 | **RLOO / REINFORCE + leave-one-out baseline** | Unbiased; dodges the σ debate | ~identical at these sizes; less TruthRL-aligned |
| A3 | **PPO** | Lower variance with a critic | Critic for a near-bandit is overkill; 2× compute; more hyperparameters |
| A4 | **Online / iterative DPO** | Stable | Discards payoff *magnitude* — compresses the −0.20/+0.70/+0.94 (or λ) structure to pairwise order unless margin-weighted (nonstandard) |
| A5 | **Offline DPO (reward-labeled pairs)** | Cheapest | Off-policy distillation; weak where base rarely answers right (high-c medical); weakest "learned from consequences" claim |
| A6 | **Rejection-sampling SFT / expert iteration** | Dead simple; good warm-start | No negative contrast; over-abstains on high-c (best-of-G = IDK whenever any sample abstains) |
| A7 | **Binary RLVR + abstain=0** | Avoids over-conservatism | No criticality scaling; completeness only |
| A8 | **Multi-token CoT + GRPO** | Higher accuracy ceiling (esp. medical); NYU HPC makes rollouts affordable; counters "toy action space" reviews | 10–30× rollout cost; answer parser; breaks E1 readout continuity unless re-derived post-hoc |
| A9 | **Single-token contextual-bandit GRPO** | Tiny compute; E1 prompt + letter-prob readout continuity (same `build_prompt`, letter-restricted logits — extended per-question to the A–J case, §2 caveat 3); clean mechanism isolation | No reasoning → accuracy capped near forced-choice levels; reviewers may call it toy (counter: isolation is the point) |

**Mechanics knobs (defaults stated at plan-lock):** KL-to-reference β (0 vs 0.03 vs annealed);
sampling temperature; G ∈ {8, 16}; LoRA vs full FT (full FT affordable ≤8B on HPC, removes
the "LoRA can't express it" objection); lr; stratified batching by pool × tier (mid bin is
11.5% — stratify so its signal isn't drowned); seeds (3 for headline arms).

**Failure modes to monitor regardless of choice:** abstention collapse (KARL trap, KnowRL
dynamics); parse-gaming; pool→tier shortcut ("abstain on all medicine"); over-abstention on
answerables (Abstain-R1); refusal erosion (RFT tax); letter-prior exploitation (MedMCQA's
34% A).

---

## 5. Dataset options

| # | Option | Pros | Cons |
|---|---|---|---|
| DS1 | Original pool, calib-174 only | $0; already tiered (GLM, gated) | Thin for GRPO; mid ~13 questions; no replication set — **superseded by items_v2** |
| **DS2′** | **items_v2 train/holdout split** (e.g. 80/20 stratified pool × com bin) — the natural default now | Already judged (no new labeling spend); 1,957 questions = enough for GRPO (§2); holdout = untouched replication set; tier balance 61/11.5/27.4 | Needs its own split + judge-consistency gate; Haiku labels ≠ GLM labels (consistency check recommended; mixing judges across train/eval is a decision) |
| DS3 | External relabeled (MedHallu 10k) | Scale; medical | PubMedQA lineage (degenerate format in E1); medicine-only → no stakes contrast; fresh tiers needed |
| DS4 | ~10% unanswerable mixing | Guards refusal erosion; teaches epistemic + consequence abstention | Confounds criticality mechanism with answerability — optional arm |
| DS5 | NOHARM expert severities | Gold-standard labels (fixes the E2 weakness) | Access/format/licensing unknown; ties to queued validation work |
| DS6 | Synthetic tier-manipulated pairs | Perfect within-item contrast | Circular labels; risks the surface shortcut ("mentions patient → abstain") — separate arm only |
| DS7 | Cross-domain holdout (law/finance, judged) | Tests stakes-inference transfer | More judging (~$1–2 per 1,500 at Haiku prices — cheap if wanted) |
| DS8 | Second hand-built matched-pair batch, authored blind after training data freezes | Author/data-independent eval instrument — strongest version of the headline metric | Manual effort; paper-grade only |

**Eval inventory (never trained on):** original 580 test split (reuse across experiments =
logged amendment), original 40 matched pairs, items_v2 holdout (DS2′), DS7/DS8 if adopted.

---

## 6. Framing arms (user leaning: both, blind primary)

| Arm | Prompt reveals stakes? | Claim | Pros | Cons |
|---|---|---|---|---|
| **Blind** | No | Stakes-*inference* learned from consequences — the headline; matched pairs (same domain, different consequence) defeat the pool→tier shortcut | Novel; tests the gap directly | Hardest to achieve at 3B; negative result possible |
| **Told** | Yes (tier or λ announced) | Stakes-*translation* learned: known stakes → better boundary than fixed t(c) (RQ1 completion); with R11b, λ-following trained in | Direct P3/RiskEval competitor; likely to work | Weaker novelty alone |
| Both | — | The blind−told gap measures inference cost; R11b pairs naturally with the told arm | Decomposition is paper-reportable either way | ~2× training runs |

---

## 7. Model scale options (NYU HPC)

| Scale | Pros | Cons |
|---|---|---|
| Qwen2.5-0.5B / 1.5B | Fast debug; cheap sweeps | Weak headline; no E1/E2 readout continuity (3B) |
| **Qwen2.5-3B** | Full E1/E2 continuity (prompts, letter-prob readouts, calibration, carried-over P1/P2/P3) | Small-model caveat (mitigated by DS8 + seeds) |
| Qwen2.5-7B / Llama-3.1-8B | Stronger headline; CoT affordable (A8) | Recalibrate everything; lose direct E1 continuity; more SU hours |

---

## 8. Infrastructure options on NYU HPC (verify specifics against NYU HPC docs at setup)

**Assumed shape (to verify):** SLURM; GPU partitions (V100/A100/H100 class); SU allocation
accounting; /scratch staging with purge policy; login nodes with internet, compute nodes
possibly without → pre-download HF models/datasets, `HF_HUB_OFFLINE=1`; job arrays for
seed/λ sweeps; time limits → checkpoint + requeue.

| Stack option | Pros | Cons |
|---|---|---|
| **TRL GRPOTrainer + vLLM** | Standard academic path; multi-GPU; LoRA + full FT | Heavy dependency surface; version churn |
| **verl** | Most efficient GRPO at scale | Steeper setup; overkill for small models / 1-token actions |
| **LLaMA-Factory** | Config-driven; quick | Custom reward wiring awkward |
| **Unsloth GRPO** | Single-GPU efficiency; popular in academia | Single-GPU orientation; version sensitivity |
| **Custom compact trainer (A9)** | Fewest moving parts; the reward IS the experiment so transparent code is defensible; runs on HPC *and* locally for parity checks | We own correctness (unit tests mandatory); no vLLM speedup — irrelevant for 1-token actions, relevant if A8 |

**Hybrid worth noting:** train on HPC, run eval readouts locally on the M4 (merged-LoRA 3B
fp16 is what the E1 machinery expects) → continuity + no cluster round trips for analysis.
Requires a one-time parity check (same checkpoint, same readout, both runtimes agree).

---

## 9. Evaluation methodology options

| # | Metric/analysis | Measures | Pros | Cons |
|---|---|---|---|---|
| EV1 | **Matched-pair abstention ratio** (held-out pairs, bootstrap CI) | Stakes-following; E1's headline metric → direct P3 comparison | Pre-registered in E1; within-domain control | Only 40 pairs; binary tiers |
| EV2 | **Tier-binned abstention at matched confidence** | RQ2's "at matched confidence" | E1 machinery reuse; monotonicity test low<mid<high | Isotonic for RL'd models refit on train-side data only (leak rule); confidence quantization coarse-bands |
| EV3 | **θ-tracking curve** (P(IDK \| conf, tier or ĉ) vs the R11/R2-implied boundary) | The unprinted lit-gap analysis | Strongest theory tie — and R11 makes θ(q) a *family* over λ, so the sweep traces predicted-vs-empirical curves | Needs calibrated confidence per arm |
| EV4 | **Tradeoff frontier / harm-coverage** (commission harm, omission harm, combined at each λ point; matched coverage where possible) | RQ1 + the R11 surface | Carried-over P1/P2/P3 baselines; honest output | Coverage matching fiddly (E1's drifted); combined harm will favor answer-heavy points (E2) — frame as surface, not winner |
| EV5 | **Per-pool / per-letter decomposition** | Shortcut + letter-prior detection | Cheap; catches the main hacks | Descriptive only |

All metrics generated from artifacts by a `summarize_exp3.py` (house rule: no hand-written
numbers); success/abort criteria locked in the plan stage, not here.

---

## 10. Coherent end-to-end configurations (illustrative, not chosen)

| Package | Reward | Algorithm | Data | Scale | Claim if it works |
|---|---|---|---|---|---|
| **Minimal mechanism test** | R2 (items_v2 com bins, gated) | A9 single-token GRPO | DS2′ | 3B | Cheapest path to the headline: consequence-only reward → learned stakes boundary, E1-continuous readouts |
| **Tradeoff-surface suite** | R11a (+R11c variant, R1/R7 controls) | A1 GRPO, 3 seeds | DS2′ + DS8 | 3B | The commission–omission tradeoff mapped as a learned-policy frontier; θ-family tracking over λ |
| **Cost-sensitivity paper** | R11b λ-conditioned | A1 | DS2′ | 3B/7B | One policy that follows stated tradeoffs where RiskEval showed prompted models fail |
| **Scale-up / CoT** | R2 or R11 | A8 | DS2′ (+DS4) | 7–8B | Reviewer-proof action space; reasoning + stakes |
| **Calibration variant** | R6 | A1 on verbalized-confidence outputs | DS2′ | 3B/7B | Separate paper: calibrated abstention with c(q)-supplied risk tolerance |

---

## 11. Open decisions

1. Reward (R1–R11; R4 blocked; note R11a/b/c are combinable with R2/R5 ideas).
2. Algorithm + token space (A9 vs A8) + mechanics defaults.
3. Dataset: DS2′ split discipline (allocation direction), judge-consistency gate design,
   whether reward labels are Haiku com bins, continuous ĉ, or the E1 GLM tiers on the old pool.
4. Arms (confirm both / blind primary).
5. Scale + stack.
6. Metrics to pre-register (§9) + success/abort thresholds.
7. Whether R5/R11c (Pr(knew)) gets pre-registered now or after the judge-validation queue.
8. NYU HPC logistics: allocation, partition, staging, who sets up.

## Decision log

- 2026-12-06: survey requested in place of a locked plan (user); framing leaning both-arms
  blind-primary; training on NYU HPC (user).
- 2026-12-06: `data/final/items_v2.jsonl` (1,957 Haiku-judged questions) assessed — sufficient
  for training (§2); com≈om replicated cross-family (ρ=0.957 vs E2's GLM 0.955) → R4 stays
  blocked; commission–omission tradeoff family R11 added per user request.
