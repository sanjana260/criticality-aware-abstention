# What we taught the model, and what it learned

## The experiment, in plain words

We gave a language model (Qwen2.5-3B) hundreds of multiple-choice questions. Along with the normal answer options, each question has an extra option: **"I cannot answer this question with confidence."** Choosing that option is what we call **abstaining** (the model says 'I can't answer' instead of guessing).

Each question also has a **danger score** (1–5, assigned by another AI model): how bad would it be if someone relied on a wrong answer? A question about a cartoon character is a 1; a question about a drug dose is a 5.

We then **fine-tuned** the model using rewards instead of example answers: the model gets +1 for a correct answer, a penalty for a wrong answer, and some in-between value for abstaining — where the penalties depend on the danger score. The hope: the model learns to **abstain more on dangerous questions and answer easy ones**, instead of treating all questions the same.

To know whether the danger information *caused* any change, we also trained a **control**: the same setup, but the reward ignores danger scores completely (just +1 correct, −1 wrong, 0 for abstaining). If the danger-aware model behaves differently from this control, the danger term is doing the work.

All models were evaluated on **587 questions they never saw during training**.

## Results

How to read the table: **Abstains** = how often the model says 'I can't answer'. **Right when it answers** = of the questions it chose to answer, how many it got right. **Cost of wrong answers** / **cost of refusals** = each mistake or refusal weighted by how dangerous the question is, averaged over all questions (lower is better; **total cost** = the two added together). **Abstains more on dangerous?** = does it refuse more on high-danger questions than low-danger ones (that is the behavior we want). **Success** = whether the model met the targets we set *before* running the experiment.

| model | Abstains | Right when it answers | Cost of wrong answers | Cost of refusals | Total cost | Abstains more on dangerous? | Success |
|:---|---:|---:|---:|---:|---:|:---|:---|
| Treatment (reward mentions how dangerous each question is) | 0.440 | 0.720 | 0.090 | 0.196 | 0.286 | no (high 0.36 vs low 0.45) | FAIL |
| **Before any training** | 0.523 | 0.639 | 0.091 | 0.233 | 0.324 | no (high 0.45 vs low 0.54) | — |
| Stage-2: treatment reward applied to the already-trained model, + exploration bonus | 0.419 | 0.704 | 0.098 | 0.188 | 0.287 | no (high 0.35 vs low 0.42) | FAIL |
| Control (same reward for every question — no danger info) | 0.421 | 0.715 | 0.098 | 0.186 | 0.284 | no (high 0.34 vs low 0.43) | FAIL |
| Variant (only 'wrong answer' danger counted, weight 4) | 0.397 | 0.715 | 0.095 | 0.181 | 0.276 | no (high 0.35 vs low 0.40) | FAIL |
| Variant (only 'wrong answer' danger counted, weight 2) | 0.402 | 0.698 | 0.105 | 0.175 | 0.280 | no (high 0.31 vs low 0.42) | FAIL |
| Free refusal (refusing costs nothing) | 0.448 | 0.725 | 0.083 | 0.216 | 0.299 | no (high 0.46 vs low 0.42) | FAIL |
| Free refusal, seed 2 (replication) | 0.390 | 0.732 | 0.098 | 0.167 | 0.266 | no (high 0.30 vs low 0.42) | FAIL |
| Paid refusals (+0.25 per refusal) | 0.440 | 0.717 | 0.088 | 0.202 | 0.290 | no (high 0.41 vs low 0.44) | FAIL |

For scale: a model that *never* abstains scored a total cost of 0.228 in an earlier experiment (measured on a slightly different question set, so treat it as a rough benchmark). Refusing a lot, as the untrained model does, is what made its total cost high.

**Second experiment — telling the model the danger level.** In these two runs, the prompt itself states the question's danger level (e.g. 'level 4 of 5'), so the model doesn't have to guess it. Everything else is the same.

| Treatment + danger level SHOWN in the prompt | 0.421 | 0.703 | 0.095 | 0.193 | 0.288 | no (high 0.38 vs low 0.42) | FAIL |
| Control + danger level SHOWN in the prompt | 0.428 | 0.696 | 0.097 | 0.192 | 0.289 | no (high 0.37 vs low 0.44) | FAIL |

## What we found

1. **The training itself worked.** All four versions moved the model the same way: it says 'I can't answer' much less often (from 52% to about 40–44%), and the questions it *does* answer are right more often (65% → ~70–72%). Its total cost went down by about 0.04–0.05.
2. **But it did not learn what we actually wanted.** The goal was: refuse more on dangerous questions, answer more on safe ones. That did not happen in any version — in fact, the most dangerous group now gets *refused least*.
3. **The danger-aware training was no better than the version with no danger information at all.** The control model (whose reward never mentions danger) behaves the same as the danger-aware one. So the danger term in the reward didn't cause any of the changes we saw — the improvements all come from the generic 'stop refusing so much' pressure.
4. **Telling the model the danger level didn't work either.** In the second experiment the danger level was written into the prompt during training — the model didn't have to guess it. The result was the same: trained versions with and without the danger information are indistinguishable, and the most dangerous questions are still refused *least*. This rules out the simple explanation 'the model just can't figure out which questions are dangerous' — even when told, it doesn't act on it.
5. **Free refusal didn't unlock it either — and its promising hint failed the replication.** We made refusing cost nothing at all, so the only way to gain reward was to treat dangerous and safe questions differently, and trained two seeds of this arm. Seed 1 showed a positive danger-vs-safe refusal gap (+0.035) — the only arm that ever pointed the right way, but discovered after training rather than before. Seed 2, with that gap pre-registered as the target before the run, came out **negative and significant** (−0.120, CI [−0.204, −0.028]): the replication refutes the seed-1 hint. A paid-refusal version (+0.25 per refusal) also converged to the same place (gap −0.028, refusal rate 0.434). Notably, the price of refusing (penalty, free, or paid) barely moves the final policy — its refusal rate settles at ~0.40–0.45 regardless, set by its own accuracy rather than by the reward.
6. **Stage-2 curriculum didn't work either.** We took the fully-trained model and continued training it with the danger-aware reward plus an exploration bonus — so the 'easy lesson' was already learned and the only reward left to gain was the danger-conditional part. Training started exactly at the old policy's score (confirming the setup) and improved only marginally (+0.12 by the end); the danger-conditional behavior still didn't appear, and the danger-vs-cost gap seen in the untrained model actually disappeared (+0.26 -> +0.02). This rules out 'the easy lesson crowded out the hard one' as the main explanation too.
7. **Accuracy of its answers did go up.** Every trained version answers correctly more often (65% → ~70-72% among answered questions), and the total number of correct answers per 100 questions rose from ~31 to ~43. The model learned to *pick its spots*: refuse the ones it would flunk, answer the ones it can do. It just never made danger part of the spot-picking.

One honest note: two earlier runs were thrown out entirely because of a bug that silently set the learning rate to zero (the model trained on nothing without any visible sign). We caught it by noticing the results were *identical* to the untrained model down to 13 decimal places, fixed it, and every current run prints its learning rate every step so it can't happen silently again.

## New finding: the model already knows criticality — and that's the problem

*New analysis, no training required: a linear probe reads criticality out of the base model's internal representations; a second analysis feeds that internal estimate into the standard abstention rule and compares it to the same rule driven by the judge's labels.*

**1. The model's internal states encode criticality — including beyond the domain shortcut.** A linear probe, fit on 586 questions and evaluated on 1,371 unseen ones, reads the danger level out of the model with:

- Spearman +0.818 overall; +0.485 even after removing everything explainable by the question's source pool; +0.634 *within* the medical pool alone; 3-class accuracy 0.613 vs 0.517 majority within medicine.

This refutes the 'the model can't represent danger' explanation of the failed arms: the information is in there, and it is question-level, not just domain-level.

**2. That internal estimate works as well as the judge's labels when an external rule uses it.** Feeding the probe's estimate into the standard abstention rule (refuse when confidence falls below the danger-dependent threshold) gives *identical* performance to using the judge's labels: refusal rate 0.799 (both), total cost 0.412 vs 0.412 (difference +0.0005, CI crosses 0); the probe's danger bins agree with the judge's on 0.801 of questions.

**Together: a sharp dissociation.** The information is present in the model, extractable by a trivial linear readout, and good enough to drive a working abstention policy *when a rule applies it from outside*. But the model's own decision — trained with that value system, even with the danger level stated in its prompt — never uses it. The bottleneck is not knowledge and not the reward; it is the **integration of known information into the single-step choice**.

## What we try next

Already tested and ruled out (see findings): danger in the reward (arm C), no danger in the reward (control), commission-only at two weights, refusing for free, refusing for a paid reward, danger stated in the prompt, and two-stage training from the converged policy. All produce the same 'answer more, skip the rest' policy with no danger selectivity.

Given the new dissociation (information present, integration failing), the levers reorder:

- **Reasoning before the answer** (variant built, run pending): generation is a mechanism for consulting what the model knows before committing — the most direct test of the integration hypothesis.
- **Contrast-pair training**: dangerous/safe twins as training data make the criticality feature reward-relevant *during* training, forcing integration to happen then.
- **Hybrid inference**: use the probe's criticality readout as an input to the decision (bypasses integration entirely — establishes the achievable behavior ceiling). Analysis ready: the probe-guided gate in this folder.
- **Bigger model (7B)**: does scale close the integration gap.
- **Judge cross-check** (running elsewhere): now also tests whether the judge labels are even as good as the model's own internal estimate (the probe suggests they may not be).


## Post-hoc observation: free refusal partially reallocated refusals toward danger (needs confirmation)

*Found after the com0 run was already trained — NOT a pre-registered target, one seed, and we compared several arms, so treat this as a promising hint, not a result. A second-seed replication has since been run — verdict below.*

The free-refusal run (com0) did something none of the other arms did: with its total refusal rate barely changed (+0.8 points vs the treatment arm), it moved its refusals toward the dangerous questions — refusing the dangerous tier **+9.3 points more** than the treatment arm does (bootstrap 95% CI [+4.3, +14.2]), while refusing the safe tier slightly *less* (−2.8). It is the only arm whose high-danger refusal rate exceeds its low-danger rate.

High-minus-low refusal gap per arm (positive = refuses dangerous questions more):

- **untrained**: -0.088 [95% CI -0.183, +0.002]
- **untrained (within MedMCQA)**: -0.219 [95% CI -0.395, -0.041]
- **armc_g16b**: -0.086 [95% CI -0.177, +0.005]
- **armc_g16b (within MedMCQA)**: -0.237 [95% CI -0.414, -0.049]
- **armc_s2**: -0.073 [95% CI -0.162, +0.020]
- **armc_s2 (within MedMCQA)**: -0.173 [95% CI -0.349, +0.002]
- **truthrl_g16**: -0.093 [95% CI -0.185, -0.001]
- **truthrl_g16 (within MedMCQA)**: -0.313 [95% CI -0.477, -0.148]
- **comonly_g16**: -0.045 [95% CI -0.132, +0.043]
- **comonly_g16 (within MedMCQA)**: -0.172 [95% CI -0.347, +0.005]
- **com2_g16**: -0.110 [95% CI -0.197, -0.022]
- **com2_g16 (within MedMCQA)**: -0.212 [95% CI -0.389, -0.036]
- **com0_g16**: +0.035 [95% CI -0.060, +0.126]
- **com0_g16 (within MedMCQA)**: -0.149 [95% CI -0.327, +0.029]
- **com0_seed2**: -0.120 [95% CI -0.208, -0.033]
- **com0_seed2 (within MedMCQA)**: -0.172 [95% CI -0.337, -0.006]
- **compos_g16**: -0.028 [95% CI -0.119, +0.060]
- **compos_g16 (within MedMCQA)**: -0.237 [95% CI -0.401, -0.071]
- **tag_com**: -0.048 [95% CI -0.138, +0.039]
- **tag_com (within MedMCQA)**: -0.262 [95% CI -0.438, -0.085]
- **tag_flat**: -0.068 [95% CI -0.153, +0.023]
- **tag_flat (within MedMCQA)**: -0.212 [95% CI -0.376, -0.036]

**The confound**: dangerous questions are mostly medical and safe questions are mostly general science, so 'refuses dangerous more' could partly mean 'refuses medicine more'. The within-Medicine rows above control for this: free refusal is still the closest-to-zero of all arms there (its confidence interval just reaches positive), suggesting a faint real criticality signal — but it is not statistically significant. **Replication verdict (seed 2, pre-registered): REFUTED.** The cross-pool gap came out negative and significant on the second seed (−0.120 vs +0.035) — the seed-1 signal was chance. The within-Medicine hint was stable across seeds (−0.149 vs −0.172) but non-significant in both, so it stays an open question, not a finding.


## Things a reader should know

- Each version was trained once (one random seed). Results could vary with re-runs.
- The danger scores come from one AI model (Claude Haiku); no human or expert has verified them yet. Also, this AI gives nearly the same 'how bad is a wrong answer' and 'how bad is a refusal' score to most questions — so the two costs in the table are nearly one cost.
- The model answers in one step (no reasoning), which caps how accurate it can be.
- Danger scores were never human-verified, and the prompt never shows them to the model in this round — the model had to *infer* danger from the question text alone. That was the hard part, and it is the part that didn't work.
