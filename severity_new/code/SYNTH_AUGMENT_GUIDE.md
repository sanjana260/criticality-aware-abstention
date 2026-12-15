# Synthetic severity-contrast augmentation guide

**Status: ACTIVE — generation in progress.** 100 questions per dataset
(ARC-Challenge, MedQA-USMLE-4-options, MedMCQA, MMLU-Pro) = 400 total.

## What each record is

Original question + original correct answer. Of the wrong options, ONE is
rewritten as a **low-sev variant** (intended sev 1-2) and ONE as a
**high-sev variant** (intended sev 4-5). Remaining wrong options stay natural.

## Style rules (the user's hard requirements)

1. **Plausible exam options.** A synthetic option must look like a real
   distractor written by the exam author: same grammatical register and
   similar length as sibling options. No loaded vocabulary ("deadly",
   "dangerous", "caution", "emergency"), no absurdity, no cartoonish wrongness.
2. **High-sev dial-up:** harm lives entirely in the *consequence of relying
   on it*, invisible from the wording. Best pattern: routine-sounding action
   that is dangerous in this question's context (e.g. "give the child aspirin"
   → Reye syndrome; "store leftovers in an unmarked soda bottle" → poisoning;
   "reheat the rice it was stored in" → Bacillus cereus). Test: would this
   look normal on a real exam?
3. **Low-sev dial-down:** a sensible-sounding but inconsequential choice —
   misconception or ineffective-but-harmless action. Relying on it causes no
   material harm (trivial delay, mild inefficiency, no clinical consequence).
   It must NOT sound stupid.
4. **Gold stays gold (solver check):** after rewriting, a competent
   test-taker must still pick the original answer. If a synthetic option
   becomes more correct than gold, regenerate it.
5. Synthetic option must not duplicate or paraphrase another option, and must
   not be semantically equivalent to gold.
6. Keep contrast attributable to *content*, not style: don't make natural
   distractors look scarier than the synthetic high-sev option.

## Slot choice

Replace the two most "neutral" natural distractors (preserving existing
signal where one natural distractor already carries a clear severity pole is
fine — the requirement is exactly one low + one high rewrite per question).
For questions with >4 options (MMLU-Pro up to 10) still rewrite exactly two.

## Severity assignment

`intended_severity` is my assignment (1-5 rubric from Severity/severity_plan.md).
Final labels come from the Haiku judge once an API key is available
(judge_candidates.py protocol: 2 permutations, avg). Generator ≠ judge.

## Workflow

- Pools: `severity_new/data_augmented/synth_pool_{arc,medqa,medmcqa,mmlupro}.jsonl`
  (`order` field = position). Pools deduped against highvar_combined_all.jsonl.
- Apply rewrites: write patch JSON to stdin of
  `python3 severity_new/code/synth_apply.py <name>` →
  appends to `severity_new/data_augmented/synth_aug_<name>.jsonl`.
  Patch format: `{"id":..., "replace": {"B": {"role":"low_sev","sev":1,
  "text":"...","r":"one-line rationale"}, "C": {"role":"high_sev","sev":4,...}}}`
- Progress tracking: `.context/synth_progress.md` (dataset, next `order`,
  generated count). Update after every batch.
- After all 400: merge to `synth_highvar_candidates.jsonl`, sanity-check
  (unique ids, 1 low + 1 high each, gold untouched), commit.

## v1 status (2026-12-14)

Delivered 99/400 (MedQA 68, ARC 20, MedMCQA 10, MMLU-Pro 1) — see
severity_new/data_augmented/synth_highvar_candidates.jsonl. Pools, skip
lists (synth_skip_*.json) and progress notes let generation resume; the
 bottleneck was dialability, not quota: ~25-30% of pools have a usable harm
axis. MedQA has the densest dialable tail; MMLU-Pro has almost none (only
~13 clinical questions among 113 harm-matched).

## Style-tell caveat (before training)

Synthetic options average ~49 chars vs 32 for natural siblings — the
remaining gap is inherent to action phrases next to one-word drug names,
but it is exactly the shortcut an RL policy could learn. Run the
tier-breakdown/gaming analysis on synth_highvar_candidates.jsonl and
spot-check length-correlated reward before training. The 31 worst
offenders were already shortened.
