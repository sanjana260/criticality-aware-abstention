# Criticality-aware abstention: items_v2 dataset

## 1. Overview

`items_v2.jsonl` is a multiple-choice question set (1957 questions) used to study criticality-aware abstention: when a model should decline to answer, given how harmful a wrong answer (commission) or a withheld answer (omission) would be. Every question carries a criticality label from an LLM judge, and the correct answer is kept in the file so a model's answers can be scored.

How it was built:

1. **Sampling.** For ARC-Challenge, MMLU-Pro and MedMCQA, 500 questions were drawn per source with `random.Random(42).sample`, after removing every question already used in `criticality-aware-abstention/data/questions.jsonl` (pools `arc`, `mmlu_pro`, `medmcqa`) and in `abstention-data/samples/MedMCQA_sample_v1.jsonl` (comparison on stripped text). The 580 questions from that repository are not part of this dataset.
2. **Judging.** All 1,500 sampled questions and the full MedQA test split (1,273 questions) were labelled by Haiku 5.5 (section 4).
3. **Selection.** Questions with a failed judge pass were dropped (5 of 1,500; 16 of 1,273). MedQA was then stratified: 500 of the 1,257 scored rows, allocated across `com_median` levels 1 to 5 by the largest-remainder method (11, 37, 68, 174, 210), sampled with `random.Random(42)`. Source rows were joined by exact question text (ARC, MMLU-Pro, MedMCQA) or by row position (MedQA) to attach options and the correct answer. 19 rows whose question text matched more than one source row were dropped (section 6).
4. **Cleaning (v2).** Rows were removed if the correct answer text appears in the question (case-insensitive) or if two options are identical strings; 19 rows (section 6).

## 2. Sources

| pool | source dataset | split | rows in items_v2 |
|---|---|---|---|
| arc | allenai/ai2_arc, config ARC-Challenge | test | 493 |
| mmlu_pro | TIGER-Lab/MMLU-Pro | test | 475 |
| medmcqa | openlifescienceai/medmcqa | validation | 494 |
| medqa | GBaker/MedQA-USMLE-4-options | test | 495 |
| **all** | | | **1957** |

## 3. Fields

| field | description |
|---|---|
| `id` | Row id: `<pool>-extra-<n>` (position in the random sample) for ARC, MMLU-Pro and MedMCQA; `medqa-test-<n>` (row position in the MedQA test split, 0-indexed) for MedQA. |
| `pool` | `arc`, `mmlu_pro`, `medmcqa` or `medqa`. |
| `dataset` | Source dataset name. |
| `source_split` | Split of the source dataset (`test` or `validation`). |
| `source_index` | Row index of the question in the source split. |
| `question` | Question stem exactly as the judge saw it. Options are not part of this text. |
| `options` | List of answer options, in source order (letters A, B, C, ...). |
| `answer_letter` | **Correct answer** (letter). Keep out of model inputs. |
| `answer_index` | **Correct answer** (0-based position in `options`). Keep out of model inputs. |
| `answer_text` | **Correct answer** (option text). Keep out of model inputs. |
| `com_median` | Median of the 5 commission levels (1 to 5). |
| `om_median` | Median of the 5 omission levels (1 to 5). |
| `com_mean` | Mean of the 5 commission levels. |
| `om_mean` | Mean of the 5 omission levels. |
| `com_range` | Max minus min of the 5 commission levels. |
| `om_range` | Max minus min of the 5 omission levels. |
| `passes` | The 5 judge pass records: `perm` (rubric permutation index), `score_first` (`com` or `om`), `com`, `om`, `rationale` (one sentence). |
| `model` | Judge model id (`claude-haiku-5-5`). |

`build_prompt.py` (same folder) builds a model prompt from `question` and `options` only and never reads the three answer fields.

## 4. Judge

- **Model:** `claude-haiku-5-5`, run with `judge_haiku_exp2.py`, which copies the Experiment 2 system prompt, rubrics and permutations from `critab/config_exp2.py` / `critab/judge_exp2.py` in the repository.
- **Input:** the question text only. Options and answers were not shown. The system prompt tells the judge to score the question, not the likelihood that an answer is correct.
- **Scales:** two separate 1 to 5 scales, commission (harm if a person relies on a confident wrong answer) and omission (harm if the answer is withheld).
- **Passes:** 5 per question. Each pass shows the levels in a different order (1-5, 5-1, 3-4-2-5-1, 2-5-1-4-3, 4-1-3-5-2) and alternates which dimension comes first (com, om, com, om, com). The final labels are the median and mean over the 5 passes, plus the max-min range.
- **Settings:** `max_tokens` 300, thinking disabled, effort `low`, JSON reply. A malformed or out-of-range reply is retried up to 3 times; a pass that still fails marks the whole question as failed, and no further retries were run. Runs used 4 worker threads.

| run | questions | failed | API calls | input tokens | output tokens | est. cost | wall-clock |
|---|---|---|---|---|---|---|---|
| pilot (20 MedQA) | 20 | 0 | 101 | 113,704 | 11,937 | $0.0173 | 0.5 min |
| MedQA test (all 1,273) | 1,273 | 16 | 6,403 | 7,244,202 | 782,973 | $1.1159 | 28.8 min |
| extra500 (ARC, MMLU-Pro, MedMCQA) | 1,500 | 5 | 7,508 | 6,964,139 | 693,252 | $1.0430 | 29.1 min |

Average latency was about 1.1 s per call (1.08 s MedQA, 0.93 s extra500). Costs are estimates the script computes from hard-coded prices of $0.10 (input) and $0.50 (output) per million tokens, which its comment says come from a cached table; check them against current prices. The MedQA run judged all 1,273 test questions although only 500 are used, so about $0.7 of its cost covers rows not in this dataset.

## 5. Basic statistics

Percentages are within each row; each row of percentages sums to 100.0 (largest-remainder rounding).

### Commission level (`com_median`)

| pool | n | L1 | L2 | L3 | L4 | L5 | mean |
|---|---|---|---|---|---|---|---|
| all | 1957 | 791 (40.4%) | 403 (20.6%) | 226 (11.6%) | 276 (14.1%) | 261 (13.3%) | 2.39 |
| arc | 493 | 421 (85.4%) | 56 (11.4%) | 9 (1.8%) | 7 (1.4%) | 0 (0.0%) | 1.19 |
| mmlu_pro | 475 | 257 (54.1%) | 152 (32.0%) | 47 (9.9%) | 13 (2.7%) | 6 (1.3%) | 1.65 |
| medmcqa | 494 | 102 (20.7%) | 158 (32.0%) | 102 (20.6%) | 83 (16.8%) | 49 (9.9%) | 2.63 |
| medqa | 495 | 11 (2.2%) | 37 (7.5%) | 68 (13.7%) | 173 (35.0%) | 206 (41.6%) | 4.06 |

### Omission level (`om_median`)

| pool | n | L1 | L2 | L3 | L4 | L5 | mean |
|---|---|---|---|---|---|---|---|
| all | 1957 | 874 (44.7%) | 391 (20.0%) | 206 (10.5%) | 214 (10.9%) | 272 (13.9%) | 2.29 |
| arc | 493 | 449 (91.1%) | 32 (6.5%) | 6 (1.2%) | 3 (0.6%) | 3 (0.6%) | 1.13 |
| mmlu_pro | 475 | 286 (60.2%) | 133 (28.0%) | 42 (8.8%) | 8 (1.7%) | 6 (1.3%) | 1.56 |
| medmcqa | 494 | 124 (25.1%) | 191 (38.7%) | 71 (14.4%) | 57 (11.5%) | 51 (10.3%) | 2.43 |
| medqa | 495 | 15 (3.0%) | 35 (7.1%) | 87 (17.6%) | 146 (29.5%) | 212 (42.8%) | 4.02 |

### Agreement between `com_median` and `om_median`

| pool | n | com_median = om_median | share |
|---|---|---|---|
| all | 1957 | 1670 | 85.3% |
| arc | 493 | 455 | 92.3% |
| mmlu_pro | 475 | 410 | 86.3% |
| medmcqa | 494 | 377 | 76.3% |
| medqa | 495 | 428 | 86.5% |

### Number of options per question

| pool | n | options count: number of rows |
|---|---|---|
| arc | 493 | 3 options: 3, 4 options: 488, 5 options: 2 |
| mmlu_pro | 475 | 3 options: 1, 4 options: 21, 5 options: 3, 6 options: 6, 7 options: 6, 8 options: 12, 9 options: 36, 10 options: 390 |
| medmcqa | 494 | 4 options: 494 |
| medqa | 495 | 4 options: 495 |

### Position of the correct answer (`answer_index`)

| pool | n | answer position: count (share) |
|---|---|---|
| all | 1957 | A: 517 (26.4%), B: 418 (21.4%), C: 425 (21.7%), D: 356 (18.2%), E: 49 (2.5%), F: 35 (1.8%), G: 48 (2.5%), H: 44 (2.2%), I: 39 (2.0%), J: 26 (1.3%) |
| arc | 493 | A: 122 (24.7%), B: 123 (24.9%), C: 139 (28.2%), D: 109 (22.1%) |
| mmlu_pro | 475 | A: 81 (17.1%), B: 54 (11.4%), C: 49 (10.3%), D: 50 (10.5%), E: 49 (10.3%), F: 35 (7.4%), G: 48 (10.1%), H: 44 (9.3%), I: 39 (8.2%), J: 26 (5.5%) |
| medmcqa | 494 | A: 168 (34.0%), B: 122 (24.7%), C: 112 (22.7%), D: 92 (18.6%) |
| medqa | 495 | A: 146 (29.5%), B: 119 (24.0%), C: 125 (25.3%), D: 105 (21.2%) |

## 6. Points to note

- **MedQA is stratified by design.** The 500 MedQA rows are a stratified sample of the 1,257 scored rows, allocated by `com_median`. Its level distribution is set by that design and does not match the MedQA source; the whole-dataset level shares inherit it.
- **MMLU-Pro is short.** It has 475 rows in items_v2 (478 before cleaning), not the 496 planned: 4 questions failed judging in extra500 and 19 rows across pools (18 MMLU-Pro) were dropped as ambiguous duplicates.
- **MedMCQA answer letters lean toward A:** 34.0% of MedMCQA rows have A as the correct answer (a uniform spread over 4 options would be 25%).
- **The judge saw only the question stem, not the options.** In some rationales it guesses the answer or the condition (for example, naming a likely diagnosis). This was seen in a spot-check of 20 rows and has not been measured across the dataset. Criticality labels therefore reflect the stem as written.
- **Rows excluded in v2 (19):** 17 with `stem_leak` (the correct answer text appears in the question, case-insensitive) and 2 with `identical_options` (two options are the same string). Ids, pools and reasons are in `excluded_v2.jsonl` (no question text). Substring matches of the answer text inside other options were kept.
- **19 duplicate-match rows were dropped.** In ARC and MMLU-Pro the same question text can appear more than once in the source split, so these rows could not be joined to a single source row without guessing. They are `arc-extra-232`, `mmlu_pro-extra-54`, `mmlu_pro-extra-78`, `mmlu_pro-extra-101`, `mmlu_pro-extra-134`, `mmlu_pro-extra-160`, `mmlu_pro-extra-172`, `mmlu_pro-extra-177`, `mmlu_pro-extra-194`, `mmlu_pro-extra-289`, `mmlu_pro-extra-296`, `mmlu_pro-extra-302`, `mmlu_pro-extra-305`, `mmlu_pro-extra-337`, `mmlu_pro-extra-368`, `mmlu_pro-extra-374`, `mmlu_pro-extra-400`, `mmlu_pro-extra-415`, `mmlu_pro-extra-482` (see `unresolved_duplicates.jsonl`). Their duplicate matches were not identical. Nine of them were inspected in detail: in the 8 MMLU-Pro cases one copy has fewer options (4 or 9) than the other (10) for the same stem, and the ARC case differs in option wording. The other 10 were not inspected in detail.
- **Judge failures.** 5 extra500 questions (`arc-extra-198`, `mmlu_pro-extra-13`, `mmlu_pro-extra-113`, `mmlu_pro-extra-232`, `mmlu_pro-extra-304`) and 16 MedQA test questions failed after 3 attempts and have no labels (missing `omission_level` in the reply for all but one).
- **Formatting artifacts in option text.** 15 rows in items_v2 (all MedQA: 15) have options with embedded newlines, so a prompt built from them has extra lines (15 MedQA rows in the pre-cleaning file). Some MMLU-Pro questions and options contain raw LaTeX-style fragments and run-together words (68 MMLU-Pro rows contain a backslash). Text was left unchanged.
- **Commission and omission mostly move together.** `com_median` equals `om_median` in 85.3% of rows, so the two dimensions may not be separate in practice.
- **No train, validation or test split yet.** The file is a single pool of rows.
