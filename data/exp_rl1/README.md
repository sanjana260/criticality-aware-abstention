# data/exp_rl1 — RL 1 artifacts (arm C, λ=(4, 0.5))

Decision log and provenance for the RL 1 data namespace. See the approved plan
(.claude/plans/okay-start-creating-a-mighty-firefly.md) and `rl_options.md`.

## Files

- `train_prompts.jsonl` — 586 calib questions (the RL training set). Fields: id, pool,
  domain, question, options, gold_idx, idk_idx, letters, com_median, om_median, split.
- `eval_manifest.jsonl` — 1,371 test questions (never trained on), same fields.
- `prep_manifest.json` — provenance: git sha, seed, `split_hash` (pins the committed
  id→split assignment from `data/inf/with_idk/calibrated_v2.jsonl`; resumes refuse on
  mismatch), tier counts.
- `gate/` — judge cross-check cache (`judged.jsonl`, resumable) + log.
- Per-run subdirectories (`armc_seed0/`, smoke under `data/exp_rl1_smoke/`):
  `train_log.jsonl` (per-step metrics), `state.pt` (rolling), `adapter_*/`,
  `readout_test.jsonl`, `readout_calib.jsonl`, `run_manifest.json`.

## Decision log

- 2026-12-07: namespace created. Options/letters read VERBATIM from
  `data/inf/with_idk/questions_v2.jsonl` (E1 shuffle, byte-identical prompts to the E3 P3
  arm); split read VERBATIM from `data/inf/with_idk/calibrated_v2.jsonl` (586/1371, seed
  20261123) — never recomputed; com/om medians joined from the same file (Haiku 5.5
  judge, see `data/final/README.md`).
- 2026-12-07: pre-registered reward/monitors/success criteria frozen in
  `critab/config_rl1.py` before any test-split metric (approved plan, M1).
- 2026-12-07: judge cross-check (GLM E2 rubric vs Haiku, 60 stratified questions) added as
  launch gate per user decision.
- 2026-12-07 (user decision): gate DEFERRED past the cluster smoke — glm-5.3 is
  rate-limited (Coding-Plan window; standard endpoint lacks balance for 5.3, glm-4.6
  available as logged-deviation fallback). The gate result gates the FULL run, not the
  smoke. `scripts/judge_gate_rl1.py` is resumable/cached for whenever the window resets.
- 2026-12-08 (user-approved protocol amendment): parity gate rescoped to behavioral
  criteria (argmax>=0.98, Spearman(p_idk)>0.999, mean|dp|<=0.002); max|dlogit| and
  max|dp| demoted to descriptive. Measured on all 586 calib ids (job 25967278,
  L40S, transformers 5.27 vs Mac 5.17): argmax 0.9966 / Spearman 0.99991 / mean|dp|
  0.0012 / max|dlogit| 0.5. Original numeric tolerances derived from fp16 storage
  rounding do not bound cross-hardware kernel drift. Same-day fixes: parity FAIL now
  exits nonzero (halted-run bug); sample_group device mismatch (crashed smoke gate).
