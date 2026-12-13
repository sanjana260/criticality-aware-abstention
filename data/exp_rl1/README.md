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
- 2026-12-13 (**CURRICULUM + EXPLORATION AMENDMENT, user-approved**): after RL 3's
  result (real learning, but only the "answer more" gradient; tier slope absent;
  entropy collapsed to 0.01 by epoch 8 — policy froze before per-question tuning),
  two interventions are enabled for RL 4:
  (1) **Stage-2 curriculum** (`INIT_ADAPTER` / `--init-adapter`): initialize from a
  converged policy's adapter (armc_g16b/adapter_final) so the dominant "answer more"
  gradient is already exhausted and the remaining reward gradient is the tier-
  conditional one (KARL's two-stage motivation);
  (2) **Entropy bonus** (`ENTROPY_BONUS` / `--entropy-bonus`, e.g. 0.01): keeps the
  sampling distribution alive so per-question alternatives stay reachable.
  Both are recorded in the manifest and included in the resume config-hash guard.
  RL 4 = run id `armc_s2`: init from armc_g16b/adapter_final, entropy bonus 0.01,
  5 epochs (config hash 00ed66645edd2833).
- 2026-12-13 (**SPLIT AMENDMENT, user-approved**): RL runs move from the committed E3
  split (586 train / 1,371 test) to a fresh **stratified 70/30 re-split** (1,370 train /
  587 eval, pool × com-bin stratified, seed 20261123, split_hash 73fc91d4db930c2d).
  Rationale: with the lr bug fixed, data size is the binding constraint (unique live
  prompts; dead fraction is structural), and baseline readouts cover all 1,957 items so
  P3 etc. are recomputable on the new eval subset. E3 gate numbers in reports are
  labeled as computed on E3's original test-1371 (reference only). Applies to all
  upcoming arms (armc_g16b / truthrl_g16 / comonly_g16).
- 2026-12-13 (**RL 1 AND RL 2 VOIDED — learning-rate bug**, found 2026-12-13 when RL 2's
  readouts came back byte-identical to RL 1's): `get_linear_schedule_with_warmup` sets
  the optimizer lr to 0 at construction, and the training loop never called
  `scheduler.step()` — so **lr was 0.0 for every step of both runs**; AdamW updates were
  no-ops, the saved adapters were initialization-noise (B=0), and both "trained"
  readouts are byte-identical base-model outputs (md5-verified). The earlier
  "under-training null" diagnosis was wrong: nothing was ever trained. Infra findings
  that survive: cluster pipeline works end-to-end; memory fix (train mode +
  use_cache=False) verified across a 130-step run; parity/readout/eval machinery
  validated; dead_frac ~0.73 at G=16 (saturated questions stay saturated — G does not
  fix exploration). Root-cause fix: `scheduler.step()` per optimizer step + runtime
  assertion (lr must be > 0 by step 2, fires in smoke).
- 2026-12-12 (RL 1 outcome + RL 2): RL 1 (armc_seed0) completed — clean under-training
  null. Adapter applied (mean |dp| 0.001, 4/1371 argmax flips) but behavior identical to
  untrained P3; SUCCESS criteria FAIL; reward flat across epochs. Quantified causes:
  dead_frac ~0.78, per-sample |A| ~0.17, 65 steps. Report: `RL 1/rl1.md`.
  **[SUPERSEDED 2026-12-13: see lr=0 void above — the flat reward was the bug, not the dose.]**
- 2026-12-12 (user-approved, RL 2 = run id `armc_g16`): activates RL 1's pre-registered
  contingency — G 8 -> 16 (dead_frac > 0.7 through epoch 2), epochs 5 -> 10 (~130
  steps). Same reward arm C, lr, batch, prompt format. RL 1 config preserved at git
  de22c26. Entropy-bonus and lr rescues remain OFF unless this run is also flat
  (user decision required first). **[VOIDED 2026-12-13, same lr bug.]**
- 2026-12-08 (user-approved protocol amendment): parity gate rescoped to behavioral
  criteria (argmax>=0.98, Spearman(p_idk)>0.999, mean|dp|<=0.002); max|dlogit| and
  max|dp| demoted to descriptive. Measured on all 586 calib ids (job 25967278,
  L40S, transformers 5.27 vs Mac 5.17): argmax 0.9966 / Spearman 0.99991 / mean|dp|
  0.0012 / max|dlogit| 0.5. Original numeric tolerances derived from fp16 storage
  rounding do not bound cross-hardware kernel drift. Same-day fixes: parity FAIL now
  exits nonzero (halted-run bug); sample_group device mismatch (crashed smoke gate).
