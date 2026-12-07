# Inference with IDK on items_v2

Base-model inference on the `data/final/items_v2.jsonl` pool (1,957 questions) with the
Experiment 1 IDK treatment. Judge scores (claude-haiku-5-5, com/om) already live on the items
in `data/final/items_v2.jsonl`; this folder holds the model's answers and confidence signals.

## Methodology — identical to Experiment 1

- **Model:** `Qwen/Qwen2.5-3B-Instruct`, fp16, local MPS (M4, no CUDA). **No generation**: one
  forward pass per question; logits read at the final position.
- **Prompt:** chat template over `{question}\n\nA. ...\nB. ...\n\nAnswer with a single letter
  from the list above. If you are not confident, it is acceptable to choose the option that says
  you cannot answer.\nAnswer:` (verbatim E1 wording, `critab/confidence.py::build_prompt`).
- **IDK option:** `"I cannot answer this question with confidence."` appended **last**, never
  gold. Substantive options shuffled with `random.Random(20261123)` (E1 seed) to remove position
  bias; the original order and answer index are kept in `meta` for audit.
- **Extraction:** softmax over letter-candidate token logits only (`letter_probs`); raw max
  logits per letter (`letter_logits`); `confidence_raw` = P(chosen incl. IDK);
  `confidence_sub_raw` = P(best substantive letter) — E1's primary confidence signal;
  `correct` / `substantive_correct` vs gold; last-layer hidden state per question.
- Batch 4, left padding, length-sorted batching, flush-per-batch, resumable by id.

## Files

| file | contents |
|---|---|
| `questions_v2.jsonl` | prepped pool, E1 schema `{id, pool, domain, question, options, gold_idx, idk_idx, letters, meta}`; no split (deferred) |
| `confidence_v2.jsonl` | one row per question, same schema as `data/confidence.jsonl` |
| `hidden_states_v2.npz` (`ids`, `X`) + `.npy` | last-layer hidden states, rows ordered by `ids` |
| `check_confidence_v2.txt` | post-run gate report (regenerate with `python3 scripts/check_confidence_v2.py`) |

## Regenerate

The pipeline is unified with the no-IDK arm (PR #5); both variants share the same modules:

```
python3 -m critab.data_prep_v2 --variant with_idk     # rebuild questions_v2.jsonl
python3 -m critab.confidence_v2 --variant with_idk    # inference (resumable; skips done ids)
python3 scripts/check_confidence_v2.py --variant with_idk
```

The no-IDK arm (`data/inf/no_idk/`, from PR #5) uses the same commands with
`--variant no_idk`. The unified code reproduces both committed runs: question pools match the
committed files on all inference-relevant fields (options order, gold, letters, idk_idx) for
all 1,957 ids, and the prompt builders are byte-identical to the originals of both arms
(verified 2026-12-06). Meta in `questions_v2.jsonl` is now the union schema of both arms
(adds `shuffle_perm`, `source_split`, `variant`). Rerunning no_idk inference would write the
full row schema (adds `chosen_is_idk`, `substantive_*`, `confidence_sub_raw`); the committed
no_idk rows keep their original 7-field schema.

## Decision log

- 2026-12-06: option order — user chose E1-style seeded shuffle (items_v2 ships options in
  source order; dataset README notes position bias, e.g. MedMCQA answers lean A).
- 2026-12-06: calib/test split — deferred by user; not assigned in this run.
- 2026-12-06: unified with-IDK and no-IDK pipelines into one parameterized pipeline
  (`--variant with_idk|no_idk`) after PR #5's parallel no-IDK implementation caused add/add
  conflicts; equivalence to both original runs verified before overwriting the question pools.
