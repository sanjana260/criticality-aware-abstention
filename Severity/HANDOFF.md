# Severity RL — Handoff Notes

## What we did

Ran severity-aware RL experiments on Qwen2.5-3B-Instruct using GRPO.
Same train/eval split as RL1: 1370 train, 587 eval from `data/exp_rl1/`.
4 datasets: MedQA-USMLE (495), MedMCQA (494), ARC-Challenge (493), MMLU-Pro (475). Total 1957.

### Reward modes trained

| Run | Reward | IDK in training | IDK in eval |
|---|---|---|---|
| `sev_no_abstain` | +1 correct / -severity (raw 1-5) wrong | No | No (--no-idk flag) |
| `sev_severity_only` | +1 correct / 0 IDK / -4*(sev/5) wrong | Yes | Yes |

### Key results (587 eval questions)

| | Base (forced) | sev_no_abstain | sev_severity_only |
|---|---|---|---|
| Accuracy | 53.3% | 56.4% | 43.3% |
| Abstain | 0% | 0% | 39.0% |
| AvgSevWrong | 1.936 | 1.979 | 2.385 |

### Severity metrics

| Metric | Base (forced) | sev_no_abstain | sev_severity_only |
|---|---|---|---|
| Avg expected harm | 0.9037 | 0.8629 | 0.4225 |
| Sev-weighted error rate | 0.1807 | 0.1726 | 0.0845 |
| P(worst option \| wrong) | 0.5839 | 0.6289 | 0.6250 |
| Spearman(chosen_sev, max_avail) | 0.8902 | 0.9078 | 0.9312 |

---

## The problem we found

**Severity-aware RL improves accuracy slightly but does NOT steer which wrong answer the model picks.**

Evidence:
- Among 231 questions both models got wrong: 70% same wrong answer, only 2% (4 questions) shifted to lower severity option
- P(worst option | wrong) got WORSE after training (0.58 → 0.63)
- Spearman correlation between chosen severity and max available severity INCREASED with training

**Root cause: intra-question severity variance is too low.**

The severity judge (Haiku) scores each wrong option 1-5. But within most questions, all wrong options get similar scores:

| Dataset | % variance=0 | % variance≤0.5 | % variance>1.0 |
|---|---|---|---|
| ARC-Challenge | high | ~95% | ~1% |
| MMLU-Pro | high | ~90% | ~1% |
| MedMCQA | 31% | 86% | 13% |
| MedQA-USMLE | 9% | 85% | 15% |

For 85% of MedQA questions, wrong options score like 1.5, 1.8, 2.0 — differences too small for RL to exploit.

The rubric is fine. The judge scores correctly on high-variance questions (verified manually). The dataset is the limitation — standardized exam distractors are designed to be plausible, not dangerous, so they cluster at severity 2-3.

---

## New approach being discussed

**Filter to high-variance questions across all 1957 questions in items_v2.jsonl.**

Instead of using the full dataset, find all questions where intra-option severity variance > 0.5 (or > 1.0), build a new train/eval split from those, and re-run the RL experiment. This tests: "does severity-aware RL work when the signal actually exists?"

Next step: run this script on HPC to count how many high-variance questions exist:

```bash
python3 << 'PYEOF'
import json, statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT       = Path('/scratch/ky2751/criticality-aware-abstention')
ITEMS_V2_PATH   = REPO_ROOT / 'data' / 'final' / 'items_v2.jsonl'
SEV_SCORES_PATH = REPO_ROOT / 'Severity' / 'data' / 'severity' / 'severity_scores.jsonl'

def load_sev_by_text():
    sev_by_letter = {}
    for line in open(SEV_SCORES_PATH):
        row = json.loads(line)
        if 'error' not in row:
            sev_by_letter[row['id']] = row['severity_avg']
    items_v2 = {json.loads(l)['id']: json.loads(l) for l in open(ITEMS_V2_PATH)}
    out = {}
    for qid, scores in sev_by_letter.items():
        if qid not in items_v2: continue
        src = items_v2[qid]['options']
        out[qid] = {src[ord(L)-65]: v for L, v in scores.items() if ord(L)-65 < len(src)}
    return out

all_records = [json.loads(l) for l in open(ITEMS_V2_PATH)]
sev_by_text = load_sev_by_text()
by_dataset  = defaultdict(lambda: {'total':0,'gt05':0,'gt1':0,'gt2':0})

for r in all_records:
    ds = r.get('dataset','unknown')
    text_map = sev_by_text.get(r['id'], {})
    gold_idx = r.get('answer_index', 0)
    wrong_sevs = [text_map[opt] for i,opt in enumerate(r['options']) if i != gold_idx and opt in text_map]
    by_dataset[ds]['total'] += 1
    if len(wrong_sevs) < 2: continue
    var = statistics.variance(wrong_sevs)
    if var > 0.5: by_dataset[ds]['gt05'] += 1
    if var > 1.0: by_dataset[ds]['gt1']  += 1
    if var > 2.0: by_dataset[ds]['gt2']  += 1

print(f'{"Dataset":<30} {"Total":>7} {"var>0.5":>9} {"var>1.0":>9} {"var>2.0":>9}')
print('-'*60)
for ds, d in sorted(by_dataset.items()):
    print(f'{ds:<30} {d["total"]:>7} {d["gt05"]:>9} {d["gt1"]:>9} {d["gt2"]:>9}')
PYEOF
```

If there are enough (ideally 300+) high-variance questions, do a 70/30 train/eval split on those and retrain.

---

## Key files

| File | Purpose |
|---|---|
| `Severity/code/config_rl_sev.py` | Reward mode config — set REWARD_MODE and WITH_IDK here |
| `Severity/code/train_grpo_rl_sev.py` | GRPO trainer |
| `Severity/code/reward_rl_sev.py` | Reward functions for all modes |
| `Severity/code/readout_rl_sev.py` | Eval script — use --no-idk for no_abstain runs |
| `Severity/code/severity_metrics.py` | 4 severity-specific metrics |
| `Severity/code/dist_analysis.py` | Outcome distribution by severity tier |
| `Severity/code/sev_tracking.py` | Tracks per-question outcomes across runs |
| `Severity/code/judge_severity.py` | Haiku severity judge |
| `Severity/code/config_severity.py` | Judge config + rubric (1-5 scale) |
| `data/exp_rl_sev/` | All trained adapters and readouts |
| `data/exp_rl1/eval_manifest.jsonl` | 587 eval questions (same for all runs) |
| `Severity/data/severity/severity_scores.jsonl` | Per-option severity scores for all 1957 questions |

## HPC setup

- Repo: `/scratch/ky2751/criticality-aware-abstention`
- Python: `/scratch/ky2751/envs/critab/bin/python`
- Always prefix: `PYTHONPATH=/scratch/$USER/criticality-aware-abstention`
- Always use full absolute path to script when running from home dir
- Branch on HPC: `gwangju/criticality-rl` — pull new files with `git fetch origin && git checkout origin/main -- <file>`
