# HPC playbook (NYU torch cluster)

Battle-tested rules for running this project's SLURM jobs on NYU HPC. Everything
here was learned by breaking it first (jobs 25773782, 25790128, 25823404, …).
When this file and reality disagree, fix this file.

## 1. Cluster layout

- Login nodes `torch-login-{a,b}-*`; CPU nodes `cl*`; GPU nodes `gl*` (L40S) and
  H200 nodes. Submission: `--account=torch_pr_932_general`; GPU arms use
  `--constraint='h200|l40s'` and `--gres=gpu:1`.
- Scratch `/scratch/$USER` (vast FS, petabyte-scale): project at
  `/scratch/$USER/gated-retrieve-abstain`, HF cache at
  `/scratch/$USER/.cache/huggingface`, job logs land in `/scratch/$USER/logs/`
  as `<jobid>_<name>.{out,err}` (from the `#SBATCH --output=/scratch/%u/logs/%j_%x.*` pattern).
- **Login nodes have tight per-user memory caps.** A pip download of the 869 MB
  torch wheel gets OOM-killed there. Consequence: NEVER do heavy installs on a
  login node — either `srun --cpus-per-task=4 --mem=16G --time=02:00:00 --pty /bin/bash`
  and install inside, or `wget -c` the wheel (streams to disk) and
  `pip install <file>`. Long-running anything → `nohup … &` (git cannot prompt
  for credentials under nohup; see §3).

## 2. Environment (one-time per account)

`bash scripts/hpc_bootstrap_env.sh` on a login node — idempotent, does all of:
conda env at `/scratch/$USER/envs/gated` (python 3.11; Miniforge auto-installed
if no conda found), repo clone/ff-update, torch cu126 + `pip install -e
"$PROJECT[quant]"` (bitsandbytes for the quant arms), version sanity print.
Gotchas baked into it:

- pip gets `--retries 10 --timeout 60`; torch cu126 wheel ≈ 869 MB + ~2 GB of
  `nvidia-*` dependency wheels after it.
- The GitHub repo is PRIVATE: a fetch/pull needs a PAT, git cannot prompt under
  nohup → the bootstrap treats update failure as a WARNING (env install needs
  no auth). To keep the clone current: `git config --global credential.helper
  store`, then pull once in the FOREGROUND (Username: github username,
  Password: token from Settings → Developer settings → PAT, `repo` scope).
- **`tabulate` is a real dependency** (pandas `.to_markdown()` lazy-imports it
  in train_probe/eval_probe/summarize_*). It is now in pyproject — if a fresh
  env is built from an old commit, `pip install tabulate` fixes the
  "pipeline died after the work was done" failure.
- Everything is resumable/idempotent — just re-run the bootstrap; completed
  steps skip.

## 3. Job patterns

- **Arm jobs:** `sbatch --mem=<G> --export=ALL,SIZE=3B scripts/hpc_run_arm.sh`
  (env vars: DATASET/CORPUS/SIZE/QUANT/SMOKE; `--mem` overrides the header).
- **`--mem` sizing (measured, not guessed):**
  | Job | RAM | Why |
  |---|---|---|
  | smoke arms | 64G borderline → use 128G | 7B load ≈ 15 GB + page-cache accumulation across stages; 64G OOM'd non-deterministically |
  | bf16 7B arms | 96G–128G | same pressure, longer sustained |
  | 0.5B–3B arms | 96G | safe default |
  | corpus index build | **500G** | BM25 build loads all ~59.6M texts+ids: 192G OOM-killed it; 500G completed |
- **SLURM snapshots the batch script at submit time.** After pulling fixes you
  MUST resubmit — a queued/running job keeps replaying the old script (cost us
  a full corpus-job cycle once). Verify with
  `grep -n "run_experiment" scripts/hpc_wiki_corpus_full.sh` before submitting.
- **Smoke-first, and smokes run ONE AT A TIME** — they share the `runs_smoke/`
  sandbox namespace; concurrent smoke jobs clobber each other. SMOKE=1 needs no
  Wikipedia corpus (fixture index), so smokes can run DURING the corpus build.
- **Everything resumes.** Generation stages skip via qid `--resume`
  ("30 qids already done, 0 to go"); the corpus streamer checkpoints per shard
  (`build_checkpoint.json` + `.tmp` truncation + `build_complete.json` marker);
  HF downloads are cache-resumable. A killed job is a *resubmit*, never a
  restart — worst case loses one shard.

## 4. Measured corpus scale (facts_fullrun, 2022 dump + 2023 patch)

41 shards → 6,458,670 articles → **59,648,628 passages** (100w windows/50w
stride) + 497 patched passages from 101 fallback-recovered evidence titles;
50/1026 evidence titles in neither dump (95.1% union coverage — matches the
exp5 audit exactly). Disk: passages.jsonl ~45 GB, passages.db 52 GB, BM25
index ~26 GB, meta.json 1.8 G. Full dump fetch ≈ 23 GB (primary + fallback).
Streaming all shards ≈ 80 min; BM25 + sqlite build ≈ 45–90 min at 500G.
Completion proof: `cat data/facts/passages/full/build_complete.json`
(n_passages / n_patch_passages / n_titles_missing_both_dumps / git_sha /
config_hash) — `git_sha` there records the tree the corpus was built from.

## 5. Debugging playbook

- Logs first, always: `tail -15 logs/<jobid>_<name>.{out,err}`. The `.out`
  prints one banner per stage — the last banner is where it died.
- **OOM kills**: SLURM says `oom_kill event in StepId=<id>.batch`; bash says
  `line <N>: <PID> Killed "$@"`. Map N to the script (grep the function/line),
  but the `.out` banner is decisive. Then apply §3's `--mem` table.
  Known-good stages that can't plausibly OOM (train_probe/eval_probe/gate
  sweeps on ≤1k questions) → the kill came from memory pressure, not the stage.
- **SyntaxError from Python pointing at a .sh file** = someone invoked the
  interpreter on a bash script (we wrapped the bash driver in `$PYTHON` once).
  Driver stages must run `bash scripts/run_experiment.sh`; inside SLURM all
  python stages must use the env interpreter (`$PYTHON`, exported by the
  wrappers — bare `python3` on a compute node is the system python, no torch).
- **`unrecognized arguments: -c configs/…`** = a stage script missing the `-c`
  shorthand (only `--config` defined). All driver-called scripts now accept
  `-c`; if a new script is added to the driver, audit this first
  (`grep add_argument scripts/<new>.py`).
- **`ModuleNotFoundError` deep in a run** = dependency gap between the Mac dev
  env and pyproject. Fix pyproject (not just the env) so the next bootstrap is
  complete; beware lazy imports (tabulate) that escape import-scanning.
- Expected noise: `HF_TOKEN` warning (harmless, public models); signal_check
  sanity-guard trips on smoke fixtures (30 questions, ~1 correct — by design);
  all-zero gate scores on fixture data (unwinnable questions).

## 6. Submission sequences (verified working)

```bash
# one-time
bash scripts/hpc_bootstrap_env.sh

# corpus (one-time; ~12h; resumes if killed; needs 500G for the index build)
sbatch --mem=500G scripts/hpc_wiki_corpus_full.sh

# GPU smoke — run during the corpus build; one at a time
sbatch --mem=128G --export=ALL,SIZE=7B,QUANT=nf4,SMOKE=1 scripts/hpc_run_arm.sh

# real arms — 3B first as the checkpoint arm, then the rest in parallel
sbatch --mem=96G --export=ALL,SIZE=3B scripts/hpc_run_arm.sh
sbatch --mem=128G --export=ALL,SIZE=0.5B scripts/hpc_run_arm.sh
sbatch --mem=128G --export=ALL,SIZE=1.5B scripts/hpc_run_arm.sh
sbatch --mem=128G --export=ALL,SIZE=7B scripts/hpc_run_arm.sh
sbatch --mem=128G --export=ALL,SIZE=7B,QUANT=int8 scripts/hpc_run_arm.sh
sbatch --mem=128G --export=ALL,SIZE=7B,QUANT=nf4 scripts/hpc_run_arm.sh
```

Wall-clock when parallel: arms are independent → total ≈ slowest arm (7B
quant ≤ 12 h) instead of the ~30–40 GPU-hour serial sum. GPU-hours don't
shrink with parallelism — only elapsed time does. Bigger `--batch-size` on
CUDA (vs the MPS-era batch 1–4) is the remaining single-job speedup, needs a
driver flag and a numerics sign-off (batched bf16 flips borderline tokens;
self-consistent per arm). Tensor-parallel sharding is NOT worth it at 7B
(weights fit one GPU; decode is bandwidth-bound; bnb + device_map sharding is
fragile).

## 7. Data round-trip

`runs/` is gitignored repo-wide: per-arm JSONLs live (and stay) on scratch.
What comes back to the repo per arm: `facts_fullrun/<tag>/tables/*.csv` +
`facts_fullrun/<tag>/experiment3.md` → commit at milestones →
`scripts/summarize_facts_fullrun.py` regenerates the report from committed
tables only. `build_complete.json`'s `git_sha` + `config_hash` are the
provenance anchors tying scratch artifacts to commits.
