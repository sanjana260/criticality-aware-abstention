#!/bin/bash
# Severity RL on the NYU torch cluster — matches hpc_run_rl1.sh structure exactly.
#
# Modes (env var MODE, default full):
#   MODE=smoke   short job: 20 prompts x 5 steps in data/exp_rl_sev_smoke/
#   MODE=full    full training run
#
# REWARD_MODE is set in Severity/code/config_rl_sev.py — change it there before running.
# (Modes: no_abstain | severity_only | combined | flat)
#
# Run directly (no sbatch):
#   MODE=smoke RUN_ID=sev_smoke1 bash scripts/hpc_run_sev.sh 2>&1 | tee sev_smoke1.log
#   MODE=full  RUN_ID=sev_no_abstain bash scripts/hpc_run_sev.sh 2>&1 | tee sev_no_abstain.log
#
# Or sbatch:
#   MODE=full sbatch --account=torch_pr_932_general --gres=gpu:1 \
#     --constraint='h200|l40s' --cpus-per-task=4 --mem=96G --time=04:00:00 \
#     scripts/hpc_run_sev.sh
#SBATCH --job-name=rl_sev
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/logs/%j_%x.out
#SBATCH --error=/scratch/%u/logs/%j_%x.err

set -euo pipefail
MODE="${MODE:-full}"
RUN_ID="${RUN_ID:-sev_seed0}"
ENTROPY_BONUS="${ENTROPY_BONUS:-}"
EPOCHS="${EPOCHS:-}"

ENV_DIR=/scratch/$USER/envs/critab
PROJECT=/scratch/$USER/criticality-aware-abstention
export HF_HOME=/scratch/$USER/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/scratch/$USER/.cache/triton
export XDG_CACHE_HOME=/scratch/$USER/.cache
export TORCHINDUCTOR_CACHE_DIR=/scratch/$USER/.cache/inductor
export TORCH_HOME=/scratch/$USER/.cache/torch

PYTHON=$ENV_DIR/bin/python
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p /scratch/$USER/logs "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

cd "$PROJECT"

echo "=== sev job ${SLURM_JOB_ID:-local} mode=$MODE run_id=$RUN_ID node=$(hostname) ==="
nvidia-smi -L || true
$PYTHON -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'peft', peft.__version__)"

# build trainer args
TRAIN_ARGS=(--run-dir "data/exp_rl_sev/${RUN_ID}")
if [ -n "${ENTROPY_BONUS}" ]; then TRAIN_ARGS+=(--entropy-bonus "${ENTROPY_BONUS}"); fi
if [ -n "${EPOCHS}" ]; then TRAIN_ARGS+=(--epochs "${EPOCHS}"); fi

if [ "$MODE" = "smoke" ]; then
    TRAIN_ARGS=(--run-dir "data/exp_rl_sev_smoke/${RUN_ID}" --smoke)
    if [ -n "${ENTROPY_BONUS}" ]; then TRAIN_ARGS+=(--entropy-bonus "${ENTROPY_BONUS}"); fi
fi

echo "=== running: $PYTHON Severity/code/train_grpo_rl_sev.py ${TRAIN_ARGS[*]} ==="
$PYTHON Severity/code/train_grpo_rl_sev.py "${TRAIN_ARGS[@]}"
echo "=== done ==="
