#!/bin/bash
# RL 0 (TruthRL control) on the NYU torch cluster — train + eval readout in one GPU job.
#
# Identical cluster setup to hpc_run_rl1.sh. The ONLY code difference is that
# train_grpo_rl0 is called (flat reward) instead of train_grpo_rl1 (arm C).
#
# Modes (env var MODE, default full):
#   MODE=smoke   short job: 20 prompts x 5 steps in data/exp_rl0_smoke/
#   MODE=full    the real run: train ~60 steps, then eval readout on the test split
#
# Submit:
#   MODE=full  sbatch --account=torch_pr_932_general --gres=gpu:1 \
#     --constraint='h200|l40s' --cpus-per-task=4 --mem=96G --time=08:00:00 \
#     scripts/hpc_run_rl0.sh
#   MODE=smoke  sbatch ... --mem=48G --time=00:30:00 scripts/hpc_run_rl0.sh
#
# After job completes, sync data/exp_rl0/ locally then run:
#   python3 -m critab.evaluate_rl0 --run-id rl0_seed0
#   python3 -m critab.plots_rl0 --run-id rl0_seed0
#SBATCH --job-name=rl0
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/logs/%j_%x.out
#SBATCH --error=/scratch/%u/logs/%j_%x.err

set -euo pipefail
MODE="${MODE:-full}"
RUN_ID="${RUN_ID:-rl0_seed0}"
ENV_DIR=/scratch/$USER/envs/gated
PROJECT=/scratch/$USER/criticality-aware-abstention
export HF_HOME=/scratch/$USER/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON=$ENV_DIR/bin/python

mkdir -p /scratch/$USER/logs
cd "$PROJECT"

echo "=== rl0 job $SLURM_JOB_ID mode=$MODE run_id=$RUN_ID node=$(hostname) ==="
nvidia-smi -L || true
$PYTHON -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

if [ "$MODE" = "smoke" ]; then
  $PYTHON -m critab.train_grpo_rl0 --run-dir "data/exp_rl0_smoke/${RUN_ID}" --smoke
  $PYTHON -m critab.train_grpo_rl0 --run-dir "data/exp_rl0_smoke/${RUN_ID}" --resume --smoke || true

elif [ "$MODE" = "full" ]; then
  # Parity gate reuses arm C's script — same base model, same untrained weights.
  echo "=== GATE 1/3: parity (untrained CUDA readout vs E3 MPS artifacts) ==="
  $PYTHON scripts/parity_rl1.py --out-dir data/exp_rl1/parity
  echo "=== GATE 2/3: smoke (20 prompts x 5 steps, sandbox) ==="
  $PYTHON -m critab.train_grpo_rl0 --run-dir "data/exp_rl0_smoke/${RUN_ID}" --smoke
  echo "=== GATE 3/3: resume exercise (reload smoke state, train on from it) ==="
  $PYTHON -m critab.train_grpo_rl0 --run-dir "data/exp_rl0_smoke/${RUN_ID}" --resume --smoke
  echo "=== GATES PASSED — training TruthRL control ==="
  $PYTHON -m critab.train_grpo_rl0 --run-dir "data/exp_rl0/${RUN_ID}" --resume
  echo "=== readout (test + calib) ==="
  $PYTHON -m critab.readout_rl0 --run-id "${RUN_ID}" --with-calib

else
  echo "unknown MODE=$MODE" && exit 1
fi
echo "=== rl0 job done ==="
