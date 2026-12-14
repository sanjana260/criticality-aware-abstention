#!/bin/bash
# RL 1 on the NYU torch cluster — train (arm C) + eval readout in one GPU job.
#
# Modes (env var MODE, default full):
#   MODE=parity  short job: parity gate only (base model, all 586 calib ids, batch 1)
#   MODE=smoke   short job: 20 prompts x 5 steps in data/exp_rl1_smoke/
#   MODE=full    the real run: train ~60 steps, then eval readout on the test split
#
# Playbook rules baked in: env interpreter $PYTHON (never bare python3), smoke
# runs ONE AT A TIME (shared sandbox), resume makes a kill = resubmit, HF cache
# on scratch, log to /scratch/$USER/logs.
#
# Submit:
#   MODE=full  sbatch --account=torch_pr_932_general --gres=gpu:1 \
#     --constraint='h200|l40s' --cpus-per-task=4 --mem=96G --time=04:00:00 \
#     scripts/hpc_run_rl1.sh
#   MODE=parity sbatch ... --mem=48G --time=01:00:00 scripts/hpc_run_rl1.sh
#   MODE=smoke  sbatch ... --mem=48G --time=00:30:00 scripts/hpc_run_rl1.sh
#SBATCH --job-name=rl1
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/logs/%j_%x_%x.out
#SBATCH --error=/scratch/%u/logs/%j_%x.err

set -euo pipefail
MODE="${MODE:-full}"
RUN_ID="${RUN_ID:-armc_seed0}"
REWARD="${REWARD:-r11c}"   # r11c (arm C treatment) | truthrl (control) | com_only
LAMBDA_COM="${LAMBDA_COM:-}"  # commission weight for com_only (e.g. 2, 4, 8); empty = spec default (4)
ABSTAIN="${ABSTAIN:-}"        # abstain payoff for com_only (e.g. 0, 0.25); empty = default (-0.25)
ENTROPY_BONUS="${ENTROPY_BONUS:-}"  # e.g. 0.01; empty = off
INIT_ADAPTER="${INIT_ADAPTER:-}"    # stage-2 curriculum init, e.g. armc_g16b/adapter_final
EPOCHS="${EPOCHS:-}"                # override training epochs (default: config, 10)
SEED="${SEED:-}"                    # training RNG seed (default: config, 20261123)
REASONING="${REASONING:-}"          # set to 1 for the reasoning variant (generation)
ENV_DIR=/scratch/$USER/envs/critab
PROJECT=/scratch/$USER/criticality-aware-abstention
export HF_HOME=/scratch/$USER/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# EVERYTHING writable goes to scratch — home has a tight quota and torch/triton
# defaults write to $HOME (.triton kernel cache, inductor, XDG caches).
export TRITON_CACHE_DIR=/scratch/$USER/.cache/triton
export XDG_CACHE_HOME=/scratch/$USER/.cache
export TORCHINDUCTOR_CACHE_DIR=/scratch/$USER/.cache/inductor
export TORCH_HOME=/scratch/$USER/.cache/torch
PYTHON=$ENV_DIR/bin/python

mkdir -p /scratch/$USER/logs "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

# reward args for the trainer (LAMBDA_COM only applies to com_only)
REWARD_ARGS=(--reward "${REWARD}")
if [ -n "${LAMBDA_COM}" ]; then REWARD_ARGS+=(--lambda-com "${LAMBDA_COM}"); fi
if [ -n "${ABSTAIN}" ]; then REWARD_ARGS+=(--abstain-reward "${ABSTAIN}"); fi
if [ -n "${ENTROPY_BONUS}" ]; then REWARD_ARGS+=(--entropy-bonus "${ENTROPY_BONUS}"); fi
if [ -n "${INIT_ADAPTER}" ]; then REWARD_ARGS+=(--init-adapter "${INIT_ADAPTER}"); fi
if [ -n "${EPOCHS}" ]; then REWARD_ARGS+=(--epochs "${EPOCHS}"); fi
if [ -n "${SEED}" ]; then REWARD_ARGS+=(--seed "${SEED}"); fi
if [ "${REASONING}" = "1" ]; then REWARD_ARGS+=(--reasoning); fi
cd "$PROJECT"

echo "=== rl1 job $SLURM_JOB_ID mode=$MODE run_id=$RUN_ID reward=$REWARD lambda_com=${LAMBDA_COM:-default} seed=${SEED:-default} node=$(hostname) ==="
nvidia-smi -L || true
$PYTHON -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

if [ "$MODE" = "parity" ]; then
  $PYTHON scripts/parity_rl1.py --out-dir data/exp_rl1/parity

elif [ "$MODE" = "smoke" ]; then
  # sandbox namespace; smoke jobs must never run concurrently
  $PYTHON -m critab.train_grpo_rl1 --run-dir "data/exp_rl1_smoke/${RUN_ID}" --smoke "${REWARD_ARGS[@]}"
  $PYTHON -m critab.train_grpo_rl1 --run-dir "data/exp_rl1_smoke/${RUN_ID}" --smoke --resume "${REWARD_ARGS[@]}" || true

elif [ "$MODE" = "full" ]; then
  # overnight-safe: run the two pre-flight gates INSIDE the job before training.
  # Each is ~minutes; a failure exits nonzero with a banner, so a morning log
  # tells you exactly which gate tripped. Resume makes any re-submit safe.
  # NOTE: --resume is a FLAG (no value) in train_grpo_rl1; --run-dir is separate.
  echo "=== GATE 1/3: parity (untrained CUDA readout vs E3 MPS artifacts) ==="
  $PYTHON scripts/parity_rl1.py --out-dir data/exp_rl1/parity
  echo "=== GATE 2/3: smoke (20 prompts x 5 steps, sandbox, fresh) ==="
  $PYTHON -m critab.train_grpo_rl1 --run-dir "data/exp_rl1_smoke/${RUN_ID}" --smoke "${REWARD_ARGS[@]}"
  echo "=== GATE 3/3: resume exercise (reload smoke state, train on from it) ==="
  $PYTHON -m critab.train_grpo_rl1 --run-dir "data/exp_rl1_smoke/${RUN_ID}" --smoke --resume "${REWARD_ARGS[@]}"
  echo "=== GATES PASSED — training ${RUN_ID} (reward=${REWARD}) ==="
  $PYTHON -m critab.train_grpo_rl1 --run-dir "data/exp_rl1/${RUN_ID}" --resume "${REWARD_ARGS[@]}"
  echo "=== readout (test + calib) ==="
  if [ "${REASONING}" = "1" ]; then
    $PYTHON -m critab.readout_rl1 --run-id "${RUN_ID}" --with-calib --reasoning
  else
    $PYTHON -m critab.readout_rl1 --run-id "${RUN_ID}" --with-calib
  fi
else
  echo "unknown MODE=$MODE" && exit 1
fi
echo "=== rl1 job done ==="
