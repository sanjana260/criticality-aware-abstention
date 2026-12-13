#!/bin/bash
# Stage-2 curriculum chain: stage-1 re-run (armc_g16c) + stage-2 (armc_s2) in one job.
#
# Context: armc_g16b/adapter_final (the original stage-1 checkpoint) was lost to a
# run-dir cleanup. This script re-runs the identical arm-C config (same reward, seed,
# defaults -> same config hash) as armc_g16c, then runs stage 2 from it.
# Safety guard: if the original armc_g16b/adapter_final ever reappears (cluster
# snapshot restore), stage 2 uses it directly and stage 1 is skipped.
#
# Each stage goes through the same three pre-flight gates as a standalone full run
# (parity, smoke, resume) — cheap (~minutes each), and both stages still land
# within a 3h allocation with room to spare.
#
# Submit:
#   sbatch --account=torch_pr_932_general --gres=gpu:1 \
#     --constraint='h200|l40s' --cpus-per-task=4 --mem=96G --time=03:00:00 \
#     scripts/hpc_run_rl1_s2chain.sh
#SBATCH --job-name=rl1-s2
#SBATCH --account=torch_pr_932_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/logs/%j_%x_%x.out
#SBATCH --error=/scratch/%u/logs/%j_%x.err

set -euo pipefail
PROJECT=/scratch/$USER/criticality-aware-abstention
cd "$PROJECT"

if [ -f data/exp_rl1/armc_g16b/adapter_final/adapter_model.safetensors ]; then
  echo "=== original armc_g16b/adapter_final found — using it, skipping stage-1 re-run ==="
else
  echo "=== STAGE 1: armc_g16c (arm-C config re-run) ==="
  MODE=full RUN_ID=armc_g16c REWARD=r11c bash scripts/hpc_run_rl1.sh
  test -f data/exp_rl1/armc_g16c/adapter_final/adapter_model.safetensors \
    || { echo "FATAL: stage 1 produced no adapter_final"; exit 1; }
  INIT="armc_g16c/adapter_final"
fi
INIT="${INIT:-armc_g16b/adapter_final}"

echo "=== STAGE 2: armc_s2 (curriculum init from ${INIT} + entropy bonus) ==="
MODE=full RUN_ID=armc_s2 REWARD=r11c INIT_ADAPTER="$INIT" \
  ENTROPY_BONUS=0.01 EPOCHS=5 bash scripts/hpc_run_rl1.sh
echo "=== s2 chain done ==="
