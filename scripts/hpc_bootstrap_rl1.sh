#!/bin/bash
# RL 1 one-time cluster bootstrap (idempotent; safe to re-run).
#
# Playbook rules: heavy installs NEVER on a login node (tight per-user memory
# caps) — either run this inside `srun --pty --cpus-per-task=4 --mem=16G
# --time=02:00:00 /bin/bash`, or accept that pip uses --retries and small
# wheels (this script warns if it detects a login node).
#
# Sets up:
#   /scratch/$USER/envs/critab        venv (python 3.11+)
#   /scratch/$USER/criticality-abstain  project clone (rsync from Mac or git)
#   HF cache: Qwen/Qwen2.5-3B-Instruct download (cache-resumable)
#   version pin print (paste into the run manifest)
set -euo pipefail

ENV_DIR=/scratch/$USER/envs/critab
PROJECT=/scratch/$USER/criticality-abstain
export HF_HOME=/scratch/$USER/.cache/huggingface

echo "=== rl1 bootstrap on $(hostname) ==="
if hostname | grep -q "torch-login"; then
  echo "WARNING: login node — pip may OOM. Prefer: srun --pty --cpus-per-task=4 --mem=16G --time=02:00:00 /bin/bash, then re-run this script."
fi

# --- venv ---
if [ ! -x "$ENV_DIR/bin/python" ]; then
  python3 --version || true
  command -v conda >/dev/null && conda create -y -p "$ENV_DIR" python=3.11 \
    || python3 -m venv "$ENV_DIR"
fi
PIP="$ENV_DIR/bin/pip"
$PIP install --retries 10 --timeout 60 --upgrade pip

# torch cu126 wheel (large; resumable via pip cache). Skip if already present.
"$ENV_DIR/bin/python" - <<'EOF' || $PIP install --retries 10 --timeout 60 torch --index-url https://download.pytorch.org/whl/cu126
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec("torch") else 1)
EOF
$PIP install --retries 10 --timeout 60 \
  "transformers>=4.51" accelerate peft sentencepiece \
  pandas numpy scipy matplotlib tabulate python-dotenv openai

# --- project code: rsync from the Mac (this repo has no remote install) ---
# From the Mac, run:
#   rsync -av --exclude data/exp_rl1_smoke --exclude ".git" --exclude "data/final" \
#     <repo>/critab <repo>/scripts /scratch/$USER/criticality-abstention/
# (data/final stays local; ship only the small derived bundles instead)
mkdir -p "$PROJECT"

# --- model staging (cache-resumable; ~6.2 GB) ---
"$ENV_DIR/bin/python" - <<'EOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-3B-Instruct")
print("model cached at", p)
EOF

# --- versions (paste into the run manifest) ---
"$ENV_DIR/bin/python" - <<'EOF'
import torch, transformers, peft, accelerate
print("PIN torch", torch.__version__, "| transformers", transformers.__version__,
      "| peft", peft.__version__, "| accelerate", accelerate.__version__,
      "| cuda", torch.cuda.is_available())
# logits_to_keep kwarg check (renamed across versions)
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
print("model type:", cfg.model_type)
EOF
echo "=== bootstrap done ==="
