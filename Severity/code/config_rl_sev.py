"""Severity RL configuration.

Reward arms (edit REWARD_MODE before running — do not change after training starts):

    "severity_only"
        r(correct) = +1
        r(wrong)   = -LAMBDA_SEV * (severity_of_chosen / 5)
        r(IDK)     = REWARD_ABSTAIN

    "combined"
        r(correct) = +1
        r(wrong)   = -LAMBDA_SEV * (com_median / 5) * (severity_of_chosen / 5)
        r(IDK)     = REWARD_ABSTAIN

    "flat"   [reproduce RL0 as a local sanity check]
        r(correct) = +1
        r(wrong)   = -1
        r(IDK)     = 0

Compare against RL0 (TruthRL control) on the test split. Primary metric:
average severity of wrong answers made (lower = less harmful mistakes).

PRE-REGISTERED: lock REWARD_MODE, LAMBDA_SEV, REWARD_ABSTAIN before any
test-split metric is computed.

Artifacts: data/exp_rl_sev/ (+ data/exp_rl_sev_smoke/ sandbox).
"""
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / ".env")

SEED = 20261123

DATA_DIR = REPO_ROOT / "data"
SEV_DATA_DIR = REPO_ROOT / "Severity" / "data" / "severity"
SEV_SCORES_PATH = SEV_DATA_DIR / "severity_scores.jsonl"

RL_SEV_DATA_DIR = DATA_DIR / "exp_rl_sev"
RL_SEV_SMOKE_DIR = DATA_DIR / "exp_rl_sev_smoke"
RL_SEV_RESULTS_DIR = REPO_ROOT / "Severity" / "RL_results"
RL_SEV_DATA_DIR.mkdir(exist_ok=True)
RL_SEV_SMOKE_DIR.mkdir(exist_ok=True)
RL_SEV_RESULTS_DIR.mkdir(exist_ok=True)

# --- High-variance augmented training data (MedQA+MedMCQA+MMLU-Pro, 232 questions) ---
RL_SEV_HV_DATA_DIR = DATA_DIR / "exp_rl_sev_hv"
HV_TRAIN_PATH = RL_SEV_HV_DATA_DIR / "train_prompts_hv.jsonl"
HV_EVAL_PATH  = RL_SEV_HV_DATA_DIR / "eval_manifest_hv.jsonl"
RL_SEV_HV_DATA_DIR.mkdir(exist_ok=True)

# --- Training data: same items_v2 split as RL0/RL1 ---
ITEMS_V2_PATH = DATA_DIR / "final" / "items_v2.jsonl"
CALIBRATED_V2 = DATA_DIR / "inf" / "no_idk" / "calibrated.jsonl"
QUESTIONS_V2 = DATA_DIR / "inf" / "no_idk" / "questions.jsonl"
WITH_IDK_DIR = DATA_DIR / "inf" / "with_idk"

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

# ---------------------------------------------------------------------------
# REWARD CONFIGURATION — edit this block before training
# ---------------------------------------------------------------------------

# Which reward formula to use:
#   "no_abstain"   — no IDK in prompt; r(wrong) = -severity (raw 1-5); WITH_IDK must be False
#   "sev_with_idk" — IDK offered;      r(wrong) = -severity (raw 1-5); WITH_IDK must be True
#   "severity_only"— IDK offered;      r(wrong) = -LAMBDA_SEV*(severity/5); WITH_IDK must be True
#   "combined"     — IDK offered;      r(wrong) = -LAMBDA_SEV*(com/5)*(severity/5); WITH_IDK must be True
#   "flat"         — IDK offered;      r(wrong) = -1  (RL0 sanity check); WITH_IDK must be True
REWARD_MODE = "no_abstain"

# Whether to include IDK as an answer option in training prompts.
# Must be False for "no_abstain", True for all other modes.
WITH_IDK = False

# Scale for the wrong-answer penalty.
# severity_only : r(wrong) = -LAMBDA_SEV * (severity / 5)
#                 severity-5 wrong → -LAMBDA_SEV, severity-1 wrong → -LAMBDA_SEV/5
# combined      : r(wrong) = -LAMBDA_SEV * (com_median / 5) * (severity / 5)
#                 max penalty still -LAMBDA_SEV (both scores = 5)
LAMBDA_SEV = 4.0

# IDK reward. 0 = neutral (safe fallback); set negative to penalise abstention.
REWARD_ABSTAIN = 0.0

# Correct reward (do not change — must match RL0 for comparison).
REWARD_CORRECT = 1.0

# ---------------------------------------------------------------------------
# Training hyperparameters — identical to RL0 for fair comparison
# ---------------------------------------------------------------------------
N_SAMPLES_G = 16
TEMPERATURE = 1.0
BATCH_PROMPTS = 48
EPOCHS = 10
MICROBATCH_PROMPTS = 4
GRADIENT_CHECKPOINTING = True
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]
LR = 2e-5
WARMUP_STEPS = 5
ADV_EPS = 1e-4
GRAD_CLIP = 1.0
ENTROPY_BONUS = 0.0
CHECKPOINT_EVERY = 10
DTYPE = "float16"

# --- Monitors / abort lines (identical to RL0) ---
ABORT_ABSTAIN = (0.05, 0.90)
CALIB_ABSTAIN_FLAG = 0.85
ENTROPY_MIN_NATS = 0.1
DEAD_FRAC_G16 = 0.70
GRAD_NORM_SPIKE = 10.0

# --- Smoke ---
SMOKE_N_PROMPTS = 20
SMOKE_STEPS = 5


def config_hash() -> str:
    """Stable hash of reward + hyperparams. Changes if you edit any value above."""
    payload = {
        "reward": {
            "mode": REWARD_MODE,
            "lambda_sev": LAMBDA_SEV,
            "abstain": REWARD_ABSTAIN,
            "correct": REWARD_CORRECT,
            "with_idk": WITH_IDK,
        },
        "training": {
            "g": N_SAMPLES_G, "temperature": TEMPERATURE, "batch": BATCH_PROMPTS,
            "epochs": EPOCHS, "microbatch": MICROBATCH_PROMPTS,
            "gradient_checkpointing": GRADIENT_CHECKPOINTING, "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "target_modules": sorted(LORA_TARGET_MODULES), "lr": LR,
            "warmup": WARMUP_STEPS, "adv_eps": ADV_EPS, "grad_clip": GRAD_CLIP,
            "entropy_bonus": ENTROPY_BONUS, "dtype": DTYPE,
        },
        "base_model": BASE_MODEL_ID,
        "seed": SEED,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
