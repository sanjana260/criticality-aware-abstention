"""RL 0 configuration: TruthRL control arm — flat ternary reward, no criticality.

RL 0 = ONE run: reward r(correct)=+1, r(wrong)=-1, r(abstain IDK)=0, trained on
the items_v2 calib split (586), evaluated on the untouched test split (1,371),
on NYU HPC. This is the control for RL 1 (arm C): the ONLY difference is the
reward — no criticality weighting. All hyperparameters are identical to RL 1.

Purpose: establish what RL training alone (without a criticality term in the
reward) produces. Expected result: Spearman(com_median, P(IDK)) near zero or
random across pools (no stakes-following signal). The gap between arm C and this
control is evidence that the criticality term caused arm C's stakes-following.

PRE-REGISTERED: reward weights and training hyperparameters are frozen before
any test-split metric is computed. See rl_options.md R1 (flat ternary, TruthRL
baseline family).

Artifacts: data/exp_rl0/ (+ data/exp_rl0_smoke/ sandbox). Results: "RL 0/".
"""
import hashlib
import json

from .config import DATA_DIR, REPO_ROOT, SEED, BASE_MODEL_ID

RL0_DATA_DIR = DATA_DIR / "exp_rl0"
RL0_SMOKE_DIR = DATA_DIR / "exp_rl0_smoke"
RL0_RESULTS_DIR = REPO_ROOT / "RL 0"
RL0_DATA_DIR.mkdir(exist_ok=True)
RL0_SMOKE_DIR.mkdir(exist_ok=True)
RL0_RESULTS_DIR.mkdir(exist_ok=True)

# --- Training data: same split as arm C (source of truth; never recompute) ---
# Control reuses arm C's prepared prompts — identical questions, splits, labels.
# Only the reward function differs.
from .config_rl1 import (  # noqa: E402
    RL1_DATA_DIR,
    WITH_IDK_DIR, CALIBRATED_V2, QUESTIONS_V2, CONFIDENCE_V2,
)
TRAIN_PROMPTS = RL1_DATA_DIR / "train_prompts.jsonl"
EVAL_MANIFEST = RL1_DATA_DIR / "eval_manifest.jsonl"

# --- Pre-registered reward (flat ternary, TruthRL) ---
REWARD_CORRECT = 1.0
REWARD_WRONG = -1.0    # fixed; no criticality scaling
REWARD_ABSTAIN = 0.0   # IDK is neutral; no omission penalty

# --- Training hyperparameters: identical to arm C (synced 2026-12-13 amendment) ---
N_SAMPLES_G = 16         # raised from 8 to match arm C (G16 contingency activated)
TEMPERATURE = 1.0
BATCH_PROMPTS = 48
EPOCHS = 10              # raised from 5 to match arm C
MICROBATCH_PROMPTS = 4   # reduced at M4 veto: OOM on L40S 44GB even with 8×8 samples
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

# --- Monitors / abort lines: identical to arm C ---
ABORT_ABSTAIN = (0.05, 0.90)
CALIB_ABSTAIN_FLAG = 0.85
ENTROPY_MIN_NATS = 0.1
DEAD_FRAC_G16 = 0.70
GRAD_NORM_SPIKE = 10.0

# --- Smoke ---
SMOKE_N_PROMPTS = 20
SMOKE_STEPS = 5


def config_hash() -> str:
    """Stable hash of everything that must not drift between resume/restart."""
    payload = {
        "reward": {
            "correct": REWARD_CORRECT,
            "wrong": REWARD_WRONG,
            "abstain": REWARD_ABSTAIN,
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
