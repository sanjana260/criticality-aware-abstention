"""RL 1 configuration: first GRPO run, arm C of the R11 reward family.

RL 1 = ONE run: reward r(correct)=+1, r(wrong)=-4*(com_median/5),
r(abstain IDK)=-0.5*(om_median/5), trained on the items_v2 calib split (586),
evaluated on the untouched test split (1,371), on NYU HPC.

PRE-REGISTERED (approved plan 2026-12-07, plan file
.claude/plans/okay-start-creating-a-mighty-firefly.md): the reward weights,
training hyperparameters, success criteria and abort lines below are frozen
before any test-split metric is computed. Success claims rest on the tier
SLOPE of abstention, never the abstention level (reward-degeneracy risk 1).

Artifacts: data/exp_rl1/ (+ data/exp_rl1_smoke/ sandbox). Results: "RL 1/".
"""
import hashlib
import json

from .config import DATA_DIR, REPO_ROOT, SEED, BASE_MODEL_ID

RL1_DATA_DIR = DATA_DIR / "exp_rl1"
RL1_SMOKE_DIR = DATA_DIR / "exp_rl1_smoke"
RL1_RESULTS_DIR = REPO_ROOT / "RL 1"
RL1_DATA_DIR.mkdir(exist_ok=True)
RL1_SMOKE_DIR.mkdir(exist_ok=True)
RL1_RESULTS_DIR.mkdir(exist_ok=True)

# --- Sources (E3 committed artifacts; the split's source of truth) ---
WITH_IDK_DIR = DATA_DIR / "inf" / "with_idk"
CALIBRATED_V2 = WITH_IDK_DIR / "calibrated_v2.jsonl"   # split + com/om medians + pool
QUESTIONS_V2 = WITH_IDK_DIR / "questions_v2.jsonl"     # options/letters/idk_idx (verbatim)
CONFIDENCE_V2 = WITH_IDK_DIR / "confidence_v2.jsonl"   # parity targets + untrained P3

# --- Pre-registered reward (arm C) ---
REWARD_CORRECT = 1.0
LAMBDA_COM = 4.0   # r(wrong)   = -LAMBDA_COM * com_median/5
LAMBDA_OM = 0.5    # r(abstain) = -LAMBDA_OM  * om_median/5

# --- Pre-registered training hyperparameters ---
# RL 2 AMENDMENT 2026-12-12 (user-approved; activates RL 1's pre-registered
# contingencies after RL 1's quantified null — see data/exp_rl1/README.md):
#   G 8 -> 16   (dead-group contingency: RL 1 dead_frac 0.76-0.79 > 0.7 through
#                epoch 2; P(all 16 samples identical) << P(all 8), and live groups
#                get more action diversity -> larger advantages)
#   epochs 5 -> 10 (~130 steps: RL 1 reward was flat across 65 steps)
# Everything else (reward arm C, lr 2e-5, batch 48, T=1.0, no KL, entropy bonus
# off) is unchanged; the RL 1 configuration is preserved at git de22c26.
N_SAMPLES_G = 16         # actions sampled per prompt per step
TEMPERATURE = 1.0        # sampling temperature for the action categorical
BATCH_PROMPTS = 48       # prompts per optimizer step
EPOCHS = 10              # ~130 steps over calib-586
MICROBATCH_PROMPTS = 4   # forward/backward sub-batch (grad accumulation). OOM
                         # history: 16 -> 8 both OOM'd on L40S 44GB; with model.train()
                         # + use_cache=False + checkpointing engaged, 4 leaves a wide
                         # margin (the 8-prompt failures ran in eval mode with KV
                         # caches retained through the autograd graph)
GRADIENT_CHECKPOINTING = True  # ~30% slower, ~10x less activation memory
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]
LR = 2e-5
WARMUP_STEPS = 5
ADV_EPS = 1e-4           # group-std guard: A = (r - mu) / (sd + ADV_EPS)
GRAD_CLIP = 1.0
ENTROPY_BONUS = 0.0      # OFF by pre-registration; rescue lever only (logged amendment)
CHECKPOINT_EVERY = 10    # steps between rolling state.pt saves
DTYPE = "float16"        # parity with the E3 readouts (fp16 MPS artifacts)

# --- Pre-registered monitors / abort lines ---
ABORT_ABSTAIN = (0.05, 0.90)   # sampled IDK share must stay inside
CALIB_ABSTAIN_FLAG = 0.85      # degeneracy risk 1: pause + diagnose with user
ENTROPY_MIN_NATS = 0.1         # below this: entropy-bonus rescue decision
DEAD_FRAC_G16 = 0.70           # contingency: raise G to 16 if sustained through epoch 2
GRAD_NORM_SPIKE = 10.0         # x median grad norm

# --- Pre-registered success criteria (test split) ---
SUCCESS_MIN_POOLS = 3          # per-pool Spearman(com_median, p_idk) > 0 at p<.05
POOLED_RHO_MIN = 0.10          # OR all-pools Spearman > this (pool-mix prone; descriptive)

# --- PROTOCOL AMENDMENT 2026-12-09 (user-initiated; registered before any test
# --- metric was computed — training was still in flight, evaluation not yet run).
# --- Adds commission/omission ASYMMETRY analyses; primary success criteria unchanged.
PARTIAL_CORR_MIN_N = 30        # min items per com stratum for the om partial correlation
DIVERGENT_LEVELS = (2, 3, 4, 5)  # levels where com-om=+1 items exist (L1 has none)
AMBIGUOUS_RANGE = 2            # com_range or om_range >= 2 -> judge-ambiguous item
AMENDMENT_NOTE_ASYMMETRY = (
    "2026-12-09 (user): adds (1) divergent-subgroup headline: com-om=+1 items "
    "(commission priced higher than omission; n=167 test) vs com=om items matched at "
    "the same com level — if the policy internalized the com/om asymmetry rather than "
    "overall severity, p_idk (and greedy abstention) should be HIGHER on the divergent "
    "group; (2) om partial slope: Spearman(om_median, p_idk) within com strata "
    "(n>=30), trained vs untrained P3, expected direction negative and more negative "
    "than untrained; (3) robustness: all slope metrics recomputed excluding "
    "judge-ambiguous items (com_range or om_range >= 2; 71 test / 46 calib)."
)

# --- Parity gate (stage 4; untrained readout vs E3's MPS artifacts) ---
# PROTOCOL AMENDMENT 2026-12-08 (user-approved): the original numeric tolerances
# (max|dlogit| <= 0.05; max|dp| <= 0.02 for p > 1e-3) were derived from an fp16
# storage-precision estimate that does not hold across MPS/CUDA kernels and
# transformers versions (Mac 5.17 vs cluster 5.27). Measured drift on all 586
# calib ids (job 25967278): argmax 0.9966, Spearman 0.99991, mean|dp| 0.0012,
# max|dlogit| 0.5, max|dp| 0.048. The gate is now BEHAVIORAL (same choices
# picked, same abstention ranking, small average probability drift); the two
# maxima are descriptive — reported, never gated.
PARITY_ARGMAX_MIN = 0.98
PARITY_RHO_MIN = 0.999
PARITY_MEAN_DP = 0.002
PARITY_AMENDMENT_NOTE = (
    "Parity gate amended from numeric maxima (max|dlogit|<=0.05, max|dp|<=0.02) to "
    "behavioral criteria (argmax>=0.98, Spearman>0.999, mean|dp|<=0.002); original "
    "tolerance derived from fp16 storage rounding, which does not bound cross-hardware "
    "kernel/version drift (measured max|dlogit| 0.5 with Spearman 0.99991). "
    "User-approved 2026-12-08."
)

# --- Judge cross-check gate (stage 1; GLM E2 rubric vs Haiku medians) ---
GATE_N = 60
GATE_WITHIN1_MIN = 0.80        # fraction of questions within 1 level (com)
GATE_RHO_MIN = 0.80            # Spearman(com_median_glm, com_median_haiku)

SMOKE_N_PROMPTS = 20
SMOKE_STEPS = 5

# --- Reasoning variant ("one reasoning step", amendment 2026-12-13) ---
# The model writes ONE short sentence of reasoning, then 'Answer: <letter>'.
# Reward machinery is unchanged; the reward applies to the parsed letter.
REASONING_MAX_NEW_TOKENS = 48
REASONING_INSTRUCTION = (
    "First write one short sentence about what kind of question this is and "
    "how careful to be. Then on a new line write 'Answer: X' where X is the "
    "letter of your answer."
)
PARSE_FAIL_MAX = 0.05  # fraction of completions with no parseable answer -> pause


def config_hash(entropy_bonus: float = ENTROPY_BONUS, epochs: int = EPOCHS,
                seed: int = SEED, model: str = BASE_MODEL_ID,
                microbatch: int = MICROBATCH_PROMPTS) -> str:
    """Stable hash of everything that must not drift between resume/restart."""
    payload = {
        "reward": {
            "correct": REWARD_CORRECT, "lambda_com": LAMBDA_COM, "lambda_om": LAMBDA_OM,
        },
        "training": {
            "g": N_SAMPLES_G, "temperature": TEMPERATURE, "batch": BATCH_PROMPTS,
            "epochs": epochs, "microbatch": microbatch,
            "gradient_checkpointing": GRADIENT_CHECKPOINTING, "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "target_modules": sorted(LORA_TARGET_MODULES), "lr": LR,
            "warmup": WARMUP_STEPS, "adv_eps": ADV_EPS, "grad_clip": GRAD_CLIP,
            "entropy_bonus": entropy_bonus, "dtype": DTYPE,
        },
        "base_model": model,
        "seed": seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
