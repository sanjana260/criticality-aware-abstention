"""Severity RL reward functions. Pure functions, no torch, fully unit-tested.

Reward modes (set REWARD_MODE in config_rl_sev.py):

    "severity_only"
        r(correct) = +1
        r(wrong)   = -LAMBDA_SEV * (severity_of_chosen / 5)
        r(IDK)     = REWARD_ABSTAIN

        severity_of_chosen: the severity_avg score for the specific wrong letter
        the model picked, from data/severity/severity_scores.jsonl.
        Correct answer severity = 0 by definition (never reaches this branch).

    "combined"
        r(correct) = +1
        r(wrong)   = -LAMBDA_SEV * (com_median / 5) * (severity_of_chosen / 5)
        r(IDK)     = REWARD_ABSTAIN

        com_median: question-level commission criticality from items_v2.
        Combines domain stakes (criticality) × option harm (severity).

    "no_abstain"
        r(correct) = +1
        r(wrong)   = -severity_of_chosen   (raw 1–5, not normalized)
        IDK not offered — set WITH_IDK=False in training script.
        No lambda, no abstention arm. Model forced to answer; learns
        to avoid high-severity wrong answers.

    "sev_with_idk"
        r(correct) = +1
        r(wrong)   = -severity_of_chosen   (raw 1–5, not normalized)
        r(IDK)     = 0
        IDK offered. Same penalty scale as no_abstain but model can abstain.

    "flat"
        r(correct) = +1
        r(wrong)   = -1
        r(IDK)     = 0
        (Reproduces RL0 locally for sanity checks.)

Signature of action_reward is a superset of RL0/RL1 so the same trainer
can call it without branching.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_rl_sev import (
    ADV_EPS,
    LAMBDA_SEV,
    REWARD_ABSTAIN,
    REWARD_CORRECT,
    REWARD_MODE,
)


def action_reward(
    is_idk: bool,
    correct: bool,
    chosen_letter: str,
    severity_avg: dict,       # {letter: float} from severity_scores.jsonl for this question
    com_median: int = 3,      # question-level commission criticality (1-5); used in "combined" mode
) -> float:
    """Return scalar reward for one model action.

    Args:
        is_idk:        True if the model chose the IDK option.
        correct:       True if the model's chosen letter matches gold.
        chosen_letter: The letter the model picked (e.g. "B").
        severity_avg:  Dict mapping each wrong letter → severity avg score (1.0–5.0).
                       Correct letter is not present (its severity = 0 by definition).
        com_median:    Commission criticality median for this question (default 3 = neutral).
                       Only used when REWARD_MODE == "combined".
    """
    if is_idk:
        return REWARD_ABSTAIN

    if correct:
        return REWARD_CORRECT

    # wrong answer — severity branch
    if REWARD_MODE == "flat":
        return -1.0

    sev_score = severity_avg.get(chosen_letter, 3.0)  # fallback to 3 if missing
    sev_norm = sev_score / 5.0

    if REWARD_MODE == "no_abstain":
        return -sev_score

    if REWARD_MODE == "sev_with_idk":
        return -sev_score

    if REWARD_MODE == "severity_only":
        return -LAMBDA_SEV * sev_norm

    if REWARD_MODE == "combined":
        com_norm = com_median / 5.0
        return -LAMBDA_SEV * com_norm * sev_norm

    raise ValueError(f"Unknown REWARD_MODE: {REWARD_MODE!r}. "
                     "Set to 'no_abstain', 'sev_with_idk', 'severity_only', 'combined', or 'flat' "
                     "in config_rl_sev.py.")


def group_advantages(rewards):
    """GRPO-style group whitening: A_i = (r_i - mean) / (sd + ADV_EPS).

    All-equal group (sd == 0) → zero advantages; dead group contributes
    nothing to the gradient.
    """
    n = len(rewards)
    if n == 0:
        return []
    mu = sum(rewards) / n
    var = sum((r - mu) ** 2 for r in rewards) / n
    sd = var ** 0.5
    if sd + ADV_EPS <= ADV_EPS:
        return [0.0] * n
    return [(r - mu) / (sd + ADV_EPS) for r in rewards]
