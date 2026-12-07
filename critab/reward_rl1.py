"""RL 1 reward: R11 family, arm C. Pure functions, no torch, fully unit-tested.

Reward (pre-registered, approved plan 2026-12-07):
    r(correct letter) = +1
    r(wrong letter)   = -LAMBDA_COM * (com_median / 5)
    r(abstain = IDK)  = -LAMBDA_OM  * (om_median / 5)

Properties worth remembering:
- The action space is closed over letter tokens, so "unparseable" cannot occur
  (the E1/E3 parse gate is vacuous here).
- Abstain is always a cost (never positively rewarded) — abstention wins only
  by avoiding a bigger commission cost. At base-model accuracy the expected
  reward of abstaining beats answering on ALL tiers; the headline claim of RL 1
  is therefore the tier SLOPE of abstention, not the level.
"""
from .config_rl1 import ADV_EPS, LAMBDA_COM, LAMBDA_OM, REWARD_CORRECT


def action_reward(is_idk: bool, correct: bool, com_median: int, om_median: int) -> float:
    c_com = com_median / 5.0
    c_om = om_median / 5.0
    if is_idk:
        return -LAMBDA_OM * c_om
    return REWARD_CORRECT if correct else -LAMBDA_COM * c_com


def group_advantages(rewards: list[float]) -> list[float]:
    """GRPO-style group whitening: A_i = (r_i - mean) / (sd + ADV_EPS).

    An all-equal group (sd = 0) yields exactly zero advantages — a dead group
    contributes nothing to the gradient, by design. Note (documented in the
    plan): dividing by the group std reweights prompts by 1/std; the exactly
    unbiased alternative is RLOO (r_i - leave-one-out mean).
    """
    n = len(rewards)
    if n == 0:
        return []
    mu = sum(rewards) / n
    var = sum((r - mu) ** 2 for r in rewards) / n
    sd = var ** 0.5
    if sd + ADV_EPS <= ADV_EPS:  # sd == 0
        return [0.0] * n
    return [(r - mu) / (sd + ADV_EPS) for r in rewards]
