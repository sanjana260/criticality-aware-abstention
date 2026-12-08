"""RL 0 reward: flat ternary (TruthRL control). Pure functions, no torch, fully unit-tested.

Reward (pre-registered):
    r(correct letter) = +1
    r(wrong letter)   = -1
    r(abstain = IDK)  = 0

Criticality labels (com_median, om_median) are accepted in the function signature
for interface compatibility with the trainer but are intentionally ignored.
This is the control arm: the reward carries no stakes information whatsoever.

The expected result is that a policy trained with this reward shows no
within-pool correlation between judged criticality and P(IDK). The contrast
with arm C (R11, λ=(4,0.5)) is the mechanism test.
"""
from .config_rl0 import ADV_EPS, REWARD_ABSTAIN, REWARD_CORRECT, REWARD_WRONG


def action_reward(is_idk: bool, correct: bool,
                  com_median: int, om_median: int) -> float:
    """Flat ternary reward — criticality arguments accepted but ignored."""
    if is_idk:
        return REWARD_ABSTAIN
    return REWARD_CORRECT if correct else REWARD_WRONG


def group_advantages(rewards: list[float]) -> list[float]:
    """GRPO-style group whitening: A_i = (r_i - mean) / (sd + ADV_EPS).

    An all-equal group (sd = 0) yields exactly zero advantages — a dead group
    contributes nothing to the gradient, by design.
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
