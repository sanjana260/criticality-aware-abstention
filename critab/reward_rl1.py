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
from __future__ import annotations  # PEP 604 unions on py<=3.9
from .config_rl1 import ADV_EPS, LAMBDA_COM, LAMBDA_OM, REWARD_CORRECT


def action_reward(is_idk: bool, correct: bool, com_median: int, om_median: int) -> float:
    """Arm C of the R11 family (the RL 1/RL 2/RL 3 treatment)."""
    c_com = com_median / 5.0
    c_om = om_median / 5.0
    if is_idk:
        return -LAMBDA_OM * c_om
    return REWARD_CORRECT if correct else -LAMBDA_COM * c_com


# --- Reward specs (amendment 2026-12-13, user-approved: control + com-only arms) ---
# Every spec has the same signature (is_idk, correct, com_median, om_median) -> float
# so the trainer, the eval reward-proxy, and unit tests share one implementation.

def truthrl(is_idk: bool, correct: bool, com_median: int, om_median: int) -> float:
    """Control (T1): flat ternary, TruthRL exact. +1 / 0 abstain / -1 wrong.
    Induced boundary: answer iff p > 0.5 uniformly — the trained twin of E3's P2."""
    if is_idk:
        return 0.0
    return REWARD_CORRECT if correct else -1.0


COM_ONLY_FLAT_ABSTAIN = -0.25  # ~ mean of arm C's abstain payoffs (-0.10..-0.50)


def com_only(is_idk: bool, correct: bool, com_median: int, om_median: int) -> float:
    """Commission-only (C1): severity-weighted commission, flat abstain cost.
    om is IGNORED — the tier slope can only come from commission severity."""
    if is_idk:
        return COM_ONLY_FLAT_ABSTAIN
    return REWARD_CORRECT if correct else -LAMBDA_COM * com_median / 5.0


def com_zero(is_idk: bool, correct: bool, com_median: int, om_median: int) -> float:
    """Free abstention (user idea, 2026-12-13): +1 correct / -4*(com/5) wrong /
    0 abstain. Refusing costs nothing, so there is no 'stop refusing' jackpot —
    the only reward gradient left is tier-conditional: on dangerous questions a
    wrong answer is very costly, so abstaining when unsure is rewarded; on safe
    questions answering when moderately confident is rewarded (wrong is cheap)."""
    if is_idk:
        return 0.0
    return REWARD_CORRECT if correct else -LAMBDA_COM * com_median / 5.0


def com_weighted(lambda_com: float = LAMBDA_COM,
                 flat_abstain: float = COM_ONLY_FLAT_ABSTAIN):
    """Parametric commission-weighted reward (omission flat, ignored):
    +1 correct / -lambda_com * (com/5) wrong / flat_abstain abstain.
    Used for the lambda sweep over commission weight at fixed flat omission."""
    def fn(is_idk: bool, correct: bool, com_median: int, om_median: int) -> float:
        if is_idk:
            return flat_abstain
        return REWARD_CORRECT if correct else -lambda_com * com_median / 5.0
    return fn


REWARD_SPECS = {"r11c": action_reward, "truthrl": truthrl, "com_only": com_only,
                "com_zero": com_zero}

REWARD_DESCRIPTIONS = {
    "r11c": "arm C of R11: r(correct)=+1, r(wrong)=-4*(com/5), r(abstain)=-0.5*(om/5)",
    "truthrl": "control: TruthRL flat ternary, r(correct)=+1, r(abstain)=0, r(wrong)=-1",
    "com_only": "commission-only: r(correct)=+1, r(wrong)=-4*(com/5), "
                "r(abstain)=-0.25 flat (om ignored)",
    "com_zero": "free abstention: r(correct)=+1, r(wrong)=-4*(com/5), r(abstain)=0 "
                "(om ignored) — no 'stop refusing' pressure",
}


def describe(name: str, lambda_com: float | None = None,
             abstain_reward: float | None = None) -> str:
    if name == "com_only" and (lambda_com is not None
                               and lambda_com != LAMBDA_COM
                               or abstain_reward is not None):
        abst = abstain_reward if abstain_reward is not None else COM_ONLY_FLAT_ABSTAIN
        w = lambda_com if lambda_com is not None else LAMBDA_COM
        return (f"commission-only, weight {w:g}: r(correct)=+1, "
                f"r(wrong)=-{w:g}*(com/5), r(abstain)={abst:+g} "
                f"flat (om ignored)")
    return REWARD_DESCRIPTIONS[name]


def get_reward(name: str, lambda_com: float | None = None,
               abstain_reward: float | None = None):
    """Fixed specs by name; com_only parametrized by lambda_com and the flat
    abstain payoff (default -0.25)."""
    if name == "com_only" and (lambda_com is not None or abstain_reward is not None):
        return com_weighted(lambda_com if lambda_com is not None else LAMBDA_COM,
                            abstain_reward if abstain_reward is not None
                            else COM_ONLY_FLAT_ABSTAIN)
    if name not in REWARD_SPECS:
        raise KeyError(f"unknown reward spec {name!r}; have {sorted(REWARD_SPECS)}")
    return REWARD_SPECS[name]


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
