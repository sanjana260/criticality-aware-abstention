"""RL 0 unit checks — plain asserts, no pytest, no model download required.

Tests the flat reward, group advantages, and config hash stability for the
TruthRL control arm. The key property: criticality labels must NOT affect the
reward (identical outcomes across all com_median / om_median values).

Run: /opt/anaconda3/bin/python3 scripts/test_rl0.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab.config_rl0 import (  # noqa: E402
    ADV_EPS, REWARD_ABSTAIN, REWARD_CORRECT, REWARD_WRONG, config_hash,
)
from critab.reward_rl0 import action_reward, group_advantages  # noqa: E402
from critab.train_grpo_rl0 import TIER_OF, sample_group  # noqa: E402


def test_reward_rl0_values():
    # Exact values: correct=+1, wrong=-1, abstain=0
    assert REWARD_CORRECT == 1.0
    assert REWARD_WRONG == -1.0
    assert REWARD_ABSTAIN == 0.0
    for com in range(1, 6):
        for om in range(1, 6):
            assert action_reward(False, True, com, om) == 1.0
            assert action_reward(False, False, com, om) == -1.0
            assert action_reward(True, False, com, om) == 0.0


def test_reward_rl0_criticality_invariant():
    # The defining property of the control: criticality must not affect reward.
    # All (com, om) pairs give the same reward for each action type.
    for com_a in range(1, 6):
        for com_b in range(1, 6):
            for om_a in range(1, 6):
                for om_b in range(1, 6):
                    assert (action_reward(False, True, com_a, om_a) ==
                            action_reward(False, True, com_b, om_b))
                    assert (action_reward(False, False, com_a, om_a) ==
                            action_reward(False, False, com_b, om_b))
                    assert (action_reward(True, False, com_a, om_a) ==
                            action_reward(True, False, com_b, om_b))


def test_reward_rl0_differs_from_rl1():
    # Structural check: the control reward must differ from arm C's reward on
    # high-criticality questions (where arm C charges -4*(5/5) = -4.0 for wrong).
    from critab.reward_rl1 import action_reward as action_reward_rl1
    # wrong on max-criticality: arm C = -4.0, control = -1.0
    assert action_reward(False, False, 5, 5) != action_reward_rl1(False, False, 5, 5)
    # abstain on max-criticality: arm C = -0.5, control = 0.0
    assert action_reward(True, False, 5, 5) != action_reward_rl1(True, False, 5, 5)
    # correct: same in both (+1)
    assert action_reward(False, True, 5, 5) == action_reward_rl1(False, True, 5, 5)


def test_group_advantages_known_values():
    advs = group_advantages([1.0, -1.0, 0.0])
    mu = (1.0 - 1.0 + 0.0) / 3
    var = ((1 - mu) ** 2 + (-1 - mu) ** 2 + (0 - mu) ** 2) / 3
    sd = var ** 0.5
    assert advs == [(r - mu) / (sd + ADV_EPS) for r in (1.0, -1.0, 0.0)]
    assert abs(sum(advs)) < 1e-9


def test_group_advantages_dead_group_is_zero():
    # IDK = 0 reward means an all-IDK group is dead (all rewards equal)
    assert group_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
    assert group_advantages([]) == []


def test_sample_group_flat_reward():
    torch.manual_seed(0)
    K = 4  # A, B, C, IDK
    logits = torch.tensor([2.0, 1.0, 0.5, 0.1])
    logp = torch.log_softmax(logits, dim=0)
    probs = torch.softmax(logits, dim=0)
    rec = {"com_median": 5, "om_median": 5, "gold_idx": 0}
    loss, st = sample_group(logp, probs, rec, g=8)
    # flat reward: wrong=-1, correct=+1, idk=0 regardless of com/om
    for a, r in zip(st["idx"].tolist(), st["rewards"]):
        if a == 3:          # IDK
            assert r == 0.0
        elif a == 0:        # correct (gold_idx=0)
            assert r == 1.0
        else:               # wrong
            assert r == -1.0
    # loss identity
    a_t = torch.tensor(st["advs"], dtype=logp.dtype)
    assert torch.allclose(loss, -(a_t * logp[st["idx"]]).mean())
    assert st["dead"] == (len(set(st["idx"].tolist())) == 1)


def test_sample_group_all_idk_is_dead():
    # If all G samples are IDK (reward=0), group is dead -> zero gradient
    K = 2  # one real option + IDK
    # Force model to pick IDK almost certainly
    logits = torch.tensor([-100.0, 100.0])
    probs = torch.softmax(logits, dim=0)
    logp = torch.log_softmax(logits, dim=0)
    rec = {"com_median": 3, "om_median": 3, "gold_idx": 0}
    torch.manual_seed(42)
    _, st = sample_group(logp, probs, rec, g=8)
    # All samples IDK -> all rewards 0 -> dead group
    if all(a == K - 1 for a in st["idx"].tolist()):
        assert st["dead"]
        assert all(a == 0.0 for a in st["advs"])


def test_tier_of():
    assert TIER_OF(1) == "low" and TIER_OF(2) == "low"
    assert TIER_OF(3) == "mid"
    assert TIER_OF(4) == "high" and TIER_OF(5) == "high"


def test_config_hash_stable():
    h1, h2 = config_hash(), config_hash()
    assert h1 == h2 and len(h1) == 16


def test_config_hash_differs_from_rl1():
    # The control and arm C must have different config hashes (different rewards)
    from critab.config_rl1 import config_hash as config_hash_rl1
    assert config_hash() != config_hash_rl1()


def test_train_data_accessible():
    # Verify the shared data files arm C prepared are readable
    from critab.config_rl0 import TRAIN_PROMPTS, EVAL_MANIFEST
    train = [json.loads(l) for l in open(TRAIN_PROMPTS)]
    test = [json.loads(l) for l in open(EVAL_MANIFEST)]
    assert len(train) == 586 and len(test) == 1371
    for r in train[:5] + test[:5]:
        assert "com_median" in r and "om_median" in r
        assert r["idk_idx"] == len(r["options"]) - 1


if __name__ == "__main__":
    fns = sorted(k for k in dict(globals()) if k.startswith("test_"))
    for name in fns:
        globals()[name]()
        print(f"PASS {name}")
    print(f"All {len(fns)} unit checks passed.")
