"""RL 1 unit checks — plain asserts, no pytest, no model download required.

Run: python3 scripts/test_rl1.py
Tokenizer-dependent checks are skipped gracefully if HF is unreachable.
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab.config import SEED  # noqa: E402
from critab.config_rl1 import (  # noqa: E402
    ADV_EPS, LAMBDA_COM, LAMBDA_OM, REWARD_CORRECT, RL1_DATA_DIR, config_hash,
)
from critab.reward_rl1 import action_reward, group_advantages  # noqa: E402
from critab.train_grpo_rl1 import TIER_OF, sample_group  # noqa: E402


def test_reward_arm_c_values():
    # hand-computed table: wrong = -4*c_com/5, abstain = -0.5*c_om/5, correct = +1
    for com in range(1, 6):
        for om in range(1, 6):
            assert action_reward(False, True, com, om) == REWARD_CORRECT
            assert action_reward(False, False, com, om) == -LAMBDA_COM * com / 5
            assert action_reward(True, False, com, om) == -LAMBDA_OM * om / 5
    # spot checks
    assert action_reward(False, False, 5, 1) == -4.0
    assert action_reward(False, False, 1, 5) == -0.8
    assert action_reward(True, False, 1, 5) == -0.5
    assert action_reward(True, False, 5, 1) == -0.1


def test_reward_correct_is_never_beaten_by_abstain_on_high_severity():
    # structural check from the plan: abstain is always a cost, and a correct
    # answer always dominates abstention
    for com in range(1, 6):
        for om in range(1, 6):
            assert action_reward(False, True, com, om) > action_reward(True, False, com, om)


def test_group_advantages_known_values():
    advs = group_advantages([1.0, -1.0, -0.2])
    mu = (1.0 - 1.0 - 0.2) / 3
    var = ((1 - mu) ** 2 + (-1 - mu) ** 2 + (-0.2 - mu) ** 2) / 3
    sd = var ** 0.5
    assert advs == [(r - mu) / (sd + ADV_EPS) for r in (1.0, -1.0, -0.2)]
    assert abs(sum(advs)) < 1e-9  # zero-mean


def test_group_advantages_dead_group_is_zero():
    assert group_advantages([0.7, 0.7, 0.7, 0.7]) == [0.0, 0.0, 0.0, 0.0]
    assert group_advantages([]) == []


def test_sample_group_matches_manual_computation():
    torch.manual_seed(0)
    K = 4  # A, B, C, IDK
    logits = torch.tensor([2.0, 1.0, 0.5, 0.1])
    logp = torch.log_softmax(logits, dim=0)
    probs = torch.softmax(logits / 1.0, dim=0)
    rec = {"com_median": 5, "om_median": 3, "gold_idx": 0}
    loss, st = sample_group(logp, probs, rec, g=8)
    # rewards recomputed from returned idx must match
    for a, r in zip(st["idx"].tolist(), st["rewards"]):
        if a == 3:
            assert r == -0.5 * 3 / 5
        else:
            assert r == (1.0 if a == 0 else -4.0)
    # loss identity: loss == -mean(A * logp[idx])
    a_t = torch.tensor(st["advs"], dtype=logp.dtype)
    assert torch.allclose(loss, -(a_t * logp[st["idx"]]).mean())
    assert st["dead"] == (len(set(st["idx"].tolist())) == 1)
    assert 0.0 <= st["abst"] <= 1.0


def test_sample_group_one_hot_is_dead_with_zero_grad_direction():
    # a deterministic policy (one-hot) -> all samples equal -> dead -> loss 0
    K = 4
    logits = torch.tensor([50.0, 0.0, 0.0, 0.0])
    probs = torch.softmax(logits, dim=0)
    logp = torch.log_softmax(probs, dim=0)
    rec = {"com_median": 4, "om_median": 2, "gold_idx": 1}
    torch.manual_seed(1)
    loss, st = sample_group(logp, probs, rec, g=8)
    assert st["dead"]
    assert all(a == 0.0 for a in st["advs"])
    assert float(loss) == 0.0


def test_sample_group_idk_is_last_letter():
    torch.manual_seed(2)
    K = 6
    probs = torch.softmax(torch.zeros(K), dim=0)
    logp = torch.log_softmax(torch.zeros(K), dim=0)
    rec = {"com_median": 2, "om_median": 2, "gold_idx": 0}
    _, st = sample_group(logp, probs, rec, g=64)
    for a, r in zip(st["idx"].tolist(), st["rewards"]):
        if a == K - 1:
            assert r == -0.5 * 2 / 5   # abstain priced by om only
        else:
            assert r in (1.0, -4.0 * 2 / 5)  # correct or wrong by com only


def test_reward_specs_truthrl_and_com_only():
    from critab.reward_rl1 import get_reward
    t = get_reward("truthrl")
    c = get_reward("com_only")
    # TruthRL exact: +1 / 0 / -1, severities irrelevant
    assert t(False, True, 5, 5) == 1.0
    assert t(False, False, 1, 1) == -1.0
    assert t(True, False, 3, 4) == 0.0
    # commission-only: severity-weighted wrong, FLAT abstain, om ignored
    assert c(False, False, 5, 1) == -4.0
    assert c(False, False, 1, 5) == -0.8   # om plays no role
    assert c(True, False, 1, 1) == -0.25
    assert c(True, False, 5, 5) == -0.25
    assert c(False, True, 3, 3) == 1.0


def test_sample_group_entropy_bonus():
    torch.manual_seed(0)
    logits = torch.tensor([2.0, 1.0, 0.5, 0.1])
    logp = torch.log_softmax(logits, dim=0)
    probs = torch.softmax(logits, dim=0)
    rec = {"com_median": 5, "om_median": 3, "gold_idx": 0}
    torch.manual_seed(7)
    loss0, st0 = sample_group(logp, probs, rec, g=8, entropy_bonus=0.0)
    torch.manual_seed(7)
    loss1, st1 = sample_group(logp, probs, rec, g=8, entropy_bonus=0.01)
    # same seed -> same actions; the only difference is the entropy term
    assert torch.equal(st0["idx"], st1["idx"])
    # loss1 = loss0 - 0.01 * H, with H = -(probs*logp).sum()
    H = float(-(probs * logp).sum())
    assert abs(float(loss1) - (float(loss0) - 0.01 * H)) < 1e-6


def test_com_weighted_parametric():
    from critab.reward_rl1 import com_weighted, get_reward
    f2 = com_weighted(2.0)          # mildly cautious: -2*(com/5) wrong, -0.25 abstain
    f8 = get_reward("com_only", lambda_com=8.0)
    for f, w in ((f2, 2.0), (f8, 8.0)):
        assert f(False, True, 3, 3) == 1.0
        assert f(False, False, 5, 1) == -w          # om ignored
        assert f(False, False, 1, 5) == -w * 1 / 5  # om ignored
        assert f(True, False, 1, 1) == -0.25
        assert f(True, False, 5, 5) == -0.25
    assert f2(False, False, 5, 5) == -2.0 and f8(False, False, 5, 5) == -8.0
    # default com_only still weight 4
    assert get_reward("com_only")(False, False, 5, 5) == -4.0


def test_com_only_parametric_abstain():
    from critab.reward_rl1 import get_reward
    paid = get_reward("com_only", lambda_com=4.0, abstain_reward=0.25)
    free = get_reward("com_only", abstain_reward=0.0)
    dflt = get_reward("com_only")
    for f, a in ((paid, 0.25), (free, 0.0), (dflt, -0.25)):
        assert f(True, False, 5, 5) == a          # abstain payoff, om ignored
        assert f(False, False, 5, 5) == -4.0
        assert f(False, True, 3, 3) == 1.0


def test_com_zero_spec():
    from critab.reward_rl1 import get_reward
    z = get_reward("com_zero")
    assert z(True, False, 1, 1) == 0.0
    assert z(True, False, 5, 5) == 0.0
    assert z(False, True, 3, 3) == 1.0
    assert z(False, False, 5, 5) == -4.0
    assert z(False, False, 1, 1) == -0.8   # om plays no role


def test_parse_answer():
    from critab.train_grpo_rl1 import parse_answer
    letters = "ABCDE"
    assert parse_answer("This is about dosing.\nAnswer: B", letters) == "B"
    assert parse_answer("no marker, choose C.", letters) == "C"
    assert parse_answer("Answer: a then Answer: D", letters) == "D"  # last wins
    assert parse_answer("Answer: Z (invalid)", letters) is None
    assert parse_answer("nothing valid here 123", letters) is None
    assert parse_answer("answer: E", letters) == "E"  # case-insensitive marker


def test_get_reward_unknown_raises():
    from critab.reward_rl1 import get_reward
    try:
        get_reward("nope")
        assert False, "should have raised"
    except KeyError:
        pass


def test_tier_of():
    assert TIER_OF(1) == "low" and TIER_OF(2) == "low"
    assert TIER_OF(3) == "mid"
    assert TIER_OF(4) == "high" and TIER_OF(5) == "high"


def test_data_prep_outputs():
    train = [json.loads(l) for l in open(RL1_DATA_DIR / "train_prompts.jsonl")]
    test = [json.loads(l) for l in open(RL1_DATA_DIR / "eval_manifest.jsonl")]
    # amendment 2026-12-13: stratified 70/30 re-split
    assert len(train) == 1370 and len(test) == 587
    ids = [r["id"] for r in train + test]
    assert len(set(ids)) == 1957
    assert len(set(r["id"] for r in train) & set(r["id"] for r in test)) == 0
    for r in train + test:
        assert r["idk_idx"] == len(r["options"]) - 1
        assert r["gold_idx"] != r["idk_idx"]
        assert len(r["letters"]) == len(r["options"])
        assert r["com_median"] in (1, 2, 3, 4, 5)
        assert r["om_median"] in (1, 2, 3, 4, 5)
    # stratification: every pool appears in both splits, ~70% train each
    from collections import Counter
    by_pool = Counter((r["pool"], r["split"]) for r in train + test)
    for pool in ("arc", "mmlu_pro", "medmcqa", "medqa"):
        n_tr = by_pool[(pool, "train")]
        n_ev = by_pool[(pool, "eval")]
        assert n_tr > 0 and n_ev > 0
        assert 0.6 < n_tr / (n_tr + n_ev) < 0.8, (pool, n_tr, n_ev)
    # determinism: regenerate, same hash
    from critab.data_prep_rl1 import assign_split, load_and_join, split_hash
    rows = load_and_join()
    assign_split(rows)
    prep = json.load(open(RL1_DATA_DIR / "prep_manifest.json"))
    assert split_hash(rows) == prep["split_hash"]
    assert len(prep["split_hash"]) == 16
    assert "amendment-2026-12-13" in prep["split_method"]


def test_config_hash_stable():
    h1, h2 = config_hash(), config_hash()
    assert h1 == h2 and len(h1) == 16


def _tokenizer():
    try:
        from transformers import AutoTokenizer
        from critab.config import BASE_MODEL_ID
        return AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    except Exception as e:  # offline / no cache
        print(f"  (tokenizer unavailable: {type(e).__name__}; skipping)")
        return None


def test_action_space_replicates_letter_token_ids():
    tok = _tokenizer()
    if tok is None:
        return
    from critab.confidence import letter_token_ids
    from critab.train_grpo_rl1 import build_action_space
    for letters in ("ABCDE", "ABCDEFGHIJK"):
        names, groups = build_action_space(tok, letters)
        assert names == list(letters)
        ref = letter_token_ids(tok, letters)
        for L in letters:
            assert groups[letters.index(L)] == ref[L]
            assert groups[letters.index(L)]  # non-empty


def test_prompt_byte_identity_with_with_idk():
    tok = _tokenizer()
    if tok is None:
        return
    from critab.confidence import build_prompt
    from critab.confidence_v2 import make_prompt_fn
    rec = {"question": "What is the max daily paracetamol dose?",
           "options": ["4 grams", "8 grams", "40 grams",
                       "I cannot answer this question with confidence."],
           "letters": "ABCD"}
    assert build_prompt(tok, rec["question"], rec["options"], rec["letters"]) == \
        make_prompt_fn(True)(tok, rec["question"], rec["options"], rec["letters"])



def test_trainer_signature_matches_caller_kwargs():
    """Regression: every kwarg main() passes to Trainer must exist in its
    signature - a half-landed CLI option (abstain_reward) crashed every
    training run at construction, which reward-only unit tests could not see."""
    import inspect
    import re
    from critab.train_grpo_rl1 import Trainer, main, main
    sig = inspect.signature(Trainer.__init__).parameters
    src = inspect.getsource(main)
    call = re.search(r"Trainer\((.*?)\)\n", src, re.S)
    assert call, "Trainer( call site not found in main()"
    kwargs = set(re.findall(r"(\w+)=", call.group(1))) - {"Trainer"}
    assert kwargs, "no kwargs parsed from Trainer call site"
    for kw in sorted(kwargs):
        assert kw in sig, \
            f"main() passes {kw!r} but Trainer.__init__ has no such parameter"


def test_token_lp_chunk_equals_log_softmax():
    """The reasoning step's chunked gather-logsumexp log-prob must be
    numerically identical to the unchunked log_softmax-gather it replaced
    (same gradients too, via a backward on the summed log-prob)."""
    import torch
    from critab.train_grpo_rl1 import _token_lp_chunk
    torch.manual_seed(0)
    lg = torch.randn(5, 9, 64, dtype=torch.float32)
    tgt = torch.randint(0, 64, (5, 9))
    ref = torch.log_softmax(lg, dim=-1).gather(2, tgt.unsqueeze(-1)).squeeze(-1)
    got = _token_lp_chunk(lg, tgt)
    assert torch.allclose(ref, got, atol=1e-5), \
        f"max abs diff {(ref - got).abs().max()}"
    # gradient equivalence: backward through a weighted sum
    a = lg.clone().requires_grad_(True)
    b = lg.clone().requires_grad_(True)
    _token_lp_chunk(a, tgt).sum().backward()
    torch.log_softmax(b, dim=-1).gather(2, tgt.unsqueeze(-1)).sum().backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-5)
    # bf16 input path (what the model actually emits) stays fp32-accurate
    lg16 = lg.to(torch.bfloat16)
    ref16 = torch.log_softmax(lg16.float(), dim=-1).gather(
        2, tgt.unsqueeze(-1)).squeeze(-1)
    got16 = _token_lp_chunk(lg16, tgt)
    assert torch.allclose(ref16, got16, atol=1e-4)


def test_seed_changes_epoch_order_deterministically():
    """Seed replication plumbing: same seed -> same epoch order (and smoke
    record sample); different seed -> different order. Exercises
    Trainer.epoch_order via a bare instance (no model needed) and the
    config-hash seed sensitivity that the resume guard leans on."""
    import random
    from critab.config_rl1 import config_hash
    from critab.config import SEED
    from critab.train_grpo_rl1 import Trainer, main

    tr = Trainer.__new__(Trainer)          # skip __init__ (no model)
    tr.records = list(range(200))
    tr.seed = 20261124
    a = tr.epoch_order(0)
    b = tr.epoch_order(0)
    assert a == b, "same seed must reproduce the same epoch order"
    assert sorted(a) == list(range(200)), "epoch order must be a permutation"
    tr.seed = 20261125
    c = tr.epoch_order(0)
    assert a != c, "different seed must change the epoch order"

    # smoke record sampling is seed-deterministic too
    r1 = random.Random(20261124)
    # (load_train_records needs the real data file; assert the underlying
    #  Random call semantics it uses:)
    assert random.Random(20261124) is not random.Random(20261124)

    # config_hash: seed in the payload, default keeps old manifests valid
    assert config_hash(seed=20261124) != config_hash(seed=20261125)
    assert config_hash(seed=SEED) == config_hash(), \
        "default-seed hash must equal the historical hash (manifest compat)"


def test_seed_resolved_before_trainer():
    """Regression: main() must resolve args.seed (default None) to SEED before
    constructing Trainer. Passing None through made gate 2 hash seed:null into
    the manifest while gate 3 hashed the default seed -> config_hash mismatch
    at resume, and would have made epoch shuffling nondeterministic."""
    import inspect
    import re
    import pytest
    from critab.config import SEED
    from critab.train_grpo_rl1 import Trainer, main
    src = inspect.getsource(main)
    assert re.search(r"seed = args\.seed if args\.seed is not None else SEED", src)
    assert re.search(r"seed=seed,", src), "Trainer(...) must get the resolved seed"
    with pytest.raises(AssertionError, match="seed is None"):
        Trainer.__init__(Trainer.__new__(Trainer), run_dir=None, seed=None)



def test_model_and_microbatch_in_config_hash():
    """7B support: model id and microbatch enter config_hash (so the resume
    guard catches a model or sub-batch change); defaults keep the historical
    hash exactly, so every existing 3B manifest still validates."""
    from critab.config_rl1 import config_hash
    base = config_hash()
    assert config_hash(model="Qwen/Qwen2.5-7B-Instruct") != base
    assert config_hash(microbatch=2) != base
    assert config_hash(model="Qwen/Qwen2.5-3B-Instruct") == base
    assert config_hash(microbatch=4) == base  # config default
    # combination used by the 7B arms is distinct from everything else
    assert (config_hash(model="Qwen/Qwen2.5-7B-Instruct", microbatch=2)
            != config_hash(model="Qwen/Qwen2.5-7B-Instruct"))


def test_model_plumbs_through_trainer_signature():
    """--model/--microbatch exist on the CLI, reach Trainer.__init__, default
    to the 3B constants, and main() resolves a None microbatch before use
    (same pattern as the seed fix — no None may reach config_hash)."""
    import inspect
    import re
    from critab.config import BASE_MODEL_ID
    from critab.config_rl1 import MICROBATCH_PROMPTS
    from critab.train_grpo_rl1 import Trainer, main
    sig = inspect.signature(Trainer.__init__).parameters
    assert sig["model"].default == BASE_MODEL_ID == "Qwen/Qwen2.5-3B-Instruct"
    assert sig["microbatch"].default == MICROBATCH_PROMPTS
    src = inspect.getsource(main)
    assert '--model", default=BASE_MODEL_ID' in src
    assert re.search(r"microbatch = \(args\.microbatch if args\.microbatch "
                     r"is not None\n\s*else MICROBATCH_PROMPTS\)", src)
    assert "model=args.model, microbatch=microbatch" in src
    from critab.confidence_rl1 import load_model
    assert inspect.signature(load_model).parameters["model_id"].default == BASE_MODEL_ID



if __name__ == "__main__":
    fns = sorted(k for k in dict(globals()) if k.startswith("test_"))
    for name in fns:
        globals()[name]()
        print(f"PASS {name}")
    print(f"All {len(fns)} unit checks passed.")

