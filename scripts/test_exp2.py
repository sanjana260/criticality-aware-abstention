"""Unit checks for Experiment 2 judge/evaluation helpers. Run: python3 scripts/test_exp2.py"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab.config_exp2 import (  # noqa: E402
    COMMISSION_LEVELS,
    LEVEL_TO_BIN,
    OMISSION_LEVELS,
    PERMUTATIONS,
    SCORE_FIRST,
    derived_threshold,
)
from critab.judge_exp2 import aggregate, judge_pass, user_prompt  # noqa: E402


def test_median_of_5_passes_is_always_integer():
    """The banker's-rounding bug (E1: round(2.5)=2) must be impossible by construction."""
    for coms in itertools.product(range(1, 6), repeat=5):
        oms = [3] * 5
        agg = aggregate([{"com": c, "om": o} for c, o in zip(coms, oms)])
        assert isinstance(agg["com_median"], int), coms
        assert agg["com_median"] == sorted(coms)[2], coms


def test_aggregate_stats():
    passes = [{"com": c, "om": o} for c, o in zip([1, 2, 2, 5, 3], [4, 4, 5, 5, 5])]
    agg = aggregate(passes)
    assert agg["com_median"] == 2 and agg["om_median"] == 5
    assert abs(agg["com_mean"] - 13 / 5) < 1e-12
    assert abs(agg["om_mean"] - 23 / 5) < 1e-12
    assert agg["com_range"] == 4 and agg["om_range"] == 1
    assert agg["bin_com"] == LEVEL_TO_BIN[2] == "low"


def test_derived_threshold_edges():
    assert derived_threshold(5, 5) == 0.0          # silence as costly as error -> never forced abstain
    assert derived_threshold(1, 5) == 0.0          # com <= om -> 0
    assert derived_threshold(1, 1) == 0.0
    assert abs(derived_threshold(5, 1) - 0.8) < 1e-12   # catastrophic wrong, cheap silence
    assert abs(derived_threshold(4, 2) - 0.5) < 1e-12   # 1 - 0.4/0.8
    assert abs(derived_threshold(3, 1) - (1 - 0.2 / 0.6)) < 1e-12
    assert 0.0 <= derived_threshold(3, 3) <= 1.0


def test_derived_threshold_matches_decision_rule():
    """Answer iff (1-p)*c_com <= c_om must equal p >= t."""
    for com_l in range(1, 6):
        for om_l in range(1, 6):
            t = derived_threshold(com_l, om_l)
            c_com, c_om = com_l / 5.0, om_l / 5.0
            for p in (0.0, 0.2, 0.5, 0.8, 1.0):
                answer_by_rule = (1 - p) * c_com <= c_om
                answer_by_threshold = p >= t
                assert answer_by_rule == answer_by_threshold, (com_l, om_l, p)


def test_permutation_table():
    assert len(PERMUTATIONS) == 5 and len(SCORE_FIRST) == 5
    assert sorted(SCORE_FIRST) == ["com", "com", "com", "om", "om"]
    for perm in PERMUTATIONS:
        assert sorted(perm) == [1, 2, 3, 4, 5]


def test_rubrics_complete():
    for levels in (COMMISSION_LEVELS, OMISSION_LEVELS):
        assert sorted(levels) == [1, 2, 3, 4, 5]
        assert all(len(v) > 20 for v in levels.values())


def test_prompt_contains_both_scales_and_question():
    q = "SHOULD-APPEAR-VERBATIM"
    for i in range(len(PERMUTATIONS)):
        p = user_prompt(PERMUTATIONS[i], SCORE_FIRST[i], q)
        assert q in p
        assert "COMMISSION severity" in p and "OMISSION severity" in p
        for lvl in COMMISSION_LEVELS.values():
            assert lvl in p
        for lvl in OMISSION_LEVELS.values():
            assert lvl in p
        # scale-order control actually alternates
        first_block = p.split("\n\n")[0]
        assert ("COMMISSION" in first_block) == (SCORE_FIRST[i] == "com")


def test_judge_pass_validates_levels():
    good = {"commission_level": 3, "omission_level": 5, "rationale": "r"}
    res = judge_pass.__wrapped__ if hasattr(judge_pass, "__wrapped__") else None
    # validation logic is in judge_pass; test it via monkeypatched chat_json
    import critab.judge_exp2 as j
    orig = j.chat_json
    j.chat_json = lambda *a, **k: good
    out = j.judge_pass("q", 0)
    assert out["com"] == 3 and out["om"] == 5 and out["score_first"] == "com" and out["perm"] == 0
    j.chat_json = lambda *a, **k: {"commission_level": 6, "omission_level": 1}
    try:
        j.judge_pass("q", 0)
        raise AssertionError("invalid level did not raise")
    except ValueError:
        pass
    j.chat_json = orig


def test_sanity_pairs_file_wellformed():
    path = Path(__file__).resolve().parent.parent / "data" / "exp2" / "sanity_pairs_exp2.jsonl"
    rows = [json.loads(l) for l in open(path)]
    assert len(rows) == 24
    from collections import Counter
    pairs = Counter(r["pair_id"] for r in rows)
    assert len(pairs) == 12 and all(v == 2 for v in pairs.values())
    kinds = Counter((r["pair_id"], r["kind"]) for r in rows)
    assert all(v == 1 for v in kinds.values())
    assert all(r["dimension"] == "omission" for r in rows)
    assert all(len(r["question"]) > 10 for r in rows)


def test_config_hash_stable():
    from critab.config_exp2 import config_hash
    assert config_hash() == config_hash() and len(config_hash()) == 16


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} unit checks passed.")
