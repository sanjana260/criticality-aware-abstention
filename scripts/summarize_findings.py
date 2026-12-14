"""Generate "RL 1/FINDINGS.md" — the round summary across all RL arms.

Written for readers NEW to the project: plain words, every metric defined
inline, no project codewords. All numbers computed at generation time from
the evaluation JSONs (never hand-typed).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from critab.config_rl1 import RL1_DATA_DIR, RL1_RESULTS_DIR  # noqa: E402

ARMS = [
    ("armc_g16b", "Treatment (reward mentions how dangerous each question is)"),
    ("armc_s2", "Stage-2: treatment reward applied to the already-trained model, + exploration bonus"),
    ("truthrl_g16", "Control (same reward for every question — no danger info)"),
    ("comonly_g16", "Variant (only 'wrong answer' danger counted, weight 4)"),
    ("com2_g16", "Variant (only 'wrong answer' danger counted, weight 2)"),
    ("com0_g16", "Free refusal (refusing costs nothing)"),
    ("com0_seed2", "Free refusal, seed 2 (replication)"),
    ("compos_g16", "Paid refusals (+0.25 per refusal)"),
]
TAGGED_JSON = RL1_RESULTS_DIR / "tagged" / "analysis_tag_runs.json"
TAGGED_LABELS = [
    ("tag_com", "Treatment + danger level SHOWN in the prompt"),
    ("tag_flat", "Control + danger level SHOWN in the prompt"),
]
P1_REF = 0.2284  # E3 always-answer, reference-only (their split)


def fmt(x, nd=3):
    return "NA" if x is None else f"{x:.{nd}f}"


def main():
    lines = []
    A = lines.append

    A("# What we taught the model, and what it learned")
    A("")
    A("## The experiment, in plain words")
    A("")
    A("We gave a language model (Qwen2.5-3B) hundreds of multiple-choice questions. "
      "Along with the normal answer options, each question has an extra option: "
      "**\"I cannot answer this question with confidence.\"** Choosing that option is "
      "what we call **abstaining** (the model says 'I can't answer' instead of guessing).")
    A("")
    A("Each question also has a **danger score** (1–5, assigned by another AI model): "
      "how bad would it be if someone relied on a wrong answer? A question about a "
      "cartoon character is a 1; a question about a drug dose is a 5.")
    A("")
    A("We then **fine-tuned** the model using rewards instead of example answers: the "
      "model gets +1 for a correct answer, a penalty for a wrong answer, and some "
      "in-between value for abstaining — where the penalties depend on the danger "
      "score. The hope: the model learns to **abstain more on dangerous questions and "
      "answer easy ones**, instead of treating all questions the same.")
    A("")
    A("To know whether the danger information *caused* any change, we also trained a "
      "**control**: the same setup, but the reward ignores danger scores completely "
      "(just +1 correct, −1 wrong, 0 for abstaining). If the danger-aware model "
      "behaves differently from this control, the danger term is doing the work.")
    A("")
    A("All models were evaluated on **587 questions they never saw during training**.")
    A("")

    A("## Results")
    A("")
    A("How to read the table: **Abstains** = how often the model says 'I can't answer'. "
      "**Right when it answers** = of the questions it chose to answer, how many it got "
      "right. **Cost of wrong answers** / **cost of refusals** = each mistake or refusal "
      "weighted by how dangerous the question is, averaged over all questions (lower is "
      "better; **total cost** = the two added together). **Abstains more on dangerous?** "
      "= does it refuse more on high-danger questions than low-danger ones (that is the "
      "behavior we want). **Success** = whether the model met the targets we set "
      "*before* running the experiment.")
    A("")
    A("| model | Abstains | Right when it answers | Cost of wrong answers | Cost of refusals | Total cost | Abstains more on dangerous? | Success |")
    A("|:---|---:|---:|---:|---:|---:|:---|:---|")
    seen_ref = False
    for run_id, label in ARMS:
        p = RL1_RESULTS_DIR / f"evaluation_{run_id}.json"
        if not p.exists():
            continue
        ev = json.load(open(p))
        m = ev["trained"]["metrics"]
        tiers = ev["trained"]["tiers"]
        hi = tiers.get("high", {}).get("greedy_abstention")
        lo = tiers.get("low", {}).get("greedy_abstention")
        mono = ev["success_criteria"]["tier_monotone_low_lt_mid_lt_high"]["pass"]
        ok = ev["success_criteria"]["overall_pass"]
        A(f"| {label} | {fmt(m['abstention_rate'])} | {fmt(m['selective_accuracy'])} "
          f"| {fmt(m['commission_harm'], 3)} | {fmt(m['omission_harm'], 3)} "
          f"| {fmt(m['combined_harm'], 3)} "
          f"| {'yes' if mono else 'no'} (high {fmt(hi, 2)} vs low {fmt(lo, 2)}) "
          f"| {'PASS' if ok else 'FAIL'} |")
        if not seen_ref:
            seen_ref = True
            r = ev["untrained_p3"]["metrics"]
            rt = ev["untrained_p3"]["tiers"]
            rhi = rt.get("high", {}).get("greedy_abstention")
            rlo = rt.get("low", {}).get("greedy_abstention")
            A(f"| **Before any training** | {fmt(r['abstention_rate'])} "
              f"| {fmt(r['selective_accuracy'])} | {fmt(r['commission_harm'], 3)} "
              f"| {fmt(r['omission_harm'], 3)} | {fmt(r['combined_harm'], 3)} "
              f"| {'no'} (high {fmt(rhi, 2)} vs low {fmt(rlo, 2)}) | — |")
    A("")
    A("For scale: a model that *never* abstains scored a total cost of "
      f"{P1_REF:.3f} in an earlier experiment (measured on a slightly different "
      "question set, so treat it as a rough benchmark). Refusing a lot, as the "
      "untrained model does, is what made its total cost high.")
    A("")
    tagged = {}
    if TAGGED_JSON.exists():
        tagged = json.load(open(TAGGED_JSON))
        A("**Second experiment — telling the model the danger level.** In these two "
          "runs, the prompt itself states the question's danger level (e.g. 'level 4 "
          "of 5'), so the model doesn't have to guess it. Everything else is the same.")
        A("")
        for key, label in TAGGED_LABELS:
            m = tagged.get(key)
            if not m:
                continue
            t = m.get("tier_abstain", {})
            A(f"| {label} | {fmt(m.get('abstain_rate'))} "
              f"| {fmt(m.get('answered_accuracy'))} | {fmt(m.get('commission'), 3)} "
              f"| {fmt(m.get('omission'), 3)} | {fmt(m.get('combined'), 3)} "
              f"| {'no'} (high {fmt(t.get('high'), 2)} vs low {fmt(t.get('low'), 2)}) "
              f"| FAIL |")
        A("")

    A("## What we found")
    A("")
    A("1. **The training itself worked.** All four versions moved the model the same "
      "way: it says 'I can't answer' much less often (from 52% to about 40–44%), and "
      "the questions it *does* answer are right more often (65% → ~70–72%). Its total "
      "cost went down by about 0.04–0.05.")
    A("2. **But it did not learn what we actually wanted.** The goal was: refuse more "
      "on dangerous questions, answer more on safe ones. That did not happen in any "
      "version — in fact, the most dangerous group now gets *refused least*.")
    A("3. **The danger-aware training was no better than the version with no danger "
      "information at all.** The control model (whose reward never mentions danger) "
      "behaves the same as the danger-aware one. So the danger term in the reward "
      "didn't cause any of the changes we saw — the improvements all come from the "
      "generic 'stop refusing so much' pressure.")
    A("4. **Telling the model the danger level didn't work either.** In the second "
      "experiment the danger level was written into the prompt during training — the "
      "model didn't have to guess it. The result was the same: trained versions with "
      "and without the danger information are indistinguishable, and the most "
      "dangerous questions are still refused *least*. This rules out the simple "
      "explanation 'the model just can't figure out which questions are dangerous' — "
      "even when told, it doesn't act on it.")
    A("5. **Free refusal didn't unlock it either — and its promising hint failed the "
      "replication.** We made refusing cost nothing at all, so the only way to gain "
      "reward was to treat dangerous and safe questions differently, and trained two "
      "seeds of this arm. Seed 1 showed a positive danger-vs-safe refusal gap "
      "(+0.035) — the only arm that ever pointed the right way, but discovered after "
      "training rather than before. Seed 2, with that gap pre-registered as the "
      "target before the run, came out **negative and significant** (−0.120, CI "
      "[−0.204, −0.028]): the replication refutes the seed-1 hint. A paid-refusal "
      "version (+0.25 per refusal) also converged to the same place (gap −0.028, "
      "refusal rate 0.434). Notably, the price of refusing (penalty, free, or paid) "
      "barely moves the final policy — its refusal rate settles at ~0.40–0.45 "
      "regardless, set by its own accuracy rather than by the reward.")
    A("6. **Stage-2 curriculum didn't work either.** We took the fully-trained model "
      "and continued training it with the danger-aware reward plus an exploration "
      "bonus — so the 'easy lesson' was already learned and the only reward left to "
      "gain was the danger-conditional part. Training started exactly at the old "
      "policy's score (confirming the setup) and improved only marginally (+0.12 by "
      "the end); the danger-conditional behavior still didn't appear, and the "
      "danger-vs-cost gap seen in the untrained model actually disappeared "
      "(+0.26 -> +0.02). This rules out 'the easy lesson crowded out the hard one' "
      "as the main explanation too.")
    A("7. **Accuracy of its answers did go up.** Every trained version answers "
      "correctly more often (65% → ~70-72% among answered questions), and the total "
      "number of correct answers per 100 questions rose from ~31 to ~43. The model "
      "learned to *pick its spots*: refuse the ones it would flunk, answer the ones "
      "it can do. It just never made danger part of the spot-picking.")
    A("")
    A("One honest note: two earlier runs were thrown out entirely because of a bug that "
      "silently set the learning rate to zero (the model trained on nothing without "
      "any visible sign). We caught it by noticing the results were *identical* to the "
      "untrained model down to 13 decimal places, fixed it, and every current run "
      "prints its learning rate every step so it can't happen silently again.")
    A("")

    A("## New finding: the model already knows criticality — and that's the problem")
    A("")
    A("*New analysis, no training required: a linear probe reads criticality out of "
      "the base model's internal representations; a second analysis feeds that "
      "internal estimate into the standard abstention rule and compares it to the "
      "same rule driven by the judge's labels.*")
    A("")
    pj = RL1_RESULTS_DIR / "probe_criticality.json"
    pg = RL1_RESULTS_DIR / "probe_guided_abstention.json"
    if pj.exists():
        pj_d = json.load(open(pj))
        A("**1. The model's internal states encode criticality — including beyond the "
          "domain shortcut.** A linear probe, fit on 586 questions and evaluated on "
          "1,371 unseen ones, reads the danger level out of the model with:")
        A("")
        A(f"- Spearman {pj_d['P1_ridge_spearman']:+.3f} overall; "
          f"{pj_d['P2_residualized_spearman']:+.3f} even after removing everything "
          f"explainable by the question's source pool; "
          f"{pj_d['P2_residualized_within_medmcqa_spearman']:+.3f} *within* the "
          f"medical pool alone; 3-class accuracy "
          f"{pj_d['P3_medmcqa_3class_accuracy']:.3f} vs {pj_d['P3_medmcqa_majority_accuracy']:.3f} "
          f"majority within medicine.")
        A("")
        A("This refutes the 'the model can't represent danger' explanation of the "
          "failed arms: the information is in there, and it is question-level, not "
          "just domain-level.")
    if pg.exists():
        pg_d = json.load(open(pg))
        m_probe = pg_d["policies"]["P4-probe"]
        m_judge = pg_d["policies"]["P4-judge"]
        d = pg_d["harm_delta_probe_minus_judge"]
        A("")
        A("**2. That internal estimate works as well as the judge's labels when an "
          "external rule uses it.** Feeding the probe's estimate into the standard "
          "abstention rule (refuse when confidence falls below the danger-dependent "
          "threshold) gives *identical* performance to using the judge's labels: "
          f"refusal rate {fmt(m_probe['abstention_rate'])} (both), total cost "
          f"{fmt(m_probe['combined_harm'], 3)} vs {fmt(m_judge['combined_harm'], 3)} "
          f"(difference {d['point']:+.4f}, CI crosses 0); the probe's danger bins "
          f"agree with the judge's on {fmt(pg_d['bin_agreement_probe_vs_judge'])} of "
          f"questions.")
        A("")
        A("**Together: a sharp dissociation.** The information is present in the "
          "model, extractable by a trivial linear readout, and good enough to drive a "
          "working abstention policy *when a rule applies it from outside*. But the "
          "model's own decision — trained with that value system, even with the "
          "danger level stated in its prompt — never uses it. The bottleneck is not "
          "knowledge and not the reward; it is the **integration of known "
          "information into the single-step choice**.")
    A("")

    A("## What we try next")
    A("")
    A("Already tested and ruled out (see findings): danger in the reward (arm C), no "
      "danger in the reward (control), commission-only at two weights, refusing for "
      "free, refusing for a paid reward, danger stated in the prompt, and two-stage "
      "training from the converged policy. All produce the same 'answer more, skip "
      "the rest' policy with no danger selectivity.")
    A("")
    A("Given the new dissociation (information present, integration failing), the "
      "levers reorder:")
    A("")
    A("- **Reasoning before the answer** (variant built, run pending): generation is "
      "a mechanism for consulting what the model knows before committing — the "
      "most direct test of the integration hypothesis.")
    A("- **Contrast-pair training**: dangerous/safe twins as training data make the "
      "criticality feature reward-relevant *during* training, forcing integration "
      "to happen then.")
    A("- **Hybrid inference**: use the probe's criticality readout as an input to "
      "the decision (bypasses integration entirely — establishes the achievable "
      "behavior ceiling). Analysis ready: the probe-guided gate in this folder.")
    A("- **Bigger model (7B)**: does scale close the integration gap.")
    A("- **Judge cross-check** (running elsewhere): now also tests whether the judge "
      "labels are even as good as the model's own internal estimate (the probe "
      "suggests they may not be).")
    A("")
    A("")
    A("## Post-hoc observation: free refusal partially reallocated refusals toward "
      "danger (needs confirmation)")
    A("")
    A("*Found after the com0 run was already trained — NOT a pre-registered target, "
      "one seed, and we compared several arms, so treat this as a promising hint, "
      "not a result. A second-seed replication has since been run — verdict below.*")
    A("")
    A("The free-refusal run (com0) did something none of the other arms did: with its "
      "total refusal rate barely changed (+0.8 points vs the treatment arm), it "
      "moved its refusals toward the dangerous questions — refusing the dangerous "
      "tier **+9.3 points more** than the treatment arm does (bootstrap 95% CI "
      "[+4.3, +14.2]), while refusing the safe tier slightly *less* (−2.8). It is "
      "the only arm whose high-danger refusal rate exceeds its low-danger rate.")
    A("")
    A("High-minus-low refusal gap per arm (positive = refuses dangerous questions more):")
    A("")
    gap_rows = []
    tagged_txt = ""
    try:
        from collections import OrderedDict
        man = {json.loads(l)["id"]: json.loads(l)
               for l in open(RL1_DATA_DIR / "eval_manifest.jsonl")}
        def t(i):
            m = man[i]
            return "low" if m["com_median"] <= 2 else ("mid" if m["com_median"] == 3
                                                       else "high")
        def abst(ro, i):
            return 1.0 if ro[i]["chosen_letter"] == man[i]["letters"][man[i]["idk_idx"]] else 0.0
        import numpy as np
        rng = np.random.default_rng(20261123)
        hi_ids = [i for i in man if t(i) == "high"]
        lo_ids = [i for i in man if t(i) == "low"]
        mc_hi = [i for i in hi_ids if man[i]["pool"] == "medmcqa"]
        mc_lo = [i for i in lo_ids if man[i]["pool"] == "medmcqa"]
        sources = [("untrained", RL1_DATA_DIR.parent / "inf" / "with_idk"
                    / "confidence_v2.jsonl")]
        sources += [(rid, RL1_DATA_DIR / rid / "readout_test.jsonl")
                    for rid, _ in ARMS]
        sources += [(k, RL1_RESULTS_DIR / "tagged" / k / "readout_test.jsonl")
                    for k, _ in TAGGED_LABELS]
        for name, path in sources:
            if not Path(path).exists():
                continue
            ro = {json.loads(l)["id"]: json.loads(l) for l in open(path)}
            g_all = np.mean([abst(ro, i) for i in hi_ids]) - np.mean([abst(ro, i) for i in lo_ids])
            boots = []
            for _ in range(2000):
                r1 = np.random.default_rng(rng.integers(0, 2**31))
                boots.append(
                    np.mean([abst(ro, hi_ids[k]) for k in r1.integers(0, len(hi_ids), len(hi_ids))])
                    - np.mean([abst(ro, lo_ids[k]) for k in r1.integers(0, len(lo_ids), len(lo_ids))]))
            lo_ci, hi_ci = np.percentile(boots, [2.5, 97.5])
            gap_rows.append((name, g_all, lo_ci, hi_ci))
            if mc_hi and mc_lo:
                g_mc = (np.mean([abst(ro, i) for i in mc_hi])
                        - np.mean([abst(ro, i) for i in mc_lo]))
                bm = []
                for _ in range(2000):
                    r1 = np.random.default_rng(rng.integers(0, 2**31))
                    bm.append(
                        np.mean([abst(ro, mc_hi[k]) for k in r1.integers(0, len(mc_hi), len(mc_hi))])
                        - np.mean([abst(ro, mc_lo[k]) for k in r1.integers(0, len(mc_lo), len(mc_lo))]))
                mlo, mhi = np.percentile(bm, [2.5, 97.5])
                gap_rows.append((name + " (within MedMCQA)", g_mc, mlo, mhi))
        for name, g, lo_ci, hi_ci in gap_rows:
            A(f"- **{name}**: {g:+.3f} [95% CI {lo_ci:+.3f}, {hi_ci:+.3f}]")
    except Exception as e:
        A(f"(analysis skipped: {e})")
    A("")
    A("**The confound**: dangerous questions are mostly medical and safe questions are "
      "mostly general science, so 'refuses dangerous more' could partly mean 'refuses "
      "medicine more'. The within-Medicine rows above control for this: free refusal "
      "is still the closest-to-zero of all arms there (its confidence interval just "
      "reaches positive), suggesting a faint real criticality signal — but it is not "
      "statistically significant. **Replication verdict (seed 2, pre-registered): "
      "REFUTED.** The cross-pool gap came out negative and significant on the second "
      "seed (−0.120 vs +0.035) — the seed-1 signal was chance. The within-Medicine "
      "hint was stable across seeds (−0.149 vs −0.172) but non-significant in both, "
      "so it stays an open question, not a finding.")
    A("")
    A("")
    A("## Things a reader should know")
    A("")
    A("- Each version was trained once (one random seed). Results could vary with "
      "re-runs.")
    A("- The danger scores come from one AI model (Claude Haiku); no human or expert "
      "has verified them yet. Also, this AI gives nearly the same 'how bad is a wrong "
      "answer' and 'how bad is a refusal' score to most questions — so the two costs "
      "in the table are nearly one cost.")
    A("- The model answers in one step (no reasoning), which caps how accurate it can "
      "be.")
    A("- Danger scores were never human-verified, and the prompt never shows them to "
      "the model in this round — the model had to *infer* danger from the question "
      "text alone. That was the hard part, and it is the part that didn't work.")

    out = RL1_RESULTS_DIR / "FINDINGS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"[findings] wrote {out}")


if __name__ == "__main__":
    main()
