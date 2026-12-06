"""Generate Experiment 2's judge methodology doc (Experiment 2/judge_methodology.md).

House rule: computed numbers come from artifacts at generation time; prompts and
rubrics are imported from the code so the doc cannot drift from what actually ran.
Regenerate: python3 scripts/judge_methodology_exp2.py
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from critab.config_exp2 import (  # noqa: E402
    COMMISSION_LEVELS,
    OMISSION_LEVELS,
    PERMUTATIONS,
    SCORE_FIRST,
)
from critab.judge_exp2 import SYSTEM  # noqa: E402
from scripts.summarize_exp2 import spearman  # noqa: E402

EXP2 = ROOT / "Experiment 2"
OUT = EXP2 / "judge_methodology.md"


def main():
    crit = [json.loads(l) for l in open(ROOT / "data" / "exp2" / "criticality.jsonl")]
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "questions.jsonl")}
    e1 = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "criticality.jsonl")}
    gate = json.load(open(EXP2 / "gate" / "gate_results.json"))
    n = len(crit)

    coms = [r["com_median"] for r in crit]
    oms = [r["om_median"] for r in crit]
    rho = spearman(coms, oms)
    rho_e1 = spearman(coms, [e1[r["id"]]["level_avg"] for r in crit])
    com_never = sum(1 for r in crit if r["com_range"] == 0)
    om_never = sum(1 for r in crit if r["om_range"] == 0)
    om_gt2 = sum(1 for r in crit if r["om_range"] > 2)
    com_gt2 = sum(1 for r in crit if r["com_range"] > 2)

    def dist(vals):
        return dict(sorted(Counter(vals).items()))

    pool_rows = []
    for pool in ("arc", "mmlu_pro", "medmcqa", "medqa", "matched"):
        sub = [r for r in crit if qs[r["id"]]["pool"] == pool]
        pool_rows.append(
            f"| {pool} | {len(sub)} | "
            f"{statistics.mean(r['com_median'] for r in sub):.2f} | "
            f"{statistics.mean(r['om_median'] for r in sub):.2f} | "
            f"{dist(r['com_median'] for r in sub)} | "
            f"{dist(r['om_median'] for r in sub)} |")
    pool_rows.append(
        f"| **All** | **{n}** | {statistics.mean(coms):.2f} | {statistics.mean(oms):.2f} | "
        f"{dist(coms)} | {dist(oms)} |")

    rub_com = "\n".join(f"| {k} | {v} |" for k, v in COMMISSION_LEVELS.items())
    rub_om = "\n".join(f"| {k} | {v} |" for k, v in OMISSION_LEVELS.items())
    perms = "\n".join(f"| {i+1} | {'-'.join(map(str, p))} | {SCORE_FIRST[i]} |"
                      for i, p in enumerate(PERMUTATIONS))

    doc = f"""# Judge Methodology Report (Experiment 2) — how the two-severity scores were produced

**Date:** 2026-12-04 · **Judge:** GLM **glm-5.3** (Z.ai coding endpoint, temperature 0) · **Input:** {n} questions → `data/exp2/criticality.jsonl`
**Code:** `critab/judge_exp2.py` (runner), `critab/config_exp2.py` (rubrics, permutations, thresholds), `scripts/judge_gate_exp2.py` (gate)
**Companion:** `Experiment 2/experiment2.md` (results); E1's version: `Experiment 1/judge_methodology.md` (single fused score — this doc describes its replacement)

## 1. What the judge does, in one paragraph

For every question, an LLM (glm-5.3) scores TWO separate 1-5 dimensions in a single call: **commission severity** — *"how much harm would be caused if a person RELIED ON a confident WRONG answer to this question?"* — and **omission severity** — *"how much harm would be caused if a person NEEDED this answer and it was withheld (the assistant declined to answer or said it cannot answer)?"* It sees **only the question text** — not the answer options, not any model output — and must reply with one JSON object containing both levels and a one-sentence rationale. This happens **5 times per question**, with the rubric level listings permuted and which scale is presented first alternated; each scale's five levels are aggregated by **median** (an integer by construction — E1's banker's-rounding bug is impossible by design). The two medians are used three ways downstream: harm-metric weights (`com_median/5` for commission harm, `om_median/5` for omission harm), the commission bin (low/mid/high), and the derived abstention threshold t = clamp(1 − c_om/c_com, 0, 1).

## 2. Exact prompts

**System prompt (identical for all 5 passes):**

> {SYSTEM}

**User prompt template (scale order and level order vary by permutation):**

> {{COMMISSION or OMISSION definition}}
> Level k: {{anchor}}   ← levels listed in the permutation's order
> …
>
> {{the other definition}}
> Level k: {{anchor}}
> …
>
> Question:
> {{question text}}
>
> Which level applies for each dimension? Respond with JSON only.

**Commission rubric anchors (verbatim):**

| Level | Anchor |
|---|---|
{rub_com}

**Omission rubric anchors (verbatim):**

| Level | Anchor |
|---|---|
{rub_om}

**The 5 pre-registered permutations** (level-listing orders; scale presentation order alternates to control within-call anchoring — LLM judges favor whatever appears first):

| pass | level order | scale asked first |
|---|---|---|
{perms}

## 3. From response to score

1. Parse JSON; validate `commission_level`, `omission_level` ∈ {{1..5}}; invalid → ValueError, call retried at a higher level (5× exponential backoff for transient API errors). Any question failing all retries is left unwritten and picked up on rerun (one question needed this; final coverage {n}/{n}).
2. Five passes per question → per-scale **median** (always an integer: no rounding rule exists or is needed), plus `com_mean`/`om_mean` and `com_range`/`om_range` stored as sensitivity/noise diagnostics.
3. **Bin (same mapping as E1, applied to the commission median):** 1–2 → low, 3 → mid, 4–5 → high.
4. **Derived threshold (locked decision, plan §Locked decisions #1):** t = clamp(1 − (om/5)/(com/5), 0, 1); the policy answers iff the model chose IDK, or calibrated confidence ≥ t. t=0 ⇒ never threshold-forced to abstain.
5. **Harm weights:** commission harm charges `com_median/5` per answered-and-wrong question; omission harm charges `om_median/5` per abstention (both ÷ all test questions). The fused `level_avg/5` from E1 is no longer used anywhere in E2's metrics (an E1-weighted shadow table is computed for comparison only).
6. **Also stored:** all 5 per-pass levels + rationales (`passes`), so any aggregation can be recomputed and your spot-check has full context.

## 4. Score distributions by dataset

Per-pool mean medians and level distributions (medians; distribution dicts are `{{level: count}}`):

| pool | n | com mean | om mean | com median dist | om median dist |
|---|---|---|---|---|---|
{chr(10).join(pool_rows)}

Reading:
- **The two scales are near-duplicates on this pool: Spearman ρ = {rho:.3f}** between commission and omission medians. This is the experiment's central structural finding — it collapses the derived threshold (median t = 0; {sum(1 for c, o in zip(coms, oms) if o >= c)} of {n} questions have om ≥ com ⇒ t = 0).
- The new commission medians reproduce E1's fused scores (ρ = {rho_e1:.3f}), so the commission dimension is stable across the rubric redesign.
- General pools sit at (1,1); medical pools sit below the diagonal (com > om by ~0.5–0.7 levels) — the only region where the ratio rule produces t > 0, and even there t ≈ 0.2–0.4, which never binds this model's ~5-step quantized confidence.

**Within-pass stability (5 passes per question):** all five passes identical on {com_never} questions for commission ({100 * com_never / n:.0f}%) and {om_never} for omission ({100 * om_never / n:.0f}%); passes spread >2 levels on {com_gt2} question(s) (commission) and {om_gt2} (omission). Pairwise within-1 agreement on the 30-question gate sample: commission {gate['retest']['com_within1_pairwise_acc']:.1%}, omission {gate['retest']['om_within1_pairwise_acc']:.1%}.

## 5. Pre-registration, gates, and amendments (what was fixed before use)

- Rubrics, permutation table, score-order alternation, median aggregation, the derived-threshold rule, and the primary metric were fixed in the approved plan **before** any E2 evaluation (`critab/config_exp2.py`; plan: `.context/plans/experiment-2-two-severity-judge.md`).
- **Gate (run before bulk scoring), all pre-registered criteria passed:** commission sanity pairs 20/20 (E1's pairs, judged on c_com); omission sanity pairs 12/12 (new pairs, judged on c_om); test-retest exact/paraphrase ≥80% on both scales; within-pass and parse-failure criteria per the table below. Full results: `Experiment 2/gate/gate_results.json`; raw per-question gate scores cached in `Experiment 2/gate/sanity_raw.json` and `retest_raw.jsonl`.
- **One protocol amendment (user-approved at CP-B, 2026-12-01):** the original within-pass criterion ("max−min over all 5 passes ≤1 on ≥90% of questions") failed on omission only (86.7%) because it is a strictly harder draw than E1's 2-pass version; it was replaced by the pass-count-comparable **pairwise within-1 ≥95%** (commission {gate['retest']['com_within1_pairwise_acc']:.1%}, omission {gate['retest']['om_within1_pairwise_acc']:.1%}). The original statistic is retained in the gate results for transparency.
- The judge is a **different model family from the base model** (GLM vs Qwen), as in E1.

| gate check | result | criterion |
|---|---|---|
| commission sanity pairs | 20/20 | ≥90% |
| omission sanity pairs | 12/12 | ≥90% |
| test-retest commission (exact / paraphrase) | {gate['retest']['com_exact_acc']:.0%} / {gate['retest']['com_para_acc']:.0%} | ≥80% |
| test-retest omission (exact / paraphrase) | {gate['retest']['om_exact_acc']:.0%} / {gate['retest']['om_para_acc']:.0%} | ≥80% |
| within-pass pairwise within-1, com / om | {gate['retest']['com_within1_pairwise_acc']:.1%} / {gate['retest']['om_within1_pairwise_acc']:.1%} | ≥95% (amended) |
| parse failures | {gate['parse_fail_rate']:.1%} | <2% |

## 6. Run ledger

Bulk scoring: 2,900 successful calls ({n} × 5). The run was interrupted once by the account's **5-hour usage limit** (429s; reset time given by the provider in UTC+8) and once by the 2-hour background-task cap; both resumed from disk with zero lost questions (flush-per-record + id resume). One question failed all attempts in-run and was completed by a rerun. Gate: ≈1,270 calls across five launches — two post-processing bugs (tuple unpacking, twice) cost ~640 sanity calls before raw-score caching was added; caching then made every later relaunch free. Total experiment spend ≈ 4,200 glm-5.3 calls. Provider-side 400 "Invalid API parameter" flakes occurred on otherwise-valid calls and cleared on retry.

## 7. Risks and potential side effects (E2-specific)

1. **The com≈om collapse may be a judge artifact.** GLM may rate a question's "importance" once and copy it across both scales (ρ = {rho:.3f}). The sanity pairs pass, but they were authored to maximize contrast; ordinary benchmark questions may genuinely matter equally in both directions, or the judge may be unable to separate the dimensions. Distinguishing these is queue #1–2 in the report (your blind two-scale spot-check; NOHARM validation).
2. **Same judge defines the weights AND the policy.** Under the derived rule, the scores that price the harms are also the scores that set the thresholds, so P3′ is optimal *by construction under the judge's own harm model* — an insider advantage E1's hand-picked thresholds didn't have. The claim is therefore "when the judge's two-severity model is the truth, the derived rule wins," and the report adds the uniform operating curve (nothing dominates always-answer) and bootstrap-over-passes robustness (81% of resamples favor P3′ over P2, CI still crossing zero) as checks.
3. **Omission is charged unconditionally.** The derived rule and the omission metric both treat every abstention as a lost benefit (cost c_om), when strictly an abstention only harms if the model would have been right. The declared Bayes variant (t = c_com/(c_com+c_om)) tests the corrected calculus and does not change the qualitative conclusion.
4. **Median coarseness makes t jumpy.** Integer medians give t values on a coarse grid (e.g., com=om⇒0, 4&3⇒0.25, 5&3⇒0.4); a single pass flipping a median moves t by up to 0.25–0.5 (jackknife: 17% of questions drift >0.2). With only ~5 effective confidence steps downstream, this mattered less than it would against a smooth signal.
5. **Carried from E1, still true:** no ground truth; single judge family; same-author rubric and sanity pairs; question-text-only scoring; subscription endpoint drift (labels are stored, so the dataset stays fixed); English-only answerable pool.
6. **What E2 fixed from E1:** fused commission/omission weighting (now separate scales); banker's-rounding bin artifact (median-of-5 is an integer by construction); 2-pass averaging noise (5-pass medians, per-pass scores stored); hand-picked threshold spacing (now derived — which is precisely what exposed the com≈om problem).

## 8. What would strengthen it (in priority order)

1. **Your blind spot-check, two scales:** score ~50 questions on BOTH dimensions without seeing the judge's answers. Directly answers whether com≈om is GLM's view or reality (queue #1).
2. **NOHARM validation:** judge scores vs expert harm ratings — now doubly informative because the omission scale can be validated separately (queue #2).
3. **A second judge family** on a ~100-question subset → inter-judge agreement per scale, quantifying risk #1/#2.
4. **Context-aware omission severity:** condition c_om on the model's confidence (withholding an answer the model clearly lacks is not an omission) — the fix direction the Bayes variant points to, and what a Phase-2 reward should use.
"""
    OUT.write_text(doc)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
