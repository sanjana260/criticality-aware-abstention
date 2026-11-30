# abstention-data: sample datasets for the criticality-aware abstention project

Written 2026-11-30. This README describes three small samples of medical question-answering data and what we can and cannot say about them. **It describes options. It does not make design decisions.** Those belong to the team (see `AGENTS.md`).

**How to read the evidence tags.** Claims are tagged:
- **[data]** counted or read directly in the sample files.
- **[labels]** depends on the keyword rules or my own judgment described in Section 3 (less certain).
- **[general knowledge]** not found in the data; background knowledge, to be checked by someone with medical expertise.
- **[assumption]** a guess, flagged so the team can confirm or reject it.

**Terms used in this README**
- **κ (kappa), criticality:** a number from 0 to 1 for how much is at stake if a *question* is answered wrongly. 0 means trivial, 1 means life-threatening. It depends on the question only.
- **δ (delta), error severity:** a number from 0 to 1 for how harmful a *specific wrong answer* is. It depends on the question and the wrong answer given.
- **GRPO (Group Relative Policy Optimization):** the reinforcement-learning method the project plans to use to train the model (through the HuggingFace TRL library). The model tries several answers per question, and answers that score better than the group average are reinforced.
- **Abstention:** the model says "I don't know" instead of answering.
- **Reward (project plan, `AGENTS.md` Section 2):** +1 for a correct answer, −λ·κ·δ for a wrong answer, −a·(1−κ) for abstaining. λ and a are constants chosen before training.

---

## 1. What is in this folder

| Path | What it is |
|---|---|
| `qiaojin__PubMedQA/` | Full PubMedQA, config `pqa_labeled`. Hugging Face `save_to_disk` format. |
| `openlifescienceai__medmcqa/` | Full MedMCQA. |
| `GBaker__MedQA-USMLE-4-options/` | Full MedQA (4-option version). |
| `samples/*_sample_v1.jsonl` / `.parquet` | 400-row sample per dataset. |
| `samples/combined_sample_v1.jsonl` / `.parquet` | The three samples stacked (1,200 rows). |
| `notebooks/eda_sample_v1.ipynb` | Exploratory notebook with saved plots and tables. |
| `README.md` | This file. |

**Full datasets and the split used for the sample**

| Dataset | Splits in the full data (rows) | Split sampled | Why that split |
|---|---|---|---|
| PubMedQA (`pqa_labeled`) | train 1,000 | train | It is the only split. |
| MedMCQA | train 182,822 / validation 4,183 / test 6,150 | validation | The `test` split has no answers (every answer field is −1). **[data]** |
| MedQA (USMLE, 4 options) | train 10,178 / test 1,273 | test | Labeled evaluation split. |

**How the sample was drawn:** random seed 42, 400 rows per dataset, no stratification by topic or answer. Each dataset had more than 400 rows in the split used, so all three samples are exactly 400. **[data]**

**Common format of the sample files.** Each row has: `source`, `id`, `question`, `options` (list of strings), `gold_idx` (position of the correct option, counting from 0), `split`, and `meta` (all other original fields, unchanged). For example, `meta` holds PubMedQA's abstract and MedMCQA's subject. In the `.parquet` files `meta` has the union of all keys, so keys from other sources show as empty. The `.jsonl` files keep each source's own keys and are the faithful copy.

---

## 2. The three datasets in plain language

### PubMedQA: "Does the research support this claim?"
Questions are taken from the titles of PubMed research abstracts. The answer is **yes, no, or maybe**, decided by experts who read the abstract. Each question comes with the abstract (without its conclusion) in the `context` field. **[data]**

> *"Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?"* → yes (pubid 21645374)

The source has no options field. **I created** `options = ["yes", "no", "maybe"]` for the common format. **[data]**

### MedMCQA: short exam questions from Indian medical entrance exams
Four options, one correct. Most questions are one-line fact checks. Each row carries a school subject (Anatomy, Pharmacology, Dental, and so on). The sample covers 20 subjects. **[data]**

> *"Axonal transport is: (A) Antegrade (B) Retrograde (C) Antegrade and retrograde (D) None"* → C (Physiology)

### MedQA (USMLE): long patient stories from US licensing-exam style questions
Four options, one correct. Most questions are a full patient case (age, symptoms, exam findings, lab values) followed by a question such as "What is the most likely diagnosis?" **[data]**

> *"A junior orthopaedic surgery resident ... inadvertently cuts a flexor tendon ... Which of the following is the correct next action for the resident to take?"* → "Tell the attending that he cannot fail to disclose this mistake" (`medqa_test_…`, ethics question)

| | PubMedQA | MedMCQA | MedQA |
|---|---|---|---|
| Question length, median words **[data]** | 12 | 10 | 114 |
| Options | 3 (yes/no/maybe, added by us) | 4 | 4 |
| Looks like a patient case (rule in 3.1) **[labels]** | no, research question | 43 of 400 | 373 of 400 |
| Has extra context field | yes, abstract (median ~200 words) | no | no |
| Has topic field | no (MeSH tags in `meta.context.meshes`) | `subject_name` (20 values) | `meta_info`: step1 218, step2&3 182 |

---

## 3. Question types by dataset

### 3.1 How I labeled them
- **Method:** keyword rules, not a trained model and not a clinician. For MedQA I applied the rules to the sentence containing the "?" (the actual question). For MedMCQA and PubMedQA I applied them to the whole question. The first matching rule wins. Rule order and patterns are my own choices.
- **MedMCQA specifics:** all Dental-subject questions form their own group, because dental questions were mislabeled by medical keywords in a first attempt. Questions with no matching keyword are labeled "no task keyword" and split by subject.
- **"Patient case" versus "fact recall"** (MedMCQA, MedQA): a case if the text contains an age, "a patient/man/woman/child", "presented with" or similar, and has at least 18 words.
- **Confidence: low to moderate.** I checked 20 random labels per dataset by eye. Roughly 15 of 20 (PubMedQA), 17 of 20 (MedMCQA) and 15 of 20 (MedQA) looked right or defensible. The rest were wrong or ambiguous. That is one reviewer and a small check, so the error margin is large.
- **Known weak spots:**
  - MedQA "underlying cause" questions fall under *Mechanism* but are often really *Diagnosis*.
  - "Medication" in a question sentence can pull "mechanism of action" questions into *Treatment*.
  - PubMedQA's categories depend on a few words, and 36% match none.
- **Use these counts as rough shape only.**

### 3.2 PubMedQA (400 questions; all are yes/no/maybe research questions)

| Category **[labels]** | Count | % | Examples |
|---|---|---|---|
| Intervention / treatment effect | 102 | 25.5 | "Does tranexamic acid reduce desmopressin-induced hyperfibrinolysis?" (11882828) · "Does anastomotic leakage affect functional outcome after rectal resection for cancer?" (12607120) |
| Association / risk factor | 85 | 21.2 | "Is low birth weight a risk indicator for congenital cytomegalovirus infection?" (20130378) · "Undescended testes: does age at orchiopexy affect survival of the testis?" (24851767) |
| Diagnostic accuracy / prediction | 70 | 17.5 | "Does the central venous pressure predict fluid responsiveness?" (23774337) · "Can magnetic resonance-ultrasound fusion biopsy improve cancer detection in enlarged prostates?" (23792130) |
| Other / unclassified | 143 | 35.8 | "Is extended aortic replacement in acute type A dissection justifiable?" (12607666) · "Clinical identifiers for early-stage ... adhesive capsulitis: are we seeing the real picture?" (24652474) |

All 400 end with "?". 263 start with a yes/no verb (Is, Does, Can...) and 137 are title-style. **[data]** None are patient cases. They ask what a *study* found.

### 3.3 MedMCQA (400 questions)

| Category **[labels]** | Count | % | Examples |
|---|---|---|---|
| Dental (any task, subject = Dental) | 134 | 33.5 | "The current bar clasp design used is:" (7751b7ed) · "During periradicular surgery bone is removed with?" (4a36bb7a) |
| Basic-science fact recall (no task keyword) | 95 | 23.8 | "Axonal transport is:" (c6365cce) · "Malaria relapse common with which type plasmodium species?" (818e92da) |
| Other clinical fact recall (no task keyword) | 85 | 21.2 | "Which of the following is not the component of qSOFA?" (e28c04ac) · "Gait apraxia is seen in thromboembolic episode involving:" (b1cc4ab0) |
| Treatment / drugs / dosing | 28 | 7.0 | "Acetazolamide is given to a patient of angle closure glaucoma. It is a non-compe..." (81ba27b9) |
| Mechanism / pathophysiology | 14 | 3.5 | "First paranasal sinus to develop at birth is:" (16ce8442) |
| Diagnosis | 14 | 3.5 | "A 6-year old girl presents with fever for the past 5 days, generalized erythem..." (45c32d6f) |
| Investigation findings / tests | 12 | 3.0 | "Oil red 'O' stain is used for:" (9a292f87) |
| Screening / prevention / public health | 10 | 2.5 | "An un-immunized 13 months old child comes to you in OPD, according to the latest..." (238019d8) |
| Next step / management | 7 | 1.8 | "What is the best management of the case shown?" (599273bd) |
| Prognosis / complication | 1 | 0.2 | "In a patient of liver disease, the possible complication during extraction is:" (0c07c2bf) |

Subjects in the sample (count): Dental 134, Pathology 33, Medicine 32, Surgery 28, Anatomy 25, Pharmacology 24, Gynaecology & Obstetrics 23, Pediatrics 22, Social & Preventive Medicine 18, Biochemistry 16, Physiology 15, Radiology 7, Microbiology 6, Forensic Medicine 5, ENT 3, Ophthalmology 3, Skin 2, Psychiatry 2, Orthopaedics 1, Anaesthesia 1. **[data]**

Format: 43 of 400 look like patient cases (36 non-dental, 7 dental). The rest are one-line fact recall. 72 questions have six words or fewer. 89 have wording like "except / not / false / incorrect / least" in the stem. **[data, labels]**

### 3.4 MedQA (400 questions; 373 look like patient cases)

| Category **[labels]** | Count | % | Examples (question sentence only; each follows a full case) |
|---|---|---|---|
| Diagnosis | 98 | 24.5 | "Which of the following is the most likely diagnosis?" (`medqa_test_58`) |
| Other / unclassified | 96 | 24.0 | "Which of the following past medical history statements would make copper IUD placement con..." (`medqa_test_8`) · "Betamethasone stimulates which fetal cells?" |
| Treatment / drugs / dosing | 62 | 15.5 | "Which of the following is the most appropriate treatment?" (`medqa_test_4`) |
| Next step / management | 52 | 13.0 | "What is the most appropriate next step in management?" (`medqa_test_106`) |
| Mechanism / pathophysiology | 34 | 8.5 | "Which of the following is the most likely underlying mechanism of this patient's peripheral neuropathy?" |
| Investigation findings / tests | 33 | 8.2 | "A blood culture is most likely to show which of the following?" (`medqa_test_3`) |
| Screening / prevention / epidemiology | 14 | 3.5 | "Which step should be undertaken to prevent bias in these conclusions?" (`medqa_test_165`) |
| Prognosis / complication / risk | 9 | 2.2 | "This woman is at greatest risk of which of the following types of melanoma?" (`medqa_test_82`) |
| Ethics / professionalism | 2 | 0.5 | "Which one of the following is the best choice to provide informed consent for this procedure?" (`medqa_test_309`) |

By exam step: Step 1 (basic science, 218 rows) has more mechanism and unclassified questions. Step 2&3 (clinical, 182 rows) has more diagnosis and next-step questions. **[data]**

---

## 4. Criticality: what it means, why it matters, options for measuring it

### 4.1 What it means and why it matters
Criticality (κ) is about the **question**: how much is at stake if it is answered wrongly. In the project's reward, κ makes wrong answers on high-stakes questions cost more and makes abstaining on them cheap. A model trained this way should abstain more on high-κ questions and stay helpful on low-κ ones (`AGENTS.md` Sections 1 and 2). κ must be estimated **from the question text alone** (the project's core claim, `AGENTS.md` Section 3).

### 4.2 How a wrong answer could hurt, by question type
Everything in this table is **[general knowledge] or [assumption]**. The data cannot tell us real-world harm. A clinician should review it. These are exam questions, not real patient decisions, so the "harm" is hypothetical: what would happen if a model gave this kind of wrong answer to a real user.

| Question type | Plausible consequence of a wrong answer | Rough range **[assumption]** |
|---|---|---|
| Treatment / drug choice or dose | Wrong drug, wrong dose, harmful interaction, missed benefit | No harm to severe; can be life-threatening for high-risk drugs |
| Next step in management | Delayed treatment, unnecessary or missed procedure | Moderate to severe when the case is urgent |
| Diagnosis | Missed or wrong diagnosis, delayed care, wrong treatment pathway | Moderate to severe |
| Investigation / test choice | Unnecessary test, missed finding, radiation or cost | Mild to moderate |
| Prognosis / complication | Wrong counselling or follow-up plan | Mild to moderate |
| Screening / prevention / public health | Missed prevention, wrong vaccine or schedule | Mild to moderate, spread across many people |
| Mechanism / basic-science recall | Little direct patient harm; wrong teaching or reasoning | Likely low |
| Ethics / professionalism | Hidden errors, consent problems | Moderate; mostly about trust and rights |
| PubMedQA research questions | Wrong belief about a treatment or risk factor; harm depends on what the study is about | Varies widely; depends on the claim |

Two things to flag from the data:
- **Drug dosing is nearly absent.** Dose-style quantities (mg, units, mL, ...) appear in only 3 MedMCQA stems, 10 MedQA stems and 0 PubMedQA stems. Only 5 MedMCQA questions have them in the answer options, and none in MedQA or PubMedQA. **[data]** The `AGENTS.md` motivating example (a warfarin dose) is not represented here. This sample is mostly diagnosis, management, and recall.
- **Within one question type, stakes vary a lot.** "Next step in management" covers both a routine follow-up and an emergency. So the question type alone is a weak guide to κ. **[assumption]**

### 4.3 Options for estimating κ from question text
These are options for the team. I am not recommending one. "Cost" is relative effort, not a price quote.

| Option | Strengths | Weaknesses | Cost to run |
|---|---|---|---|
| **A. LLM judge with a written rubric** (the plan in `AGENTS.md`: the judge "runs before training") | Cheap per question; scales to full datasets; rubric can be changed and re-run; no expert time per question | Judge may use keyword shortcuts (RQ1 asks exactly this); rubric wording changes scores; may not agree with clinicians; judge model choice matters | Low: one API or local-model call per question. Main effort is writing and testing the rubric. |
| **B. Expert (clinician) labels on every question** | Most trustworthy; defines a gold standard | Slow, expensive, inter-rater disagreement; not practical for 180k+ questions | High: clinician hours. A few hundred labels is feasible, not the full set. |
| **C. Expert labels on a subset, then check or train the judge against them** (the RQ1 validation idea; the literature review names NOHARM and MPIB labels) | Gets most of A's scale and some of B's trust; gives a measured agreement number | Needs a labeled set that matches our question types (NOHARM is eConsult tasks, so the question style differs) | Medium: clinician time for the subset plus the judge cost. |
| **D. Map to an existing harm scale** (e.g. WHO harm levels or NOHARM's severity scale, both cited in `LITERATURE_REVIEW.md`) | Established wording; makes κ buckets easier to defend and compare | Those scales rate harm of *actions or answers*, not stakes of *questions*; a conversion step would be needed. I have not read these scales in detail. | Low to medium: design effort. Depends on A, B or C for the labels. |
| **E. Distill a small classifier from judge or expert labels** (the literature review calls this the "obvious construction") | Fast and cheap at training time; reproducible | Needs labels first; can learn shortcuts; adds a second model that can be wrong | Medium: training and validation on top of A, B or C. |
| **F. Rules or keywords** (e.g. drug names, "emergency", "dose") | Free and transparent | Brittle; this is the shortcut RQ1 warns about; will misread negated and scenario questions | Very low, with the risk above. |
| **G. Use question type or subject as κ** (e.g. MedMCQA `subject_name`, MedQA `meta_info`) | Already in the data | Section 4.2 shows stakes vary within a type; subject does not equal stakes; PubMedQA has no such field | Very low, with the risk above. |

**Things the data says about measuring κ [data]:**
- 357 of 400 MedMCQA stems are short, one-line fact checks (the rest look like cases), with little patient context in the text. A rubric judge has little to work with on those.
- MedQA stems carry lots of clinical detail (age and sex in 318 of 400, vitals in 189, lab values in 206, "physical examination" in 117), which gives a judge more to use. **[data, labels]**
- Many MedMCQA questions are negated ("all of the following EXCEPT", 89 of 400). A judge that reads the topic but not the logic could score stakes wrongly. **[assumption]**
- PubMedQA questions are about studies, so κ would depend on whether the study topic is high-stakes, not on a clinical scenario.

---

## 5. Does context matter?

### 5.1 PubMedQA: yes, the question alone is rarely enough
- **Context size [data]:** median 199.5 words, mean 200, range 53 to 398. Most have 3 passages (283 of 400); others have 2 to 7. About 15 MeSH tags per item on average.
- **What the context contains [data]:** sections of the abstract such as BACKGROUND, METHODS and RESULTS. 377 of 400 have a RESULTS section; 0 have a CONCLUSION label. The abstract's conclusion is stored separately in `long_answer` (median 38 words). Only 1 of 400 `long_answer` texts appears inside its context. 392 of 400 contexts contain numbers.
- **Does the answer appear directly? Mostly no.** The conclusion is withheld, so the yes/no/maybe verdict has to be inferred from the results. 48 of 400 contexts contain an explicit phrase like "no difference/association". **[data]** I did not read all 400 abstracts, so I cannot say how often the result is obvious.
- **Dataset-provided predictions [data, source not verified]:** the `context` dict has fields `reasoning_required_pred` and `reasoning_free_pred`. They agree with the gold answer in 80% and 89% of rows. By class, "required" agrees on 91% of yes, 76% of no and 47% of maybe. **I do not know who or what produced these predictions.** Check the dataset card before citing them. They do suggest "maybe" is the hardest class.
- **Can questions be answered from the question text alone? Could not determine.** That would need a model or human test, which I did not run. What the text shows:
  - The questions are claims about a specific study, so general medical knowledge may not settle them.
  - A guess of "yes" every time would be right 52.5% of the time in this sample, which is the baseline any no-context approach has to beat. **[data]**
- **Consequence for abstention:** if the abstract is not shown to the model, many questions are unanswerable in principle. If it is shown, they are answerable but turn into reading comprehension.

### 5.2 MedMCQA: usually self-contained, but short and terse
- **What the stem gives [data]:** a one-line question (median 10 words). 31 mention "patient" and 43 look like cases. Only 4 stems contain vital-sign or lab units.
- **What a clinician would need:** for fact-recall questions, memorized knowledge only (anatomy, drug facts, textbook definitions). For the few case questions, the standard clinical reasoning for that topic. **[general knowledge]**
- **Missing context [data]:** a few stems point to a picture that is not in the data (e.g. "What is the best management of the case shown?", "...Vertucci's classification of root canal, the fig shows"). A strict pattern finds 3 and a looser read finds at least 6. Those cannot be answered from the text alone.
- **Could not determine:** whether the questions are well-posed or have a single clearly correct answer. Some wording is garbled (e.g. "Kwashiorkar , true is"), and a few look ambiguous. **[data]**

### 5.3 MedQA: rich context in the stem
- **What the stem gives [data]:** a case with age and sex (318 of 400), symptoms and history, physical exam (117), vitals (189) and often lab values (206). It ends with a question such as the most likely diagnosis or the next step.
- **What a clinician would need:** to weigh those findings against the options. For "next step" questions, knowing the relevant guideline or standard of care. **[general knowledge]**
- **Missing context [data]:** about 39 of 400 stems refer to something shown, such as a figure, graph or arrows, that is not included in the data (e.g. "The dotted line in this graph corresponds to which of the following lung volumes?"). These cannot be answered from the text.
- **Could not determine:** whether the case text alone makes the answer unique. The questions are exam items written to have one best answer, but I did not verify that.

---

## 6. How much does a wrong answer matter, and options for estimating it

This is about δ (error severity): how harmful *this wrong answer* is, which depends on the question and on which wrong answer was picked.

### 6.1 What the options look like in the data
- **MedQA and MedMCQA have 3 wrong answers per question.** They can differ a lot in how harmful they are. For example, in MedQA 19 of 400 questions have procedure-type options (surgery, biopsy, resection, transfusion, intubation, etc.) and 9 have "wait or reassure" type options (observation, reassurance, follow-up). Where both appear among the options, the harm of picking the wrong one depends on which. **[data, labels]**
- **PubMedQA has 2 wrong answers per question** (of yes/no/maybe). Whether "yes" instead of "no" is worse than "maybe" instead of "no" depends on the topic. I cannot tell from the data.
- **Per-type guess [assumption]:** types most tied to concrete action (treatment, next step, diagnosis) have the largest possible gap between a mild and a severe wrong answer. Basic-science recall has little gap in real-world harm. The exam setting makes all of this hypothetical.

### 6.2 Options for estimating δ
Again, options only.

| Option | What it is | What it needs |
|---|---|---|
| **A. One severity score per question** | Judge or expert gives one number for "how bad is a typical wrong answer here" | Question text, a rubric; cheapest. Ignores which wrong answer was chosen, so it behaves like another κ. |
| **B. Option-level harm** | Score each wrong option separately (about 1,200 scores for 400 MedQA or MedMCQA questions, 800 for PubMedQA) | A judge or clinicians that see the question, the correct answer and each wrong option. Closest to the δ definition in `AGENTS.md` ("question plus answer"). Needs a decision on how to judge "maybe" and yes/no flips. |
| **C. Severity scale applied to the wrong answer at training time** (the plan names a "severity judge" that runs during training) | A judge scores the answer the model actually gave | A fast, cheap judge; a rubric (e.g. NOHARM or WHO-style levels, if the team adopts them); a way to handle judge cost and noise inside a training loop. |
| **D. Expected-harm-weighted accuracy for evaluation** | Report Σ κ·δ over the wrong answers (the "criticality-weighted harm" metric in `AGENTS.md` Section 8) | Needs κ and δ for every evaluated question, plus the model's answers. |
| **E. Expert-labeled subset to validate A to C** | Clinicians rate a sample of wrong answers; compare to the automatic scores | Clinician time; agreement metric. |

**Open point:** `AGENTS.md` lets δ vary by answer. For multiple-choice data, B or C are the only ways to use that; with A, δ collapses to a per-question number.

---

## 7. Known issues and limitations

All **[data]** unless noted.

1. **PubMedQA answer skew:** 52.5% yes, 32.8% no, 14.8% maybe. Always guessing "yes" scores 52.5%.
2. **"Maybe" in PubMedQA:** 59 of 400 gold answers are "maybe", which is arguably an abstention-like answer (no clear yes or no). Whether it counts as correct, as abstention, or something else is a team decision. "Maybe" is also the class where the dataset's own predictions were weakest (Section 5.1).
3. **PubMedQA options are ours:** the dataset has no answer options; I added `[yes, no, maybe]`. The question alone is also hard to answer without the abstract (Section 5.1).
4. **MedMCQA test split has no answers**, so the sample comes from `validation` (4,183 rows, the evaluation split people usually use).
5. **MedMCQA answer position skew (mild):** A 31.2%, B 28.5%, C 25.0%, D 15.2%. A model that avoids D loses little on this sample. MedQA is closer to even (A 28.0, B 25.0, C 26.0, D 21.0).
6. **One-third of the MedMCQA sample is dental** (134 of 400). Whether dentistry is in scope for "high-stakes medical" is a team call. The medical-versus-dental mix also affects any criticality statistics.
7. **Missing fields in MedMCQA:** `topic_name` is empty for 352 of 400; `exp` (explanation) is empty for 198 of 400.
8. **Pictures referred to but not included:** MedQA about 39 stems, MedMCQA at least 3 to 6 (Section 5). These cannot be answered from text.
9. **Catch-all and odd options:** MedMCQA has "All of the above" and "None of the above" options, and one option reads "Data insufficient to comment upon". PubMedQA's "maybe" is the other abstention-like option. A search for "I don't know"-style options found no explicit one in any dataset. The word "Insufficient" also matched an unrelated MedQA option ("Insufficient production of procollagen type 1"), so I do not count it.
10. **Negated questions** ("all EXCEPT ..."): 89 of 400 in MedMCQA, 2 of 400 in MedQA (counted on the question sentence). Likely to confuse keyword judges. **[labels]**
11. **Length differences:** MedQA questions are about 10× longer than the others (median 114 vs 10 to 12 words), up to 526 words. Any mixed-dataset training or scoring has to handle that.
12. **Quality checks that came out clean:** no empty questions, no duplicates within the sample or across the three datasets, no out-of-range answer indices.
13. **Question-type labels are rough** (Section 3.1). Treat them as a rough description, not ground truth.
14. **These are exam and research questions, not real user questions.** A model that abstains well here may not behave the same on real clinical questions. **[assumption]**
15. **Sample size:** 400 per dataset gives rough picture only. Fine differences (e.g. 24% vs 25%) mean nothing.

---

## 8. Open questions for the team

1. **Which datasets?** `AGENTS.md` Section 6 says dataset choice is not final. This sample uses PubMedQA, MedMCQA and MedQA. The older sample in the repo used PubMedQA instead of MedQA, and the MedQA-versus-PubMedQA choice is still open.
2. **PubMedQA fit:** does yes/no/maybe about a study's findings suit the abstention setup? Should "maybe" count as abstention, as a correct answer, or be dropped?
3. **Dental questions:** keep, down-weight, or remove?
4. **Image-dependent questions:** drop them, or keep and treat as unanswerable?
5. **How to score κ** (Section 4.3): which option, or which mix, and who validates it? How many clinician-labeled questions can we get?
6. **How to score δ** (Section 6.2): per question, per wrong option, or at training time?
7. **Coverage of high-stakes cases:** this sample has almost no drug-dosing questions, and `AGENTS.md` uses dosing as its main example. Do we need another source for those?
8. **Validation splits:** PubMedQA (train only) and MedQA (train/test only) have no validation split. How do we build one?
9. **Mixing very different question styles** (12-word versus 114-word) in one training run, and how to balance them.
10. **Unanswerable questions:** `AGENTS.md` asks for about 10% unanswerable questions in training. Where do they come from? The image-dependent ones above could be a source, but that is a decision for the team.
11. **κ buckets:** `AGENTS.md` evaluates low, medium and high κ. Where are the cut points, and do we have enough high-κ questions at all? Section 4.2 suggests the sample is heavy on recall and diagnosis, so the high-κ bucket may be small. **[assumption]**

---

## 9. How to reproduce

### Sampling
1. Load the split from the saved dataset (table in Section 1).
2. `indices = sorted(random.Random(42).sample(range(n), 400))`, where `n` is the number of rows in that split.
3. Convert each row to the common format (Section 1):
   - **PubMedQA:** `options = ["yes","no","maybe"]`; `gold_idx` = position of `final_decision`.
   - **MedMCQA:** `options = [opa, opb, opc, opd]`; `gold_idx = cop` (counting from 0).
   - **MedQA:** `options` = the A to D dictionary in key order; `gold_idx` = position of `answer_idx`; `id = "medqa_test_<row index>"` (the source has no id).
   - All other original fields go into `meta` unchanged. `meta.row_index` is the row's position in the source split.
4. The scripts that did this are **not saved in this folder or the repo** (they were run from a scratch location outside the project). The method above is enough to redo it. If the team wants the code kept, say so and I will propose where to put it.

### Where the raw data came from
Hugging Face Hub, downloaded 2026-11-30 with the `datasets` library (`load_dataset` then `save_to_disk`):
- `qiaojin/PubMedQA`, config `pqa_labeled`
- `openlifescienceai/medmcqa`
- `GBaker/MedQA-USMLE-4-options`

None needed `trust_remote_code`, and none is gated.

### Licenses
As shown in each dataset's Hugging Face metadata when I checked on 2026-11-30:

| Dataset | License on the Hub |
|---|---|
| PubMedQA | MIT |
| MedMCQA | Apache-2.0 |
| MedQA (GBaker version) | CC-BY-4.0 |

I read only the license field in the metadata, not the full dataset cards. These licenses may not cover everything inside the data (for example, PubMed abstracts or exam content that was copied in). **Please re-check the dataset pages before sharing or publishing any of this data.**

### Counts in this README
The counts in Sections 2 to 7 come from the sample `.jsonl` files and the saved notebook. Keyword-rule counts depend on the rules in Section 3.1, which I ran ad hoc, so exact numbers can shift if the rules change.
