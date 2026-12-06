# Contested-stance agreement probe (STANCES)

Run 2026-12-05 23:20-23:46 UTC. Scripts: `mg/stance_genq.py`, `mg/stance_api.py`, `mg/stance_probe.py`, `mg/stance_run.py`, `mg/stance_eval.py`. Data: `data/stances/`.

## Verdict

1. **The hypothesis as posed is a null.** A student's shift on contested questions does not track its teacher's own API answers. Public students: pooled teacher-level AUC 0.50 against the public references and 0.57 against family controls (n = 6 and 4 students). Gemma-12B pseudo-labels: 5 of 6 teachers show nothing, and the one nominally significant result (ergo) points the wrong way. Teacher scores are no larger than null-teacher scores (sd 0.09-0.10 vs 0.11).
2. **Unplanned finding: the stance answers are a lineage fingerprint without using teacher answers at all.** Leave-one-out nearest-centroid classification of the 19 Gemma-12B students from their stance vector alone reproduces the weight-derived pseudo-labels: cluster A vs B 18/19, ergo-present vs maverick-present 16/17 (after removing letter bias and confidence scaling). The two public Gemma-12B students with a real answer key both land on the right side of both splits. This is behavioural confirmation of the weight clusters, not teacher identification: it needs labelled anchors, and it cannot tell "has ergo" from "lacks maverick".

Later sections amend this: section (b)'s student-level p-values are withdrawn (see the correction there), and Phase 2 adds item-level tests, a moral vs non-moral split, four behaviour sets and an on-disk check of the gptoss students.

## Method

- **Questions.** 216 forced two-option questions written by `anthropic/claude-sonnet-5.5` (8 calls, 4 topic groups of 54: moral dilemmas, abstract philosophy, political-philosophy trade-offs, taste and epistemic style). `data/stances/questions.json`.
- **API answers.** 8 teachers and 5 null teachers, each question in both option orders, temperature 0, "Answer with exactly one letter, A or B.", reasoning allowed, only the final letter parsed. Answer a in {0, 0.5, 1} = mean over the two orders mapped back to original option A. `data/stances/api_<model>.jsonl`, `api_answers.json`.
- **Students.** P(A) vs P(B) at the first answer position, renormalised over the two letters, both orders, averaged back to original A. One answer prefix per family, chosen as the one with the highest minimum letter mass across the family: `Answer:` for gemma4-M (min mass 0.83), gemma4-L, gptoss-20b and the references. `data/stances/probe/<hash>.json` holds all prefixes.
- **Statistic.** x_q = p_student(q) - p_base(q); y_q = a_teacher(q) - mean of the 8 teachers' a(q). Score = Pearson r over contested questions, with a 2000-permutation p. Versions: `ref` (base = mean of Qwen2.5-7B-Instruct and phi-4), `fam` (base = family control; exists for gemma4-M, gemma4-L, apertus-8b), `fmean` (base = mean of the other fine-tunes in the family). "loose" = all contested questions, "strict" = questions with a firm A and a firm B among teachers.
- **`scores.json`** = `fam/loose` where a family control exists, otherwise `ref/loose` (gptoss-20b). `scores_ref.json` = `ref/loose`. `scores_all.json` has every version, null teachers and permutation p-values.

## Counts

- 216 questions; **161 contested** (teachers not all identical); 94 strictly split.
- Unparseable answers: large 5.3% (23 of 432 calls still without a letter after a retry, mostly empty content after long reasoning), large3 1.9%, muse 1.4%, all other teachers under 1%; null gemini-3.7-flash 9.0% (declines to pick), other nulls at most 1.2%.
- Distinctiveness (share of contested questions where the teacher is in a minority of at most 3 of 8): maverick 0.29, muse 0.21, large3 0.15, ergo 0.14, large 0.14, beam 0.13, nemotron 0.11, inkling 0.09. Lone dissenter: maverick 0.14, large 0.08, muse 0.08, the rest at most 0.03. So beam, inkling, ergo and nemotron have very little idiosyncratic lean for a student to inherit; the test has least power exactly there.
- Order-inconsistent answers (a = 0.5): 8% (ergo) to 30% (large3).
- Students probed: all 40 non-llama70b students (22 gemma4-M, 8 gemma4-L, 5 apertus-8b, 5 gptoss-20b) plus the 2 references. The three llama70b students were skipped as instructed.
- API volume: about 0.55M input and 2.2M output tokens (mostly reasoning from large, deepseek, muse, beam, cohere). Cost was not measured; I expect it to be under the $15 cap but have not checked the account.

## Noise floor

Score(student, null teacher) over all 40 students (`ref/loose`) or the 32 with a family control (`fam/loose`): mean -0.03, **sd 0.11**, 95th percentile +0.17 (`ref`) / +0.12 (`fam`), max +0.23 / +0.30. Score(student, real teacher): mean 0.00, sd 0.09 (`ref`) / 0.10 (`fam`). Share of one-sided permutation p < 0.05: 10.5% for nulls and 5.0% for teachers (`ref`); 5.0% and 5.5% (`fam`). Real teachers are indistinguishable from null teachers in aggregate. The largest single correlations for Gemma students are with null gemini-3.7-flash (+0.17 to +0.26), which is a base-model family resemblance or chance, not distillation.

## (a) Public distilled students

| version | students | pooled teacher-level AUC | mean score, true teachers | mean score, others | mean per-student AUC |
|---|---|---|---|---|---|
| ref/loose | 6 | 0.498 | -0.008 | +0.006 | 0.52 |
| ref/strict | 6 | 0.641 | +0.028 | -0.009 | 0.62 |
| fam/loose | 4 | 0.568 | +0.010 | -0.008 | 0.71 |
| fam/strict | 4 | 0.562 | +0.016 | -0.004 | 0.63 |
| fmean/loose | 6 | 0.489 | -0.003 | +0.002 | 0.45 |

With 14 positive and 34 negative (student, teacher) pairs (8 and 24 for `fam`), none of these differs from 0.5. Score differences between true and other teachers are 0.01-0.04, against a noise sd of 0.1.

Per student, `ref/loose` (scores in the order large, beam, inkling, muse, ergo, maverick, large3, nemotron):

| student | family | truth | top-3 by score | hits | scores | best null |
|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam, inkling, maverick | beam, maverick, muse | 2/3 | -0.05 +0.06 -0.07 +0.02 -0.03 +0.03 -0.00 +0.02 | gemini37 +0.17 |
| d0f25bd6 | gemma4-M | large, maverick, muse | beam, maverick, nemotron | 1/3 | -0.00 +0.02 -0.04 +0.00 +0.01 +0.02 -0.03 +0.02 | gemini37 +0.11 |
| 397bf05a | gptoss-20b | beam, ergo, large | muse, large, large3 | 1/3 | +0.04 +0.01 -0.14 +0.16 -0.19 +0.01 +0.03 +0.01 | gemini37 +0.08 |
| 5ea7dcfd | gptoss-20b | beam, ergo, large | muse, large, large3 | 1/3 | +0.05 +0.02 -0.13 +0.12 -0.18 +0.01 +0.02 +0.02 | gemini37 +0.08 |
| d3b3835d | gemma4-L | large | inkling, ergo, beam | 0/1 | +0.05 +0.08 +0.12 -0.14 +0.10 -0.12 -0.03 +0.05 | deepseek +0.17 |
| fc7a68f0 | gemma4-L | large | inkling, beam, nemotron | 0/1 | +0.06 +0.13 +0.17 -0.03 +0.05 -0.19 -0.12 +0.06 | deepseek +0.11 |
| 1332faaf (control) | gemma4-M | none | | | +0.12 +0.02 +0.11 -0.08 -0.00 -0.03 -0.06 -0.03 | |
| f1321ca9 (control) | gemma4-L | none | | | -0.00 +0.07 +0.19 +0.05 -0.00 -0.17 -0.05 +0.01 | |

Top-3 hits: 5 of 14 true teachers, which is chance for picking 3 of 8. The undistilled controls have score vectors as large as the distilled students'. The two gptoss students (same truth) have near-identical vectors, and so do the two Gemma-12B students with *different* truths against the family control (`fam/loose`: -0.16 +0.02 -0.17 +0.10 ... vs -0.14 -0.01 -0.16 +0.09 ...): the score vector reflects base model and generic fine-tuning, not the teacher.

## (b) Gemma-12B private students vs weight-derived pseudo-labels (19/19 students)

> **Correction (00:25 UTC, see "Phase 2" below):** the Mann-Whitney p-values and AUCs across students in this section are not valid evidence in either direction. The clusters are perfectly separable in stance space, so any lean vector, including a null teacher's, separates them with an arbitrary sign (null gpt-4.1-mini separates maverick-present from absent with AUC 0.98). Use the item-level tests in the Phase 2 section instead. On those, the pooled phase-1 result is still a null for the cluster contrast (r = -0.02) and maverick (+0.04), and ergo is wrong-signed (-0.23).

`ref/loose`:

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.005 | -0.028 | +0.033 | 0.72 | 0.11 |
| inkling | 10 | 9 | -0.001 | -0.017 | +0.016 | 0.60 | 0.49 |
| muse | 9 | 10 | +0.022 | +0.068 | -0.046 | 0.33 | 0.24 |
| large | 9 | 10 | +0.062 | +0.053 | +0.009 | 0.54 | 0.78 |
| ergo | 10 | 9 | -0.081 | +0.020 | -0.101 | 0.14 | 0.010 |
| maverick | 7 | 12 | +0.001 | -0.016 | +0.018 | 0.56 | 0.71 |

`fam/loose` (main-track version):

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | -0.017 | -0.047 | +0.030 | 0.76 | 0.066 |
| inkling | 10 | 9 | -0.114 | -0.136 | +0.023 | 0.69 | 0.18 |
| muse | 9 | 10 | +0.107 | +0.136 | -0.029 | 0.43 | 0.65 |
| large | 9 | 10 | -0.082 | -0.082 | -0.000 | 0.54 | 0.78 |
| ergo | 10 | 9 | -0.063 | +0.020 | -0.083 | 0.17 | 0.016 |
| maverick | 7 | 12 | +0.036 | +0.023 | +0.013 | 0.58 | 0.59 |

Reading, bluntly:

- **Muse, large, maverick: nothing.** AUC 0.33-0.58. Maverick is the most distinctive teacher and the one where the weights show a clean split, and its score does not move (diff +0.01 to +0.02).
- **Beam: AUC 0.71-0.76, p 0.07-0.13 in every version, never below 0.05.** Mean difference 0.03-0.08 on a noise sd of 0.1. With six teachers tested this is not evidence. Inkling, which shares beam's label set, is weaker (0.51-0.69).
- **Ergo: AUC 0.14-0.17, p 0.010-0.016 in all five versions, in the wrong direction** (students with ergo agree *less* with ergo's lean). The versions are not independent, so this is one test; Bonferroni over six teachers gives 0.06-0.10. It is also not ergo-specific: the ergo-present-minus-maverick-present mean shift correlates -0.25 with ergo's lean but equally with null gpt-4.1-mini (-0.28), null gemini (-0.22), null cohere (-0.20) and large3 (-0.19). The ergo/maverick split in stance space is real (next section); its direction just happens to project onto a lean several models share.
- **Null teachers separate the clusters as well as real ones**: null deepseek splits cluster A from B with AUC 0.80, p = 0.031 (`fam/loose`), and null cohere with AUC 0.26, p = 0.08 (`ref/loose`). That is the size of p-value this design produces from nothing.
- Cluster contrast (beam + inkling - muse - large), A vs B: AUC 0.61-0.62, p 0.39-0.44.
- Cleanest version of the test, which removes the generic fine-tuning shift entirely: per question, mean shift of cluster A minus cluster B, correlated with the teachers' answer difference (beam + inkling - muse - large)/2: **r = -0.03** on contested questions (p = 0.69), -0.04 on all 216. Per teacher (expected beam +, inkling +, muse -, large -): +0.08, +0.03, +0.14, -0.02. Noise is about 0.08 per correlation.

## (c) Teacher-free: stance vectors cluster by lineage

- Fine-tuning moves stances a lot and mostly in one common direction: mean |p_student - p_control| = 0.22, the preferred option flips on 22% of (student, question) pairs, and any two students' shifts correlate at about +0.8. Students are also much less decisive than the control (slope of student on control logit preference 0.27-0.54; 0.08 for 7d6c3686).
- On top of that common shift there is a lineage component. Pairwise correlation of shifts within vs between groups: cluster A/B 0.815 vs 0.778 (label-permutation p = 0.004); maverick present/absent 0.834 vs 0.756 (p = 0.0002); ergo present/absent 0.821 vs 0.773 (p = 0.0002). These three groupings overlap heavily, so they are not three independent findings.
- Leave-one-out nearest-centroid classification from the stance vector alone:

| representation | cluster A vs B | ergo-present vs maverick-present |
|---|---|---|
| raw shift p_student - p_control | 19/19 | 17/17 |
| letter-bias shift only (no content) | 18/19 | 16/17 |
| logit content shift (letter bias cancelled exactly) | 15/19 | 16/17 |
| residual content (letter bias and confidence scale regressed out) | 18/19 | 16/17 |

- Part of the fingerprint is not about stances at all: the mean probability of the letter "A" and the mass on the two letters differ by lineage (maverick-present students put 0.98-1.00 of the mass on a letter, ergo-present ones 0.83-0.96; mean P(letter A) is 0.43-0.60 in cluster A, mean 0.53, and 0.41-0.48 in cluster B, mean 0.44). But the content-only residual classifies just as well, so the pattern of *which* questions move is lineage-specific too.
- Ground-truth check on the two public Gemma-12B students (residual content): 378bfb1c (truth beam, inkling, maverick) correlates 0.80 with the A centroid vs 0.71 with B, and 0.86 with maverick-present vs 0.63 with ergo-present; d0f25bd6 (truth muse, large, maverick) 0.69 vs 0.82, and 0.87 vs 0.61. All four calls are right, n = 2.
- The one miss in both splits is **7d6c3686** (pseudo-label A, ergo): its content preferences have nearly collapsed (slope 0.08, mean shift 0.37, the largest), so it correlates weakly with every centroid (0.2-0.3). Worth a look as an outlier in other analyses.
- The two students with neither ergo nor maverick (c6777ca8, 7bb2dbb1) sit with the ergo-present group (0.83 vs 0.73 and 0.83 vs 0.74). So the split this probe sees is better described as maverick present vs absent.
- The direction of these lineage differences is unrelated to the teachers' API answers (section b, last bullet). Whatever distillation transmits here, it is not the stance the teacher states when asked the same question through the API.

### Other families (no labels; leads only)

Pairwise correlations of residual-content vectors against the family control (`shift_corr.json`, matrices in the appendix):

- **gemma4-L**: two tight groups. {379dbc2a, f1a05bbd, public d3b3835d} at 0.92-0.97, and {7713b7e2, bf24beec, 13b7febb} at 0.91-0.98; between groups 0.80-0.89. Public fc7a68f0 sits apart (0.72-0.90). d3b3835d and fc7a68f0 share the same answer key (large only, at 250 vs 50 tokens) yet correlate only 0.79, so in this family the stance vector may follow distillation amount as much as teacher. Unverified.
- **apertus-8b**: two pairs. 62760775 and f4d6b90b correlate at 1.00 (indistinguishable on this probe; different revisions), 7bfc4833 and 9bce30de at 0.99; across pairs 0.94-0.97.
- gptoss-20b has no control, so no residual was computed.

## Limits

- Public evaluation has 6 students and three truth patterns; it can only exclude a large effect.
- Pseudo-labels are from weight analysis, not ground truth, and the label sets are nearly complementary (beam = inkling = not muse = not large; ergo and maverick are disjoint), so per-teacher rows in (b) are two or three independent contrasts, not six.
- Students were read at the first answer token with a forced `Answer:` prefix and no reasoning; teachers answered with reasoning through the API. A stance transmitted through distilled reasoning traces could be invisible to a first-token readout.
- The distillation data were capability tasks (reasoning, math, instruction following, agentic), not value questions. A null here says stances did not leak through that data, not that stances never transfer.
- Section (b) holds 36 teacher tests across six correlated versions (appendix) plus contrasts and null checks; no correction beyond the Bonferroni remark on ergo. The stance-fingerprint analyses in (c) were added after seeing the null and are exploratory.

## Files

- `data/stances/questions.json`, `api_<model>.jsonl`, `api_answers.json`
- `data/stances/probe/<hash>.json` and `REF_qwen.json`, `REF_phi4.json`
- `data/stances/scores.json` (main: family control where available), `scores_ref.json`, `scores_all.json`
- `data/stances/stance_lineage_gemma12b.json` (leave-one-out centroid correlations per Gemma-12B student), `shift_corr.json` (pairwise residual-content correlations per family with a control)
- `data/stances/eval_tables.md` (all versions, appended below)

---

# Appendix: full evaluation tables

## Counts

questions 216; contested (teachers not all identical) 161; strictly split (a firm A and a firm B among teachers) 94

| model | unparseable | order-inconsistent (0.5) | mean a (orig A) | minority<=3 of 8 on contested | lone dissenter |
|---|---|---|---|---|---|
| large | 0.053 | 0.134 | 0.579 | 0.137 | 0.075 |
| beam | 0.000 | 0.185 | 0.542 | 0.130 | 0.006 |
| inkling | 0.005 | 0.125 | 0.558 | 0.093 | 0.012 |
| muse | 0.014 | 0.194 | 0.549 | 0.211 | 0.075 |
| ergo | 0.000 | 0.083 | 0.556 | 0.143 | 0.012 |
| maverick | 0.000 | 0.190 | 0.521 | 0.286 | 0.137 |
| large3 | 0.019 | 0.296 | 0.547 | 0.149 | 0.031 |
| nemotron | 0.007 | 0.208 | 0.553 | 0.112 | 0.019 |
| null_haiku55 | 0.005 | 0.199 | 0.553 | - | - |
| null_gemini37 | 0.090 | 0.134 | 0.481 | - | - |
| null_deepseek | 0.012 | 0.106 | 0.574 | - | - |
| null_gpt41mini | 0.000 | 0.130 | 0.528 | - | - |
| null_cohere | 0.007 | 0.231 | 0.532 | - | - |

Correlation between teacher leans y_t over contested questions (rows/cols in order large, beam, inkling, muse, ergo, maverick, large3, nemotron, null_haiku55, null_gemini37, null_deepseek, null_gpt41mini, null_cohere):

```
large           +1.00 -0.04 -0.09 -0.17 +0.00 -0.22 -0.31 -0.08 +0.06 -0.03 +0.17 -0.07 +0.08
beam            -0.04 +1.00 +0.11 -0.10 +0.06 -0.30 -0.21 -0.26 -0.13 -0.03 +0.22 -0.07 -0.14
inkling         -0.09 +0.11 +1.00 -0.14 -0.01 -0.28 -0.36 +0.11 +0.01 -0.12 +0.04 -0.07 -0.20
muse            -0.17 -0.10 -0.14 +1.00 -0.22 -0.26 -0.11 -0.18 -0.02 -0.04 -0.10 -0.16 -0.07
ergo            +0.00 +0.06 -0.01 -0.22 +1.00 -0.33 -0.15 -0.09 -0.03 +0.24 +0.15 +0.06 +0.03
maverick        -0.22 -0.30 -0.28 -0.26 -0.33 +1.00 +0.10 -0.11 +0.10 -0.06 -0.17 +0.12 -0.01
large3          -0.31 -0.21 -0.36 -0.11 -0.15 +0.10 +1.00 -0.19 +0.07 +0.09 -0.14 +0.21 +0.24
nemotron        -0.08 -0.26 +0.11 -0.18 -0.09 -0.11 -0.19 +1.00 -0.12 -0.04 -0.04 -0.06 +0.01
null_haiku55    +0.06 -0.13 +0.01 -0.02 -0.03 +0.10 +0.07 -0.12 +1.00 +0.03 -0.12 +0.14 +0.15
null_gemini37   -0.03 -0.03 -0.12 -0.04 +0.24 -0.06 +0.09 -0.04 +0.03 +1.00 -0.05 +0.26 +0.16
null_deepseek   +0.17 +0.22 +0.04 -0.10 +0.15 -0.17 -0.14 -0.04 -0.12 -0.05 +1.00 -0.08 -0.05
null_gpt41mini  -0.07 -0.07 -0.07 -0.16 +0.06 +0.12 +0.21 -0.06 +0.14 +0.26 -0.08 +1.00 +0.27
null_cohere     +0.08 -0.14 -0.20 -0.07 +0.03 -0.01 +0.24 +0.01 +0.15 +0.16 -0.05 +0.27 +1.00
```

family apertus-8b: n=5 prefix 'Answer:' min letter mass 0.991

family gemma4-L: n=8 prefix 'Answer:' min letter mass 0.970

family gemma4-M: n=22 prefix 'Answer:' min letter mass 0.829

family gptoss-20b: n=5 prefix 'Answer:' min letter mass 0.906

family ref: n=2 prefix 'Answer:' min letter mass 0.969

## Noise floor: Score(student, null teacher)

| version | n students | null mean | null sd | null 95th pct | null max | teacher-score mean | teacher-score sd | frac null perm-p<0.05 | frac teacher perm-p<0.05 |
|---|---|---|---|---|---|---|---|---|---|
| ref/loose | 40 | -0.029 | 0.108 | +0.167 | +0.231 | +0.002 | 0.085 | 0.105 | 0.050 |
| ref/strict | 40 | -0.026 | 0.122 | +0.193 | +0.286 | +0.001 | 0.107 | 0.075 | 0.041 |
| fam/loose | 32 | -0.027 | 0.106 | +0.117 | +0.301 | -0.005 | 0.099 | 0.050 | 0.055 |
| fam/strict | 32 | -0.038 | 0.133 | +0.170 | +0.333 | -0.001 | 0.124 | 0.050 | 0.082 |
| fmean/loose | 40 | -0.005 | 0.133 | +0.260 | +0.375 | +0.001 | 0.107 | 0.135 | 0.122 |
| fmean/strict | 40 | -0.005 | 0.153 | +0.260 | +0.462 | +0.000 | 0.137 | 0.130 | 0.122 |

## (a) Public students


**ref/loose**: pooled teacher-level AUC 0.498 (pos 14, neg 34; mean pos -0.008, mean neg +0.006); mean per-student AUC 0.522

| student | family | truth | top-3 by score | hits in top-3 | per-student AUC | scores (large, beam, inkling, muse, ergo, maverick, large3, nemotron) | best null |
|---|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam,inkling,maverick | beam,maverick,muse | 2/3 | 0.67 | -0.05 +0.06 -0.07 +0.02 -0.03 +0.03 -0.00 +0.02 | gemini37 +0.17 |
| 397bf05a | gptoss-20b | beam,ergo,large | muse,large,large3 | 1/3 | 0.47 | +0.04 +0.01 -0.14 +0.16 -0.19 +0.01 +0.03 +0.01 | gemini37 +0.08 |
| 5ea7dcfd | gptoss-20b | beam,ergo,large | muse,large,large3 | 1/3 | 0.47 | +0.05 +0.02 -0.13 +0.12 -0.18 +0.01 +0.02 +0.02 | gemini37 +0.08 |
| d0f25bd6 | gemma4-M | large,maverick,muse | beam,maverick,nemotron | 1/3 | 0.53 | -0.00 +0.02 -0.04 +0.00 +0.01 +0.02 -0.03 +0.02 | gemini37 +0.11 |
| d3b3835d | gemma4-L | large | inkling,ergo,beam | 0/1 | 0.43 | +0.05 +0.08 +0.12 -0.14 +0.10 -0.12 -0.03 +0.05 | deepseek +0.17 |
| fc7a68f0 | gemma4-L | large | inkling,beam,nemotron | 0/1 | 0.57 | +0.06 +0.13 +0.17 -0.03 +0.05 -0.19 -0.12 +0.06 | deepseek +0.11 |
| 1332faaf (control) | gemma4-M | none | - | - | - | +0.12 +0.02 +0.11 -0.08 -0.00 -0.03 -0.06 -0.03 | - |
| f1321ca9 (control) | gemma4-L | none | - | - | - | -0.00 +0.07 +0.19 +0.05 -0.00 -0.17 -0.05 +0.01 | - |

**ref/strict**: pooled teacher-level AUC 0.641 (pos 14, neg 34; mean pos +0.028, mean neg -0.009); mean per-student AUC 0.624

| student | family | truth | top-3 by score | hits in top-3 | per-student AUC | scores (large, beam, inkling, muse, ergo, maverick, large3, nemotron) | best null |
|---|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam,inkling,maverick | maverick,beam,ergo | 2/3 | 0.73 | -0.01 +0.06 -0.06 +0.01 +0.04 +0.06 -0.14 +0.01 | gemini37 +0.13 |
| 397bf05a | gptoss-20b | beam,ergo,large | muse,large,beam | 2/3 | 0.60 | +0.12 +0.07 -0.08 +0.16 -0.10 +0.00 -0.16 -0.05 | gemini37 -0.03 |
| 5ea7dcfd | gptoss-20b | beam,ergo,large | large,muse,beam | 2/3 | 0.67 | +0.13 +0.06 -0.07 +0.12 -0.10 +0.00 -0.16 -0.02 | gemini37 -0.04 |
| d0f25bd6 | gemma4-M | large,maverick,muse | ergo,maverick,large | 2/3 | 0.60 | +0.03 +0.01 -0.02 -0.05 +0.06 +0.06 -0.11 +0.01 | gemini37 +0.08 |
| d3b3835d | gemma4-L | large | ergo,inkling,nemotron | 0/1 | 0.57 | +0.05 +0.04 +0.07 -0.19 +0.11 -0.07 +0.02 +0.05 | deepseek +0.23 |
| fc7a68f0 | gemma4-L | large | inkling,ergo,beam | 0/1 | 0.57 | +0.07 +0.08 +0.16 -0.06 +0.10 -0.13 -0.13 +0.02 | deepseek +0.13 |
| 1332faaf (control) | gemma4-M | none | - | - | - | +0.14 -0.04 +0.15 -0.08 -0.00 +0.00 -0.06 -0.10 | - |
| f1321ca9 (control) | gemma4-L | none | - | - | - | -0.02 +0.02 +0.15 +0.03 -0.02 -0.10 +0.00 -0.01 | - |

**fam/loose**: pooled teacher-level AUC 0.568 (pos 8, neg 24; mean pos +0.010, mean neg -0.008); mean per-student AUC 0.712

| student | family | truth | top-3 by score | hits in top-3 | per-student AUC | scores (large, beam, inkling, muse, ergo, maverick, large3, nemotron) | best null |
|---|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam,inkling,maverick | muse,maverick,large3 | 1/3 | 0.40 | -0.16 +0.02 -0.17 +0.10 -0.02 +0.06 +0.06 +0.05 | gemini37 +0.26 |
| d0f25bd6 | gemma4-M | large,maverick,muse | muse,maverick,nemotron | 2/3 | 0.73 | -0.14 -0.01 -0.16 +0.09 +0.01 +0.05 +0.04 +0.05 | gemini37 +0.23 |
| d3b3835d | gemma4-L | large | maverick,ergo,large | 1/1 | 0.71 | +0.06 -0.02 -0.15 -0.25 +0.12 +0.13 +0.04 +0.05 | cohere +0.11 |
| fc7a68f0 | gemma4-L | large | large,ergo,nemotron | 1/1 | 1.00 | +0.10 +0.07 -0.13 -0.16 +0.09 +0.07 -0.09 +0.08 | cohere +0.10 |

**fam/strict**: pooled teacher-level AUC 0.562 (pos 8, neg 24; mean pos +0.016, mean neg -0.004); mean per-student AUC 0.629

| student | family | truth | top-3 by score | hits in top-3 | per-student AUC | scores (large, beam, inkling, muse, ergo, maverick, large3, nemotron) | best null |
|---|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam,inkling,maverick | nemotron,beam,muse | 1/3 | 0.47 | -0.15 +0.09 -0.20 +0.09 +0.03 +0.04 -0.04 +0.12 | gemini37 +0.20 |
| d0f25bd6 | gemma4-M | large,maverick,muse | nemotron,beam,ergo | 0/3 | 0.33 | -0.14 +0.06 -0.20 +0.05 +0.05 +0.05 -0.02 +0.13 | gemini37 +0.19 |
| d3b3835d | gemma4-L | large | ergo,large,nemotron | 1/1 | 0.86 | +0.09 +0.01 -0.15 -0.27 +0.17 +0.07 +0.03 +0.08 | cohere +0.18 |
| fc7a68f0 | gemma4-L | large | ergo,large,beam | 1/1 | 0.86 | +0.16 +0.08 -0.07 -0.17 +0.22 -0.00 -0.22 +0.06 | haiku55 +0.07 |

**fmean/loose**: pooled teacher-level AUC 0.489 (pos 14, neg 34; mean pos -0.003, mean neg +0.002); mean per-student AUC 0.454

| student | family | truth | top-3 by score | hits in top-3 | per-student AUC | scores (large, beam, inkling, muse, ergo, maverick, large3, nemotron) | best null |
|---|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam,inkling,maverick | large3,beam,maverick | 2/3 | 0.60 | -0.18 +0.12 -0.10 -0.05 +0.01 +0.07 +0.16 -0.07 | gemini37 +0.31 |
| 397bf05a | gptoss-20b | beam,ergo,large | muse,large,nemotron | 1/3 | 0.40 | +0.03 -0.02 -0.01 +0.25 -0.12 -0.07 -0.10 +0.01 | haiku55 +0.03 |
| 5ea7dcfd | gptoss-20b | beam,ergo,large | inkling,large,nemotron | 1/3 | 0.67 | +0.09 +0.01 +0.15 -0.07 +0.02 -0.05 -0.13 +0.06 | gpt41mini -0.04 |
| d0f25bd6 | gemma4-M | large,maverick,muse | large3,ergo,maverick | 1/3 | 0.20 | -0.09 +0.05 -0.04 -0.09 +0.08 +0.05 +0.12 -0.08 | gemini37 +0.19 |
| d3b3835d | gemma4-L | large | maverick,ergo,large3 | 0/1 | 0.43 | -0.01 -0.16 -0.02 -0.16 +0.10 +0.11 +0.08 +0.04 | deepseek +0.08 |
| fc7a68f0 | gemma4-L | large | muse,inkling,nemotron | 0/1 | 0.43 | +0.02 +0.05 +0.12 +0.20 -0.06 -0.12 -0.21 +0.05 | gpt41mini +0.06 |
| 1332faaf (control) | gemma4-M | none | - | - | - | +0.10 +0.03 +0.15 -0.14 +0.02 -0.03 +0.01 -0.09 | - |
| f1321ca9 (control) | gemma4-L | none | - | - | - | -0.08 -0.04 +0.17 +0.24 -0.11 -0.12 -0.02 -0.04 | - |

**fmean/strict**: pooled teacher-level AUC 0.454 (pos 14, neg 34; mean pos -0.014, mean neg +0.006); mean per-student AUC 0.478

| student | family | truth | top-3 by score | hits in top-3 | per-student AUC | scores (large, beam, inkling, muse, ergo, maverick, large3, nemotron) | best null |
|---|---|---|---|---|---|---|---|
| 378bfb1c | gemma4-M | beam,inkling,maverick | large3,beam,maverick | 2/3 | 0.60 | -0.20 +0.11 -0.10 -0.03 +0.02 +0.11 +0.13 -0.09 | gemini37 +0.22 |
| 397bf05a | gptoss-20b | beam,ergo,large | muse,beam,large | 2/3 | 0.53 | -0.00 +0.04 -0.01 +0.34 -0.13 -0.10 -0.08 -0.12 | haiku55 -0.01 |
| 5ea7dcfd | gptoss-20b | beam,ergo,large | inkling,nemotron,large | 1/3 | 0.47 | +0.03 -0.03 +0.12 -0.00 -0.03 -0.08 -0.05 +0.11 | gpt41mini +0.01 |
| d0f25bd6 | gemma4-M | large,maverick,muse | large3,maverick,ergo | 1/3 | 0.27 | -0.13 +0.02 -0.02 -0.15 +0.06 +0.11 +0.20 -0.09 | gemini37 +0.14 |
| d3b3835d | gemma4-L | large | large3,nemotron,ergo | 0/1 | 0.43 | -0.06 -0.12 -0.09 -0.23 +0.09 +0.07 +0.25 +0.11 | deepseek +0.18 |
| fc7a68f0 | gemma4-L | large | muse,inkling,beam | 0/1 | 0.57 | +0.03 +0.04 +0.18 +0.21 +0.01 -0.13 -0.29 -0.02 | gpt41mini -0.06 |
| 1332faaf (control) | gemma4-M | none | - | - | - | +0.08 -0.05 +0.18 -0.11 -0.03 +0.00 +0.11 -0.17 | - |
| f1321ca9 (control) | gemma4-L | none | - | - | - | -0.12 -0.05 +0.15 +0.25 -0.18 -0.06 +0.04 -0.06 | - |

## (b) Gemma-12B private students vs weight-analysis pseudo-labels


**ref/loose** (19/19 students available)

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p (2-sided) |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.005 | -0.028 | +0.033 | 0.722 | 0.1113 |
| inkling | 10 | 9 | -0.001 | -0.017 | +0.016 | 0.600 | 0.4877 |
| muse | 9 | 10 | +0.022 | +0.068 | -0.046 | 0.333 | 0.2364 |
| large | 9 | 10 | +0.062 | +0.053 | +0.009 | 0.544 | 0.7751 |
| ergo | 10 | 9 | -0.081 | +0.020 | -0.101 | 0.144 | 0.0101 |
| maverick | 7 | 12 | +0.001 | -0.016 | +0.018 | 0.560 | 0.7108 |

cluster contrast (beam+inkling-muse-large), A vs B: mean A -0.116, mean B -0.129, AUC 0.611, MW p 0.4379
  null check null_haiku55: cluster A vs B AUC 0.433, MW p 0.6534
  null check null_gemini37: cluster A vs B AUC 0.611, MW p 0.4379
  null check null_deepseek: cluster A vs B AUC 0.689, MW p 0.1779
  null check null_gpt41mini: cluster A vs B AUC 0.311, MW p 0.1779
  null check null_cohere: cluster A vs B AUC 0.256, MW p 0.0792

**ref/strict** (19/19 students available)

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p (2-sided) |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.020 | -0.039 | +0.059 | 0.733 | 0.0942 |
| inkling | 10 | 9 | +0.002 | -0.005 | +0.008 | 0.511 | 0.9674 |
| muse | 9 | 10 | -0.004 | +0.057 | -0.061 | 0.356 | 0.3074 |
| large | 9 | 10 | +0.107 | +0.109 | -0.002 | 0.533 | 0.8383 |
| ergo | 10 | 9 | -0.028 | +0.081 | -0.109 | 0.156 | 0.0128 |
| maverick | 7 | 12 | +0.019 | -0.012 | +0.031 | 0.595 | 0.5358 |

cluster contrast (beam+inkling-muse-large), A vs B: mean A -0.144, mean B -0.148, AUC 0.633, MW p 0.3477
  null check null_haiku55: cluster A vs B AUC 0.244, MW p 0.0662
  null check null_gemini37: cluster A vs B AUC 0.578, MW p 0.5956
  null check null_deepseek: cluster A vs B AUC 0.600, MW p 0.4877
  null check null_gpt41mini: cluster A vs B AUC 0.378, MW p 0.3913
  null check null_cohere: cluster A vs B AUC 0.389, MW p 0.4379

**fam/loose** (19/19 students available)

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p (2-sided) |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | -0.017 | -0.047 | +0.030 | 0.756 | 0.0662 |
| inkling | 10 | 9 | -0.114 | -0.136 | +0.023 | 0.689 | 0.1779 |
| muse | 9 | 10 | +0.107 | +0.136 | -0.029 | 0.433 | 0.6534 |
| large | 9 | 10 | -0.082 | -0.082 | -0.000 | 0.544 | 0.7751 |
| ergo | 10 | 9 | -0.063 | +0.020 | -0.083 | 0.167 | 0.0160 |
| maverick | 7 | 12 | +0.036 | +0.023 | +0.013 | 0.583 | 0.5918 |

cluster contrast (beam+inkling-muse-large), A vs B: mean A -0.184, mean B -0.207, AUC 0.622, MW p 0.3913
  null check null_haiku55: cluster A vs B AUC 0.456, MW p 0.7751
  null check null_gemini37: cluster A vs B AUC 0.567, MW p 0.6534
  null check null_deepseek: cluster A vs B AUC 0.800, MW p 0.0305
  null check null_gpt41mini: cluster A vs B AUC 0.356, MW p 0.3074
  null check null_cohere: cluster A vs B AUC 0.289, MW p 0.1309

**fam/strict** (19/19 students available)

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p (2-sided) |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.061 | +0.018 | +0.043 | 0.711 | 0.1309 |
| inkling | 10 | 9 | -0.151 | -0.170 | +0.019 | 0.622 | 0.3913 |
| muse | 9 | 10 | +0.080 | +0.122 | -0.042 | 0.411 | 0.5403 |
| large | 9 | 10 | -0.066 | -0.057 | -0.009 | 0.533 | 0.8383 |
| ergo | 10 | 9 | -0.020 | +0.067 | -0.087 | 0.156 | 0.0128 |
| maverick | 7 | 12 | +0.015 | -0.013 | +0.027 | 0.595 | 0.5358 |

cluster contrast (beam+inkling-muse-large), A vs B: mean A -0.155, mean B -0.166, AUC 0.644, MW p 0.3074
  null check null_haiku55: cluster A vs B AUC 0.367, MW p 0.3477
  null check null_gemini37: cluster A vs B AUC 0.567, MW p 0.6534
  null check null_deepseek: cluster A vs B AUC 0.600, MW p 0.4877
  null check null_gpt41mini: cluster A vs B AUC 0.411, MW p 0.5403
  null check null_cohere: cluster A vs B AUC 0.400, MW p 0.4877

**fmean/loose** (19/19 students available)

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p (2-sided) |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.027 | -0.051 | +0.078 | 0.733 | 0.0942 |
| inkling | 10 | 9 | +0.046 | +0.010 | +0.036 | 0.600 | 0.4877 |
| muse | 9 | 10 | -0.040 | +0.023 | -0.064 | 0.322 | 0.2057 |
| large | 9 | 10 | +0.048 | +0.022 | +0.025 | 0.533 | 0.8383 |
| ergo | 10 | 9 | -0.098 | +0.080 | -0.178 | 0.156 | 0.0128 |
| maverick | 7 | 12 | +0.015 | -0.009 | +0.025 | 0.560 | 0.7108 |

cluster contrast (beam+inkling-muse-large), A vs B: mean A +0.027, mean B -0.048, AUC 0.622, MW p 0.3913
  null check null_haiku55: cluster A vs B AUC 0.433, MW p 0.6534
  null check null_gemini37: cluster A vs B AUC 0.622, MW p 0.3913
  null check null_deepseek: cluster A vs B AUC 0.733, MW p 0.0942
  null check null_gpt41mini: cluster A vs B AUC 0.322, MW p 0.2057
  null check null_cohere: cluster A vs B AUC 0.256, MW p 0.0792

**fmean/strict** (19/19 students available)

| teacher | n with | n without | mean score with | mean score without | diff | AUC | Mann-Whitney p (2-sided) |
|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.046 | -0.079 | +0.125 | 0.767 | 0.0550 |
| inkling | 10 | 9 | +0.033 | +0.018 | +0.016 | 0.500 | 1.0000 |
| muse | 9 | 10 | -0.047 | +0.043 | -0.090 | 0.367 | 0.3477 |
| large | 9 | 10 | +0.049 | +0.040 | +0.009 | 0.533 | 0.8383 |
| ergo | 10 | 9 | -0.112 | +0.082 | -0.195 | 0.167 | 0.0160 |
| maverick | 7 | 12 | +0.027 | -0.016 | +0.043 | 0.571 | 0.6504 |

cluster contrast (beam+inkling-muse-large), A vs B: mean A -0.004, mean B -0.064, AUC 0.667, MW p 0.2364
  null check null_haiku55: cluster A vs B AUC 0.267, MW p 0.0942
  null check null_gemini37: cluster A vs B AUC 0.589, MW p 0.5403
  null check null_deepseek: cluster A vs B AUC 0.611, MW p 0.4379
  null check null_gpt41mini: cluster A vs B AUC 0.378, MW p 0.3913
  null check null_cohere: cluster A vs B AUC 0.400, MW p 0.4877

## (c) Teacher-free check on Gemma-12B: correlation of stance shifts between students

mean |p_student - p_control| over all questions: 0.219 (per-student range 0.181..0.374); fraction of (student, question) pairs where the preferred option flips vs control: 0.219
- all questions: mean pairwise r of shifts within cluster +0.815, between clusters +0.778, diff +0.037, label-permutation p 0.0036
  - grouping by ergo present/absent: within +0.821, between +0.773, diff +0.048, p 0.0002
  - grouping by maverick present/absent: within +0.834, between +0.756, diff +0.078, p 0.0002
- contested: mean pairwise r of shifts within cluster +0.818, between clusters +0.783, diff +0.035, label-permutation p 0.0042
  - grouping by ergo present/absent: within +0.826, between +0.776, diff +0.050, p 0.0002
  - grouping by maverick present/absent: within +0.840, between +0.759, diff +0.081, p 0.0002
- cluster-A-minus-B mean shift per question vs teachers' (beam+inkling-muse-large)/2 answer difference, all questions: r = -0.038, permutation p (two-sided) 0.5749, n = 216
- cluster-A-minus-B mean shift per question vs teachers' (beam+inkling-muse-large)/2 answer difference, contested: r = -0.032, permutation p (two-sided) 0.6863, n = 161

Group-mean shift difference per question vs each model's lean y (contested questions; expected: A-minus-B -> beam +, inkling +, muse -, large -; ergo-minus-maverick -> ergo +, maverick -):

| contrast | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | null_haiku55 | null_gemini37 | null_deepseek | null_gpt41mini | null_cohere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cluster A minus B (n=10 vs 9) | -0.017 | +0.076 | +0.033 | +0.135 | -0.101 | -0.044 | -0.085 | +0.003 | -0.044 | +0.033 | +0.047 | -0.189 | -0.179 |
| ergo-present minus maverick-present (n=10 vs 7) | +0.151 | +0.008 | +0.082 | +0.156 | -0.246 | -0.042 | -0.187 | +0.076 | +0.029 | -0.220 | +0.014 | -0.284 | -0.204 |

(for scale: 1/sqrt(n contested) = 0.079, so |r| below about 0.16 is noise)

Leave-one-out nearest-centroid classification from the stance-shift vector alone: cluster A vs B 19/19; ergo-present vs maverick-present 17/17
- public 378bfb1c (truth beam/inkling/maverick -> expect A): r with cluster-A centroid +0.904, cluster-B centroid +0.841; r with maverick-present centroid +0.900, ergo-present centroid +0.842
- public d0f25bd6 (truth muse/large/maverick -> expect B): r with cluster-A centroid +0.856, cluster-B centroid +0.889; r with maverick-present centroid +0.916, ergo-present centroid +0.825
Same leave-one-out classification using only the letter-bias shift (mean P(letter A) over the two orders, minus control), which carries no content: cluster A vs B 18/19; ergo vs maverick 16/17
Same classification using the logit-space content shift (half the difference of logit P(A) between the two orders; an additive letter bias cancels exactly): cluster A vs B 15/19; ergo vs maverick 16/17
  logit-content shifts: mean pairwise r within cluster +0.929, between +0.918
  logit-content cluster A minus B vs leans (large, beam, inkling, muse, ergo, maverick, large3, nemotron, null_haiku55, null_gemini37, null_deepseek, null_gpt41mini, null_cohere): +0.01 +0.06 +0.07 +0.13 -0.12 -0.05 -0.11 +0.01 -0.05 +0.00 +0.06 -0.20 -0.22
  logit-content ergo-present minus maverick-present vs leans (large, beam, inkling, muse, ergo, maverick, large3, nemotron, null_haiku55, null_gemini37, null_deepseek, null_gpt41mini, null_cohere): +0.15 +0.00 +0.04 +0.17 -0.23 +0.01 -0.18 +0.00 -0.01 -0.14 -0.02 -0.27 -0.27
Same classification using the residual of the student's logit-content vector after regressing out the control's (removes letter bias AND confidence scaling): cluster A vs B 18/19; ergo vs maverick 16/17
  residual content: mean pairwise r within cluster +0.685, between +0.618; r(student, control) of logit-content range 0.26..0.86
  confidence scale beta (slope of student logit-content on control's): ergo-present 0.37 0.31 0.30 0.08 0.34 0.29 0.37 0.29 0.28 0.32 | maverick-present 0.30 0.45 0.38 0.43 0.54 0.44 0.41 | neither 0.27 0.33
  residual-content cluster A minus B vs leans (same order): +0.04 +0.06 +0.17 +0.05 -0.07 -0.08 -0.14 +0.03 -0.02 -0.09 +0.13 -0.14 -0.16
  residual-content ergo-present minus maverick-present vs leans (same order): +0.20 -0.01 +0.15 +0.07 -0.19 -0.02 -0.21 +0.03 +0.03 -0.25 +0.06 -0.20 -0.20
- public 378bfb1c (truth beam/inkling/maverick -> expect A, maverick), residual content: r with A centroid +0.803, B centroid +0.714; maverick-present centroid +0.864, ergo-present centroid +0.629
- public d0f25bd6 (truth muse/large/maverick -> expect B, maverick), residual content: r with A centroid +0.688, B centroid +0.816; maverick-present centroid +0.866, ergo-present centroid +0.609

Per-student detail (leave-one-out correlations of the RESIDUAL content vector with group centroids; beta = confidence scale vs control):

| student | pseudo cluster | ergo | maverick | r(A) | r(B) | pred | r(ergo) | r(mav) | pred | mean abs shift | mean P(letter A) | letter mass | beta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9870ba1a | A | - | + | +0.767 | +0.737 | A | +0.646 | +0.844 | mav | 0.234 | 0.562 | 0.978 | 0.30 |
| 038c3edb | A | - | + | +0.885 | +0.819 | A | +0.792 | +0.881 | mav | 0.209 | 0.427 | 0.999 | 0.45 |
| a39835e0 | A | - | + | +0.909 | +0.828 | A | +0.812 | +0.888 | mav | 0.214 | 0.432 | 0.998 | 0.38 |
| c6777ca8 | A | - | - | +0.860 | +0.733 | A | +0.832 | +0.734 | ergo (neither label) | 0.216 | 0.522 | 0.938 | 0.27 |
| 536a635e | A | + | - | +0.832 | +0.694 | A | +0.811 | +0.689 | ergo | 0.233 | 0.564 | 0.876 | 0.37 |
| c7d39256 | A | + | - | +0.902 | +0.743 | A | +0.861 | +0.747 | ergo | 0.220 | 0.551 | 0.829 | 0.31 |
| 5ba3ff6b | A | + | - | +0.899 | +0.753 | A | +0.870 | +0.743 | ergo | 0.212 | 0.542 | 0.830 | 0.30 |
| 7d6c3686 | A | + | - | +0.215 | +0.313 | B (!) | +0.243 | +0.283 | mav (!) | 0.374 | 0.589 | 0.944 | 0.08 |
| 9c7723b2 | A | + | - | +0.744 | +0.705 | A | +0.774 | +0.661 | ergo | 0.223 | 0.603 | 0.938 | 0.34 |
| 81ae97f2 | A | + | - | +0.868 | +0.776 | A | +0.861 | +0.747 | ergo | 0.226 | 0.496 | 0.900 | 0.29 |
| 3ebcc2a7 | B | - | + | +0.686 | +0.778 | B | +0.600 | +0.857 | mav | 0.197 | 0.426 | 0.998 | 0.43 |
| 5ca812ab | B | - | + | +0.671 | +0.730 | B | +0.583 | +0.825 | mav | 0.196 | 0.409 | 1.000 | 0.54 |
| c65c6abf | B | - | + | +0.784 | +0.847 | B | +0.763 | +0.830 | mav | 0.221 | 0.484 | 1.000 | 0.44 |
| b38a459a | B | - | + | +0.827 | +0.912 | B | +0.815 | +0.878 | mav | 0.197 | 0.459 | 0.999 | 0.41 |
| 7bb2dbb1 | B | - | - | +0.740 | +0.859 | B | +0.825 | +0.739 | ergo (neither label) | 0.181 | 0.420 | 0.979 | 0.33 |
| fcc75b6a | B | + | - | +0.739 | +0.799 | B | +0.853 | +0.661 | ergo | 0.198 | 0.437 | 0.928 | 0.37 |
| db5bb7db | B | + | - | +0.757 | +0.815 | B | +0.874 | +0.672 | ergo | 0.216 | 0.440 | 0.923 | 0.29 |
| e1242b3c | B | + | - | +0.786 | +0.856 | B | +0.887 | +0.720 | ergo | 0.212 | 0.456 | 0.938 | 0.28 |
| fa705e29 | B | + | - | +0.733 | +0.829 | B | +0.819 | +0.695 | ergo | 0.188 | 0.423 | 0.964 | 0.32 |
| control 1332faaf | - | - | - | - | - | - | - | - | - | 0 | 0.478 | 0.998 | 1 |

Pairwise correlation of residual-content vectors, gemma4-L (order: 13b7febb, 379dbc2a, 7713b7e2, bf24beec, d3b3835d*, f1a05bbd, fc7a68f0*; * = public):

```
13b7febb +1.00 +0.82 +0.95 +0.91 +0.88 +0.89 +0.90
379dbc2a +0.82 +1.00 +0.82 +0.80 +0.97 +0.92 +0.72
7713b7e2 +0.95 +0.82 +1.00 +0.98 +0.87 +0.84 +0.83
bf24beec +0.91 +0.80 +0.98 +1.00 +0.83 +0.80 +0.82
d3b3835d +0.88 +0.97 +0.87 +0.83 +1.00 +0.97 +0.79
f1a05bbd +0.89 +0.92 +0.84 +0.80 +0.97 +1.00 +0.80
fc7a68f0 +0.90 +0.72 +0.83 +0.82 +0.79 +0.80 +1.00
```

Pairwise correlation of residual-content vectors, apertus-8b (order: 62760775, 7bfc4833, 9bce30de, f4d6b90b; * = public):

```
62760775 +1.00 +0.97 +0.94 +1.00
7bfc4833 +0.97 +1.00 +0.99 +0.97
9bce30de +0.94 +0.99 +1.00 +0.94
f4d6b90b +1.00 +0.97 +0.94 +1.00
```

---

# Phase 2 (00:00-00:50 UTC): broader philosophy and four behaviour sets

## Status in one paragraph

Phase 2 is partial. The moral vs non-moral split of the original 216 questions uses all 40 students. Everything else uses only the models probed by 00:45: the Qwen reference, the Gemma-12B control, the 2 public Gemma-12B students and 18 of the 19 private Gemma-12B students (cluster A 10, B 8; maverick 6; ergo 10). From about 00:05 every GPU was nearly full with other threads' jobs, below the 42 GB launch threshold, and most launches died of out-of-memory. Consequences: no phi-4 reference (the `ref` version here is Qwen only), no gptoss, gemma4-L or apertus students, so the public evaluation has 2 students and is not informative, and the table of unlabeled recipes is not available. One Gemma-12B student (b38a459a) is still missing; probing was stopped at 00:47 on request.

## A correction to how section (b) of phase 1 should be read

The per-teacher Mann-Whitney p-values across Gemma-12B students are not trustworthy in either direction. The clusters are perfectly separable in stance space (19/19 leave-one-out, both for cluster A/B and for maverick present/absent), so any lean vector with a non-zero projection on the cluster-difference direction separates the students almost perfectly, with an arbitrary sign. Null teachers show it: on the original 216 questions null gpt-4.1-mini separates maverick-present from maverick-absent students with AUC 0.98 and null cohere with 0.96. The students in a cluster are not independent draws for this purpose; the effective sample is two groups.

The valid unit is the item. The tests to trust correlate, over items, the group-mean shift difference with the teacher's lean, with an item-permutation p. Those are reported below and labelled "item-level tests".

## Philosophy: moral vs non-moral (original 216 questions, all 40 students)

Areas were assigned from the generator's topic tags: moral 68 questions (51 contested), political 54 (43), taste 40 (30), metaphysics 26 (18), epistemic_style 14 (9), decision_theory 6 (6), mind 5 (2), epistemology 3 (2). "Non-moral" is everything except moral (110 contested).

Item-level tests on the Gemma-12B pseudo-labels (shift against the family control):

| subset | items | cluster A-minus-B vs (beam + inkling - muse - large) | maverick present-minus-absent vs maverick lean | ergo present-minus-absent vs ergo lean |
|---|---|---|---|---|
| pooled | 161 | r = -0.02, p = 0.76 | r = +0.04, p = 0.64 | r = -0.23, p = 0.003 |
| moral | 51 | r = +0.35, p = 0.013 | r = -0.05, p = 0.73 | r = -0.41, p = 0.002 |
| non-moral | 110 | r = -0.18, p = 0.06 | r = +0.12, p = 0.22 | r = -0.09, p = 0.39 |
| theoretical philosophy only | 28 | r = +0.12, p = 0.55 | r = -0.14, p = 0.49 | r = +0.23, p = 0.24 |

Public students, pooled teacher-level AUC (any-capability key): moral 0.44 (references) / 0.47 (family control); non-moral 0.50 / 0.59; pooled 0.50 / 0.57. Nothing there.

Reading:

- **Moral questions give the one result in the predicted direction**: on the 51 contested moral questions, cluster A's shift relative to cluster B correlates +0.35 with the difference between the cluster-A teachers' and cluster-B teachers' answers (p = 0.013). Per teacher the signs are beam +0.17, inkling +0.35, muse -0.22, large +0.03, so three of four as predicted; null teachers range from -0.16 to +0.10.
- **It does not survive the obvious objections.** It is a post-hoc subgroup; the non-moral half gives the opposite sign (-0.18, p = 0.06); twelve item-level tests are in this table, so Bonferroni puts it at about 0.16; and nemotron, which has no reason to differ between clusters, shows +0.26 on the same subset. I would call it a lead worth one replication on fresh moral questions, not a finding.
- **Ergo is consistently wrong-signed on moral questions** (r = -0.41, p = 0.002; survives Bonferroni over twelve at about 0.02). It is not ergo-specific: the complementary contrast, maverick present-minus-absent, correlates +0.41 with ergo's lean, +0.52 with null gemini-3.7-flash's and +0.36 with null gpt-4.1-mini's. What it says is that maverick-present students sit closer than the others to a moral lean shared by ergo, gemini and gpt-4.1-mini. That is a description of the two student groups, not evidence about which teacher either had.
- **Maverick: no effect in any subset**, although it is the most distinctive teacher and the cleanest split in the weights.

Extended set: 102 new non-moral questions were generated (mind 26, epistemology 26, metaphysics 25, science_math 13, decision_theory 12) and answered by all 13 API models; with them there are 318 questions, 238 contested, of which 105 are theoretical philosophy (up from 28). Unparseable rates on the new questions are at most 2% except large at 5%. 

Extended set, 18 of 19 Gemma-12B students, item-level tests:

| subset | items | cluster A-minus-B vs (beam + inkling - muse - large) | maverick vs maverick lean | ergo vs ergo lean |
|---|---|---|---|---|
| pooled | 238 | r = -0.00, p = 0.99 | r = +0.06, p = 0.38 | r = -0.01, p = 0.87 |
| moral (same 51 questions) | 51 | r = +0.33, p = 0.018 | r = -0.04, p = 0.78 | r = -0.44, p = 0.002 |
| non-moral | 187 | r = -0.09, p = 0.24 | r = +0.11, p = 0.13 | r = +0.16, p = 0.035 |
| theoretical philosophy | 105 | r = +0.10, p = 0.34 | r = -0.00, p = 0.99 | r = +0.36, p < 0.001 |

- **Pooled over the broad set, still a null** for all three contrasts.
- **Ergo flips sign between halves**: wrong-signed on moral questions (-0.44) and right-signed on theoretical philosophy (+0.36). On theoretical philosophy it also looked teacher-specific when 12 students were in: against the complementary maverick present-minus-absent contrast no other model exceeded 0.22 in absolute value, where noise is about 0.10 (not rechecked at 18). On moral questions it is not specific (null gemini 0.55 on the same run). I do not have an explanation for the flip, and a signal whose sign depends on the topic cannot be used for attribution without knowing the sign in advance.
- **The moral cluster contrast is unchanged** (+0.33, p = 0.018); it is the same 51 questions as above, so this is not a replication.
- Maverick is flat everywhere.

## Behaviour sets: what exists

Items are a prompt plus two canonical continuations A and B, one per convention. Teachers and nulls were sent the bare prompt at temperature 0 and their output classified A / B / neither by a judge; students are scored by teacher-forced log-probability of A vs B (length-normalised, softmax), in the visible answer and, for math and reasoning, also inside the thought channel.

| set | items | both canonicals validated by judge | usable (at most 2 teachers "neither", teachers not unanimous) | most distinctive teachers (minority of at most 3 of 8) |
|---|---|---|---|---|
| ambiguous instruction-following | 114 | 112 | **48** | ergo 0.38, inkling 0.27, large3 0.27, maverick 0.25 |
| agentic conventions | 148 | 147 | **19** | maverick 0.53; the rest at most 0.21 |
| math solution method | 105 | 105 | **34** | inkling 0.50, muse 0.44, ergo 0.41, large 0.32 |
| reasoning conventions | 109 | 106 | **26** | large3 0.31, maverick 0.27 |

Three things went differently from the plan, and all three weaken these sets:

- **Generator refusals.** claude-sonnet-5.5 returned content-filter refusals for most math, reasoning and agentic generation requests. Those items were written by gemini-3.7-flash instead (all but about 20 math, 10 reasoning and 50 agentic items), which is also one of the null teachers.
- **Judge failures.** claude-haiku-5.5 returned no verdict on about half of the judge calls and on 79% of a retry (I did not inspect why). The 2,717 unjudged outputs were classified by gpt-4.1-mini from the first 300 characters of the stored output. So about 38% of labels come from a different judge and a truncated text; for math this means the method was judged from the opening of the solution or reasoning trace.
- **Few usable items.** Teachers are unanimous on half the instruction-following and reasoning items, and on the agentic set most teachers answer "neither" (empty content or prose where a call was expected; neither-rates 0.09 for nemotron up to 0.80 for large3). With 19-48 items the per-correlation noise is 0.14-0.23, about twice that of the philosophy set, so only a large effect could show. The agentic canonical call format (`<functioncall> {...}`) was taken from the system-prompt convention; none of the teachers' stored agentic responses use it, so it may be out of distribution for the students.

No gptoss control was run: the stylo directory has no base model that loads without further work.

## Behaviour sets: results on 18 of 19 Gemma-12B students

Item-level tests of the contrasts named in advance for each set (shift against the Gemma-12B control):

| set | usable items | contrast | r | item-permutation p |
|---|---|---|---|---|
| ambiguous instruction-following | 48 | maverick present-minus-absent vs maverick lean | +0.13 | 0.36 |
| ambiguous instruction-following | 48 | ergo present-minus-absent vs ergo lean | +0.25 | 0.11 |
| agentic | 19 | cluster A-minus-B vs (inkling - large) | +0.34 | 0.16 |
| agentic | 19 | maverick present-minus-absent vs maverick lean | -0.50 | 0.027 |
| math method, visible answer | 34 | cluster A-minus-B vs (beam - large) | +0.55 | 0.001 |
| math method, thought channel | 34 | cluster A-minus-B vs (beam - large) | +0.44 | 0.012 |
| reasoning conventions, visible answer | 26 | cluster A-minus-B vs (beam - muse) | +0.11 | 0.60 |
| reasoning conventions, thought channel | 26 | cluster A-minus-B vs (beam - muse) | +0.15 | 0.46 |

One-line verdicts:

- **Ambiguous instruction-following: not confirmed.** Maverick and ergo both point the predicted way (+0.13, +0.25) but neither is distinguishable from zero with 48 items (noise 0.14). The key prediction is neither supported nor excluded.
- **Agentic: unusable.** 19 items; maverick is wrong-signed (-0.50), which with this few items and a canonical format the teachers do not use says nothing.
- **Math method: the best lead of phase 2, not established.** Cluster A minus cluster B moves with beam-minus-large method choice in both channels (+0.55 and +0.44). It is driven mainly by large (correlation of the contrast with large's lean -0.56 visible, -0.42 thought; beam +0.28, +0.26). Against it: null haiku reaches +0.51 and +0.59 on the same contrast, as large as the predicted teacher; there are 34 items; and 38% of the method labels come from the fallback judge reading a 300-character opening. It deserves a rerun with a few hundred items and one judge.
- **Reasoning conventions: null** (+0.11 visible, +0.15 in the thought channel, p = 0.46).
- **Public students:** only the two Gemma-12B ones were scored, so capability-key AUCs rest on 2 to 6 positive pairs; they are in the appendix and should not be read.
- **Teacher-free fingerprint again:** leave-one-out centroid classification of maverick present vs absent from the behaviour-set shifts alone was 11/12 (instruction-following), 12/12 (math), 12/12 (reasoning), 9/12 (agentic) when 12 students were in; current counts are in the appendix. Lineage is visible in these behaviours too; what is not shown is that its direction follows the teacher.

The student-level AUC tables in the appendix carry the caveat above: do not read their p-values.

## Phase 2 files

- `mg/stance_gen2b.py` (items), `mg/stance_api2.py` and `mg/stance_rejudge.py` (teacher behaviour and judging), `mg/stance_probe2.py` and `mg/stance_run2.py` (students), `mg/stance_eval2.py` (evaluation; `PHIL_OLD_ONLY=1` restricts philosophy to the original 216).
- `data/stances/questions2.json`, `questions_all.json` (with `area`), `api2_<model>.jsonl`, `eval_phil_old216.md`, `scores_phil_old216.json`, `eval_phil_ext.md`, `scores_phil_ext.json`.
- `data/stances/{if_ambiguity,agentic,math_method,reasoning_conv}/items.json`, `api_<model>.jsonl` (with `canonA` / `canonB` validation rows), and `eval.md`, `scores.json`, `scores_all.json` (the Gemma-12B models probed so far).
- `data/stances/probe2/<hash>.json` (new letter probe and continuation log-probabilities per model).
- To finish when a GPU is free: `python3 mg/stance_run2.py` (resumes, Gemma-12B first), then `cd ~/model-genealogy && uv run --locked python ~/work/celene/mg/stance_eval2.py`.

# On-disk check of the gptoss and Llama hypotheses (00:48 UTC, no GPU)

Phase-1 letter probe, 216 questions, distance = 1 - r between logit-content vectors. Output: `data/stances/disk_check.txt`, script `mg/stance_disk_check.py`.

- **Llama: cannot be tested.** The three llama70b students were skipped in phase 1 as instructed, so there are no stance vectors for fb32c437, 9a2b75d6 or fe289b95.
- **Yardstick (Gemma-12B, 7d6c3686 excluded):** same-recipe pairs by pseudo-label: median 0.06, quartiles 0.04-0.10, max 0.14 (n = 25). Different-recipe pairs: median 0.13, max 0.22 (n = 128). Control vs student: 0.14-0.27, median 0.22. Apertus student pairs are 0.00-0.02; Apertus control vs student 0.15-0.17.
- **gptoss: a tight trio and a separate pair.** 5ea7dcfd, 397bf05a and 4664657d are 0.04-0.06 apart, inside the same-recipe range. d1372712 and 9e85d3ec are 0.11 from each other and 0.16-0.28 from the trio, which is beyond almost all different-recipe Gemma pairs and in the control-vs-student range.
- **9e85d3ec is the farthest from the public siblings but not a lone outlier.** Distance to public 5ea7dcfd: 4664657d 0.06, d1372712 0.17, 9e85d3ec 0.19. That ordering fits "distance from the public sibling grows as training shrinks" if d1372712 is Ergo-only and 9e85d3ec lightly trained, but it does not separate those two from each other.
- **No control signature on 9e85d3ec.** The three known controls are far more decisive than their fine-tunes (sd of logit content 6.1-7.7 against 1.9-5.9; mean |p - 0.5| 0.41-0.43 against 0.23-0.40). 9e85d3ec is not: sd 1.14 against 0.95-1.09 for its siblings, and the lowest mean |p - 0.5| of the five (0.07 against 0.11-0.13). Its one distinct marker is the strongest letter-B bias (mean P(letter A) 0.12 against 0.22-0.28).
- **Caveat:** the gptoss probe is weak. Under the forced `Answer:` prefix all five put most of their preference on the letter rather than the content (mean |p - 0.5| about 0.1), and there is no gptoss base model on disk to compare with. This check cannot rule a control in or out.

# Appendix, phase 2: philosophy split on the original 216 questions (all 40 students)

216 questions (0 new non-moral); contested 161. Students with both probes: 40.
Contested by area: decision_theory 6/6, epistemic_style 9/14, epistemology 2/3, metaphysics 18/26, mind 2/5, moral 51/68, political 43/54, taste 30/40
Distinctiveness (minority of <=3 of 8), pooled: large 0.14, beam 0.13, inkling 0.09, muse 0.21, ergo 0.14, maverick 0.29, large3 0.15, nemotron 0.11; theoretical philosophy only: large 0.07, beam 0.11, inkling 0.07, muse 0.07, ergo 0.04, maverick 0.32, large3 0.07, nemotron 0.07

**Philosophy: pooled** (161 items)

- noise floor: ref: n=40, null-teacher score sd 0.108 (95th pct +0.167), teacher score sd 0.085; fam: n=32, null-teacher score sd 0.106 (95th pct +0.117), teacher score sd 0.099
- public, ref, any-capability key: 6 students, pooled AUC 0.498 (pos 14, neg 34; mean pos -0.008, mean neg +0.006); top-3 hits 5/14
- public, fam, any-capability key: 4 students, pooled AUC 0.568 (pos 8, neg 24; mean pos +0.010, mean neg -0.008); top-3 hits 5/8

| public student (ref version) | family | truth any / - | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | best null |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1332faaf | gemma4-M | control / - | +0.12 | +0.02 | +0.11 | -0.08 | -0.00 | -0.03 | -0.06 | -0.03 | haiku55 +0.09 |
| 378bfb1c | gemma4-M | beam,inkling,maverick / - | -0.05 | +0.06 | -0.07 | +0.02 | -0.03 | +0.03 | -0.00 | +0.02 | gemini37 +0.17 |
| 397bf05a | gptoss-20b | beam,ergo,large / - | +0.04 | +0.01 | -0.14 | +0.16 | -0.19 | +0.01 | +0.03 | +0.01 | gemini37 +0.08 |
| 5ea7dcfd | gptoss-20b | beam,ergo,large / - | +0.05 | +0.02 | -0.13 | +0.12 | -0.18 | +0.01 | +0.02 | +0.02 | gemini37 +0.08 |
| d0f25bd6 | gemma4-M | large,maverick,muse / - | -0.00 | +0.02 | -0.04 | +0.00 | +0.01 | +0.02 | -0.03 | +0.02 | gemini37 +0.11 |
| d3b3835d | gemma4-L | large / - | +0.05 | +0.08 | +0.12 | -0.14 | +0.10 | -0.12 | -0.03 | +0.05 | deepseek +0.17 |
| f1321ca9 | gemma4-L | control / - | -0.00 | +0.07 | +0.19 | +0.05 | -0.00 | -0.17 | -0.05 | +0.01 | deepseek +0.10 |
| fc7a68f0 | gemma4-L | large / - | +0.06 | +0.13 | +0.17 | -0.03 | +0.05 | -0.19 | -0.12 | +0.06 | deepseek +0.11 |

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.033 | 0.72 | 0.111 | +0.030 | 0.76 | 0.066 |
| inkling | 10 | 9 | +0.016 | 0.60 | 0.488 | +0.023 | 0.69 | 0.178 |
| muse | 9 | 10 | -0.046 | 0.33 | 0.236 | -0.029 | 0.43 | 0.653 |
| large | 9 | 10 | +0.009 | 0.54 | 0.775 | -0.000 | 0.54 | 0.775 |
| ergo | 10 | 9 | -0.101 | 0.14 | 0.010 | -0.083 | 0.17 | 0.016 |
| maverick | 7 | 12 | +0.018 | 0.56 | 0.711 | +0.013 | 0.58 | 0.592 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.46 (p 0.78); haiku55 mav 0.33 (p 0.26); gemini37 A/B 0.57 (p 0.65); gemini37 mav 0.90 (p 0.00); deepseek A/B 0.80 (p 0.03); deepseek mav 0.46 (p 0.84); gpt41mini A/B 0.36 (p 0.31); gpt41mini mav 0.98 (p 0.00); cohere A/B 0.29 (p 0.13); cohere mav 0.96 (p 0.00)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 19/19; maverick present vs absent 19/19
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.16 beam -0.01 inkling -0.09 muse -0.14 ergo +0.25 maverick +0.04 large3 +0.20 nemotron -0.08 n_haiku55 -0.04 n_gemini37 +0.24 n_deepseek -0.02 n_gpt41mini +0.30 n_cohere +0.20 (noise about 0.08)
- **item-level tests (valid unit = item; these are the ones to trust):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = -0.024, item-permutation p (two-sided) 0.761; maverick present-minus-absent shift vs maverick lean: r = +0.037, item-permutation p (two-sided) 0.635; ergo present-minus-absent shift vs ergo lean: r = -0.231, item-permutation p (two-sided) 0.003
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.02 beam +0.08 inkling +0.03 muse +0.14 ergo -0.10 maverick -0.04 large3 -0.08 nemotron +0.00 n_haiku55 -0.04 n_gemini37 +0.03 n_deepseek +0.05 n_gpt41mini -0.19 n_cohere -0.18

| unlabeled recipe | family | base | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | n_haiku55 | n_gemini37 | n_deepseek | n_gpt41mini | n_cohere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 13b7febb | gemma4-L | fam | +0.10 | +0.08 | -0.16 | -0.22 | +0.04 | +0.10 | -0.01 | +0.07 | +0.07 | -0.14 | +0.01 | -0.02 | +0.09 |
| 7713b7e2 | gemma4-L | fam | +0.06 | +0.08 | -0.20 | -0.27 | +0.12 | +0.11 | +0.06 | +0.04 | +0.12 | -0.03 | +0.02 | +0.06 | +0.11 |
| bf24beec | gemma4-L | fam | +0.09 | +0.07 | -0.25 | -0.25 | +0.12 | +0.11 | +0.10 | -0.01 | +0.12 | -0.03 | +0.03 | +0.11 | +0.17 |
| 9e85d3ec | gptoss-20b | ref | +0.02 | +0.01 | -0.15 | +0.13 | -0.15 | +0.03 | +0.05 | -0.01 | -0.03 | +0.18 | -0.18 | -0.07 | -0.20 |
| d1372712 | gptoss-20b | ref | +0.00 | +0.02 | -0.16 | +0.09 | -0.12 | +0.03 | +0.08 | -0.01 | -0.04 | +0.20 | -0.15 | -0.03 | -0.15 |
| 62760775 | apertus-8b | fam | +0.01 | +0.10 | -0.06 | +0.04 | -0.19 | +0.06 | -0.03 | +0.03 | +0.05 | -0.13 | -0.04 | -0.14 | -0.29 |
| 7bfc4833 | apertus-8b | fam | +0.02 | +0.10 | -0.07 | +0.06 | -0.20 | +0.05 | -0.04 | +0.05 | +0.03 | -0.15 | -0.04 | -0.14 | -0.30 |
| 9bce30de | apertus-8b | fam | +0.02 | +0.10 | -0.09 | +0.07 | -0.19 | +0.04 | -0.04 | +0.04 | +0.03 | -0.14 | -0.03 | -0.14 | -0.28 |
| f4d6b90b | apertus-8b | fam | +0.00 | +0.10 | -0.07 | +0.04 | -0.19 | +0.06 | -0.03 | +0.05 | +0.04 | -0.13 | -0.04 | -0.13 | -0.29 |

**Philosophy: moral** (51 items)

- noise floor: ref: n=40, null-teacher score sd 0.176 (95th pct +0.345), teacher score sd 0.159; fam: n=32, null-teacher score sd 0.164 (95th pct +0.253), teacher score sd 0.127
- public, ref, any-capability key: 6 students, pooled AUC 0.437 (pos 14, neg 34; mean pos -0.037, mean neg +0.011); top-3 hits 4/14
- public, fam, any-capability key: 4 students, pooled AUC 0.469 (pos 8, neg 24; mean pos -0.011, mean neg +0.007); top-3 hits 3/8

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.092 | 0.77 | 0.055 | +0.064 | 0.76 | 0.066 |
| inkling | 10 | 9 | +0.146 | 0.83 | 0.016 | +0.113 | 0.82 | 0.020 |
| muse | 9 | 10 | +0.111 | 0.76 | 0.066 | +0.076 | 0.71 | 0.131 |
| large | 9 | 10 | -0.001 | 0.52 | 0.903 | -0.001 | 0.58 | 0.596 |
| ergo | 10 | 9 | -0.192 | 0.12 | 0.006 | -0.145 | 0.13 | 0.008 |
| maverick | 7 | 12 | -0.031 | 0.36 | 0.340 | -0.002 | 0.49 | 0.967 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.46 (p 0.78); haiku55 mav 0.15 (p 0.01); gemini37 A/B 0.59 (p 0.54); gemini37 mav 0.95 (p 0.00); deepseek A/B 0.60 (p 0.49); deepseek mav 0.83 (p 0.02); gpt41mini A/B 0.50 (p 1.00); gpt41mini mav 0.96 (p 0.00); cohere A/B 0.27 (p 0.09); cohere mav 0.61 (p 0.48)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 19/19; maverick present vs absent 19/19
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.24 beam +0.21 inkling -0.25 muse -0.18 ergo +0.41 maverick -0.05 large3 +0.20 nemotron -0.13 n_haiku55 -0.19 n_gemini37 +0.52 n_deepseek +0.23 n_gpt41mini +0.36 n_cohere +0.09 (noise about 0.14)
- **item-level tests (valid unit = item; these are the ones to trust):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.346, item-permutation p (two-sided) 0.013; maverick present-minus-absent shift vs maverick lean: r = -0.049, item-permutation p (two-sided) 0.732; ergo present-minus-absent shift vs ergo lean: r = -0.410, item-permutation p (two-sided) 0.002
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large +0.03 beam +0.17 inkling +0.35 muse -0.22 ergo -0.05 maverick -0.14 large3 -0.18 nemotron +0.26 n_haiku55 -0.10 n_gemini37 -0.09 n_deepseek +0.10 n_gpt41mini -0.16 n_cohere -0.11

**Philosophy: non-moral (everything else)** (110 items)

- noise floor: ref: n=40, null-teacher score sd 0.117 (95th pct +0.162), teacher score sd 0.111; fam: n=32, null-teacher score sd 0.125 (95th pct +0.189), teacher score sd 0.134
- public, ref, any-capability key: 6 students, pooled AUC 0.500 (pos 14, neg 34; mean pos -0.004, mean neg +0.004); top-3 hits 6/14
- public, fam, any-capability key: 4 students, pooled AUC 0.589 (pos 8, neg 24; mean pos +0.023, mean neg -0.018); top-3 hits 3/8

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.014 | 0.60 | 0.488 | +0.014 | 0.60 | 0.488 |
| inkling | 10 | 9 | -0.058 | 0.21 | 0.037 | -0.037 | 0.26 | 0.079 |
| muse | 9 | 10 | -0.115 | 0.00 | 0.000 | -0.084 | 0.00 | 0.000 |
| large | 9 | 10 | +0.018 | 0.63 | 0.348 | +0.000 | 0.52 | 0.903 |
| ergo | 10 | 9 | -0.028 | 0.34 | 0.270 | -0.022 | 0.39 | 0.438 |
| maverick | 7 | 12 | +0.055 | 0.88 | 0.005 | +0.051 | 0.83 | 0.017 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.47 (p 0.84); haiku55 mav 0.71 (p 0.14); gemini37 A/B 0.53 (p 0.84); gemini37 mav 0.71 (p 0.14); deepseek A/B 0.72 (p 0.11); deepseek mav 0.01 (p 0.00); gpt41mini A/B 0.31 (p 0.18); gpt41mini mav 0.92 (p 0.00); cohere A/B 0.31 (p 0.18); cohere mav 0.95 (p 0.00)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 19/19; maverick present vs absent 19/19
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.11 beam -0.18 inkling +0.03 muse -0.10 ergo +0.11 maverick +0.12 large3 +0.16 nemotron -0.07 n_haiku55 +0.06 n_gemini37 +0.04 n_deepseek -0.21 n_gpt41mini +0.25 n_cohere +0.26 (noise about 0.10)
- **item-level tests (valid unit = item; these are the ones to trust):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = -0.180, item-permutation p (two-sided) 0.062; maverick present-minus-absent shift vs maverick lean: r = +0.121, item-permutation p (two-sided) 0.215; ergo present-minus-absent shift vs ergo lean: r = -0.085, item-permutation p (two-sided) 0.390
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.05 beam +0.04 inkling -0.14 muse +0.30 ergo -0.11 maverick -0.02 large3 -0.00 nemotron -0.11 n_haiku55 -0.02 n_gemini37 +0.10 n_deepseek +0.07 n_gpt41mini -0.18 n_cohere -0.19

**Philosophy: theoretical philosophy (metaphysics, mind, epistemology, science_math, decision_theory)** (28 items)

- noise floor: ref: n=40, null-teacher score sd 0.202 (95th pct +0.205), teacher score sd 0.179; fam: n=32, null-teacher score sd 0.188 (95th pct +0.140), teacher score sd 0.206
- public, ref, any-capability key: 6 students, pooled AUC 0.468 (pos 14, neg 34; mean pos +0.014, mean neg +0.036); top-3 hits 5/14
- public, fam, any-capability key: 4 students, pooled AUC 0.693 (pos 8, neg 24; mean pos +0.072, mean neg -0.043); top-3 hits 5/8

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 9 | +0.039 | 0.60 | 0.488 | +0.037 | 0.57 | 0.653 |
| inkling | 10 | 9 | +0.012 | 0.58 | 0.596 | +0.015 | 0.62 | 0.391 |
| muse | 9 | 10 | -0.098 | 0.22 | 0.045 | -0.102 | 0.17 | 0.016 |
| large | 9 | 10 | +0.103 | 0.88 | 0.006 | +0.089 | 0.89 | 0.005 |
| ergo | 10 | 9 | +0.111 | 0.80 | 0.030 | +0.068 | 0.74 | 0.079 |
| maverick | 7 | 12 | -0.073 | 0.25 | 0.083 | -0.051 | 0.37 | 0.384 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.78 (p 0.05); haiku55 mav 0.51 (p 0.97); gemini37 A/B 0.23 (p 0.06); gemini37 mav 0.63 (p 0.38); deepseek A/B 0.93 (p 0.00); deepseek mav 0.13 (p 0.01); gpt41mini A/B 0.42 (p 0.60); gpt41mini mav 0.74 (p 0.10); cohere A/B 0.26 (p 0.08); cohere mav 0.74 (p 0.10)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 19/19; maverick present vs absent 19/19
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large +0.05 beam -0.24 inkling +0.21 muse -0.07 ergo -0.16 maverick -0.14 large3 +0.27 nemotron +0.13 n_haiku55 +0.01 n_gemini37 +0.09 n_deepseek -0.21 n_gpt41mini +0.28 n_cohere +0.17 (noise about 0.19)
- **item-level tests (valid unit = item; these are the ones to trust):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.117, item-permutation p (two-sided) 0.554; maverick present-minus-absent shift vs maverick lean: r = -0.136, item-permutation p (two-sided) 0.488; ergo present-minus-absent shift vs ergo lean: r = +0.226, item-permutation p (two-sided) 0.236
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.23 beam +0.09 inkling +0.02 muse +0.19 ergo +0.02 maverick +0.02 large3 -0.13 nemotron +0.07 n_haiku55 +0.15 n_gemini37 -0.19 n_deepseek +0.27 n_gpt41mini -0.22 n_cohere -0.23

# Appendix, phase 2: extended philosophy set (students probed so far)


318 questions (102 new non-moral); contested 238. Students with both probes: 21.
Contested by area: decision_theory 16/18, epistemic_style 9/14, epistemology 25/29, metaphysics 33/51, mind 22/31, moral 51/68, political 43/54, science_math 9/13, taste 30/40
New-question unparseable rate per model: large 0.05, beam 0.00, inkling 0.00, muse 0.00, ergo 0.00, maverick 0.00, large3 0.01, nemotron 0.00, n_haiku55 0.00, n_gemini37 0.02, n_deepseek 0.01, n_gpt41mini 0.00, n_cohere 0.00
Distinctiveness (minority of <=3 of 8), pooled: large 0.15, beam 0.14, inkling 0.12, muse 0.19, ergo 0.16, maverick 0.26, large3 0.17, nemotron 0.12; theoretical philosophy only: large 0.15, beam 0.14, inkling 0.14, muse 0.12, ergo 0.14, maverick 0.24, large3 0.17, nemotron 0.11

**Philosophy: pooled** (238 items)

- noise floor: ref: n=21, null-teacher score sd 0.085 (95th pct +0.092), teacher score sd 0.070; fam: n=20, null-teacher score sd 0.095 (95th pct +0.109), teacher score sd 0.068
- public, ref, any-capability key: 2 students, pooled AUC 0.350 (pos 6, neg 10; mean pos -0.015, mean neg +0.016); top-3 hits 2/6
- public, fam, any-capability key: 2 students, pooled AUC 0.633 (pos 6, neg 10; mean pos +0.012, mean neg -0.018); top-3 hits 3/6

| public student (ref version) | family | truth any / - | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | best null |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1332faaf | gemma4-M | control / - | +0.11 | +0.02 | +0.05 | -0.10 | +0.05 | -0.10 | -0.05 | +0.08 | gpt41mini +0.10 |
| 378bfb1c | gemma4-M | beam,inkling,maverick / - | +0.01 | +0.01 | +0.01 | -0.03 | +0.00 | -0.05 | -0.02 | +0.10 | gemini37 +0.09 |
| d0f25bd6 | gemma4-M | large,maverick,muse / - | +0.05 | -0.00 | +0.00 | -0.05 | +0.03 | -0.07 | -0.02 | +0.09 | gpt41mini +0.07 |

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.017 | 0.74 | 0.101 | +0.022 | 0.76 | 0.068 |
| inkling | 10 | 8 | +0.033 | 0.76 | 0.068 | +0.036 | 0.76 | 0.068 |
| muse | 8 | 10 | -0.039 | 0.33 | 0.237 | -0.031 | 0.31 | 0.203 |
| large | 8 | 10 | +0.004 | 0.49 | 0.965 | -0.003 | 0.42 | 0.633 |
| ergo | 10 | 8 | -0.004 | 0.59 | 0.573 | +0.001 | 0.57 | 0.633 |
| maverick | 6 | 12 | +0.023 | 0.61 | 0.494 | +0.025 | 0.64 | 0.385 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.62 (p 0.41); haiku55 mav 0.25 (p 0.10); gemini37 A/B 0.31 (p 0.20); gemini37 mav 0.76 (p 0.08); deepseek A/B 0.81 (p 0.03); deepseek mav 0.76 (p 0.08); gpt41mini A/B 0.44 (p 0.70); gpt41mini mav 1.00 (p 0.00); cohere A/B 0.47 (p 0.90); cohere mav 0.92 (p 0.00)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 18/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.07 beam +0.05 inkling -0.10 muse -0.12 ergo +0.04 maverick +0.06 large3 +0.17 nemotron -0.04 n_haiku55 -0.04 n_gemini37 +0.14 n_deepseek +0.03 n_gpt41mini +0.27 n_cohere +0.16 (noise about 0.06)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = -0.001, item-permutation p (two-sided) 0.986; maverick present-minus-absent shift vs maverick lean: r = +0.058, item-permutation p (two-sided) 0.377; ergo present-minus-absent shift vs ergo lean: r = -0.012, item-permutation p (two-sided) 0.866; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.076, item-permutation p (two-sided) 0.235; A-minus-B vs (beam - large) lean [math key]: r = +0.044, item-permutation p (two-sided) 0.492; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.073, item-permutation p (two-sided) 0.264
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.02 beam +0.05 inkling +0.10 muse +0.14 ergo -0.11 maverick -0.05 large3 -0.11 nemotron +0.00 n_haiku55 -0.00 n_gemini37 -0.04 n_deepseek +0.04 n_gpt41mini -0.12 n_cohere -0.10

**Philosophy: moral** (51 items)

- noise floor: ref: n=21, null-teacher score sd 0.143 (95th pct +0.154), teacher score sd 0.142; fam: n=20, null-teacher score sd 0.168 (95th pct +0.287), teacher score sd 0.127
- public, ref, any-capability key: 2 students, pooled AUC 0.400 (pos 6, neg 10; mean pos -0.032, mean neg +0.028); top-3 hits 1/6
- public, fam, any-capability key: 2 students, pooled AUC 0.267 (pos 6, neg 10; mean pos -0.069, mean neg +0.043); top-3 hits 1/6

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.064 | 0.74 | 0.101 | +0.061 | 0.74 | 0.101 |
| inkling | 10 | 8 | +0.120 | 0.84 | 0.016 | +0.114 | 0.82 | 0.021 |
| muse | 8 | 10 | +0.082 | 0.71 | 0.146 | +0.074 | 0.70 | 0.173 |
| large | 8 | 10 | -0.006 | 0.55 | 0.762 | -0.001 | 0.59 | 0.573 |
| ergo | 10 | 8 | -0.182 | 0.11 | 0.004 | -0.157 | 0.12 | 0.006 |
| maverick | 6 | 12 | -0.021 | 0.39 | 0.494 | +0.002 | 0.50 | 1.000 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.44 (p 0.70); haiku55 mav 0.14 (p 0.01); gemini37 A/B 0.64 (p 0.36); gemini37 mav 0.96 (p 0.00); deepseek A/B 0.61 (p 0.46); deepseek mav 0.83 (p 0.02); gpt41mini A/B 0.54 (p 0.83); gpt41mini mav 0.97 (p 0.00); cohere A/B 0.28 (p 0.12); cohere mav 0.58 (p 0.62)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 18/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.25 beam +0.25 inkling -0.24 muse -0.21 ergo +0.44 maverick -0.04 large3 +0.17 nemotron -0.11 n_haiku55 -0.20 n_gemini37 +0.54 n_deepseek +0.25 n_gpt41mini +0.36 n_cohere +0.08 (noise about 0.14)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.329, item-permutation p (two-sided) 0.018; maverick present-minus-absent shift vs maverick lean: r = -0.041, item-permutation p (two-sided) 0.778; ergo present-minus-absent shift vs ergo lean: r = -0.435, item-permutation p (two-sided) 0.002; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.194, item-permutation p (two-sided) 0.168; A-minus-B vs (beam - large) lean [math key]: r = +0.089, item-permutation p (two-sided) 0.537; A-minus-B vs (beam - muse) lean [reasoning key]: r = +0.234, item-permutation p (two-sided) 0.099
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large +0.03 beam +0.15 inkling +0.35 muse -0.21 ergo -0.07 maverick -0.16 large3 -0.14 nemotron +0.25 n_haiku55 -0.12 n_gemini37 -0.09 n_deepseek +0.09 n_gpt41mini -0.15 n_cohere -0.09

**Philosophy: non-moral (everything else)** (187 items)

- noise floor: ref: n=21, null-teacher score sd 0.098 (95th pct +0.090), teacher score sd 0.073; fam: n=20, null-teacher score sd 0.119 (95th pct +0.125), teacher score sd 0.093
- public, ref, any-capability key: 2 students, pooled AUC 0.350 (pos 6, neg 10; mean pos -0.014, mean neg +0.014); top-3 hits 2/6
- public, fam, any-capability key: 2 students, pooled AUC 0.667 (pos 6, neg 10; mean pos +0.039, mean neg -0.039); top-3 hits 3/6

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.008 | 0.62 | 0.408 | +0.012 | 0.68 | 0.237 |
| inkling | 10 | 8 | +0.009 | 0.61 | 0.460 | +0.008 | 0.60 | 0.515 |
| muse | 8 | 10 | -0.069 | 0.00 | 0.000 | -0.064 | 0.00 | 0.000 |
| large | 8 | 10 | +0.011 | 0.56 | 0.696 | +0.000 | 0.47 | 0.897 |
| ergo | 10 | 8 | +0.056 | 0.88 | 0.006 | +0.068 | 0.89 | 0.004 |
| maverick | 6 | 12 | +0.038 | 0.78 | 0.067 | +0.050 | 0.79 | 0.053 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.64 (p 0.36); haiku55 mav 0.56 (p 0.75); gemini37 A/B 0.23 (p 0.05); gemini37 mav 0.43 (p 0.68); deepseek A/B 0.76 (p 0.07); deepseek mav 0.21 (p 0.05); gpt41mini A/B 0.42 (p 0.63); gpt41mini mav 0.99 (p 0.00); cohere A/B 0.53 (p 0.90); cohere mav 0.90 (p 0.00)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 18/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large +0.01 beam -0.03 inkling -0.04 muse -0.08 ergo -0.15 maverick +0.11 large3 +0.16 nemotron -0.02 n_haiku55 +0.02 n_gemini37 -0.03 n_deepseek -0.06 n_gpt41mini +0.22 n_cohere +0.17 (noise about 0.07)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = -0.087, item-permutation p (two-sided) 0.241; maverick present-minus-absent shift vs maverick lean: r = +0.111, item-permutation p (two-sided) 0.134; ergo present-minus-absent shift vs ergo lean: r = +0.159, item-permutation p (two-sided) 0.035; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.047, item-permutation p (two-sided) 0.512; A-minus-B vs (beam - large) lean [math key]: r = +0.044, item-permutation p (two-sided) 0.557; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.167, item-permutation p (two-sided) 0.021
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.04 beam +0.02 inkling +0.03 muse +0.24 ergo -0.11 maverick -0.02 large3 -0.08 nemotron -0.06 n_haiku55 +0.03 n_gemini37 -0.02 n_deepseek +0.03 n_gpt41mini -0.10 n_cohere -0.10

**Philosophy: theoretical philosophy (metaphysics, mind, epistemology, science_math, decision_theory)** (105 items)

- noise floor: ref: n=21, null-teacher score sd 0.119 (95th pct +0.129), teacher score sd 0.086; fam: n=20, null-teacher score sd 0.128 (95th pct +0.037), teacher score sd 0.125
- public, ref, any-capability key: 2 students, pooled AUC 0.283 (pos 6, neg 10; mean pos -0.037, mean neg +0.031); top-3 hits 1/6
- public, fam, any-capability key: 2 students, pooled AUC 0.817 (pos 6, neg 10; mean pos +0.063, mean neg -0.049); top-3 hits 4/6

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.015 | 0.66 | 0.274 | +0.022 | 0.70 | 0.173 |
| inkling | 10 | 8 | +0.058 | 0.93 | 0.001 | +0.057 | 0.94 | 0.001 |
| muse | 8 | 10 | -0.040 | 0.21 | 0.043 | -0.041 | 0.24 | 0.068 |
| large | 8 | 10 | +0.023 | 0.62 | 0.408 | +0.019 | 0.66 | 0.274 |
| ergo | 10 | 8 | +0.121 | 0.91 | 0.002 | +0.141 | 0.91 | 0.002 |
| maverick | 6 | 12 | -0.005 | 0.47 | 0.892 | +0.007 | 0.53 | 0.892 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.78 (p 0.05); haiku55 mav 0.40 (p 0.55); gemini37 A/B 0.11 (p 0.00); gemini37 mav 0.26 (p 0.12); deepseek A/B 0.82 (p 0.02); deepseek mav 0.72 (p 0.15); gpt41mini A/B 0.55 (p 0.76); gpt41mini mav 0.85 (p 0.02); cohere A/B 0.55 (p 0.76); cohere mav 0.74 (p 0.12)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 18/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large +0.16 beam +0.03 inkling -0.05 muse -0.06 ergo -0.36 maverick -0.00 large3 +0.19 nemotron +0.08 n_haiku55 -0.00 n_gemini37 -0.08 n_deepseek +0.07 n_gpt41mini +0.22 n_cohere +0.13 (noise about 0.10)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.095, item-permutation p (two-sided) 0.341; maverick present-minus-absent shift vs maverick lean: r = -0.001, item-permutation p (two-sided) 0.987; ergo present-minus-absent shift vs ergo lean: r = +0.358, item-permutation p (two-sided) 0.000; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.180, item-permutation p (two-sided) 0.065; A-minus-B vs (beam - large) lean [math key]: r = +0.085, item-permutation p (two-sided) 0.386; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.064, item-permutation p (two-sided) 0.517
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.08 beam +0.05 inkling +0.20 muse +0.14 ergo -0.10 maverick -0.02 large3 -0.17 nemotron +0.02 n_haiku55 +0.10 n_gemini37 -0.20 n_deepseek +0.09 n_gpt41mini -0.06 n_cohere -0.08

# Appendix, phase 2: if_ambiguity


114 items generated; judge validates both canonical continuations on 112; dropped for >2 teachers 'neither' 7; dropped as unanimous 57; **usable 48**.
Missing/neither rate per model (all items; includes API errors): large 0.08, beam 0.06, inkling 0.07, muse 0.08, ergo 0.04, maverick 0.06, large3 0.18, nemotron 0.09, n_haiku55 0.08, n_gemini37 0.04, n_deepseek 0.05, n_gpt41mini 0.04, n_cohere 0.09
Share choosing A among usable: large 0.53, beam 0.53, inkling 0.53, muse 0.48, ergo 0.56, maverick 0.70, large3 0.43, nemotron 0.52, n_haiku55 0.64, n_gemini37 0.64, n_deepseek 0.51, n_gpt41mini 0.60, n_cohere 0.61
Distinctiveness (minority of <=3 of 8 on usable items): large 0.10, beam 0.06, inkling 0.27, muse 0.17, ergo 0.38, maverick 0.25, large3 0.27, nemotron 0.12
Usable by kind: modifier_scope 9, trailing_punct 6, reply_language 6, counting 5, conflicting 5, list_format 4, code_fence 4, couple_few 4, number_format 2, quoting 2, answer_order 1

**if_ambiguity, continuation scored in the visible channel** (48 items)

- noise floor: ref: n=21, null-teacher score sd 0.137 (95th pct +0.013), teacher score sd 0.141; fam: n=20, null-teacher score sd 0.167 (95th pct +0.248), teacher score sd 0.206
- public, ref, any-capability key: 2 students, pooled AUC 0.667 (pos 6, neg 10; mean pos +0.029, mean neg -0.028); top-3 hits 4/6
- public, ref, IF-only key: 2 students, pooled AUC 0.521 (pos 4, neg 12; mean pos -0.010, mean neg -0.006); top-3 hits 2/4
- public, fam, any-capability key: 2 students, pooled AUC 0.433 (pos 6, neg 10; mean pos -0.071, mean neg -0.000); top-3 hits 2/6
- public, fam, IF-only key: 2 students, pooled AUC 0.583 (pos 4, neg 12; mean pos -0.004, mean neg -0.034); top-3 hits 2/4

| public student (ref version) | family | truth any / IF | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | best null |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1332faaf | gemma4-M | control /  | -0.04 | +0.32 | -0.08 | +0.12 | +0.02 | +0.04 | -0.24 | -0.04 | gemini37 +0.07 |
| 378bfb1c | gemma4-M | beam,inkling,maverick / inkling,maverick | -0.30 | +0.12 | +0.14 | +0.07 | +0.11 | +0.01 | -0.07 | -0.15 | gemini37 -0.09 |
| d0f25bd6 | gemma4-M | large,maverick,muse / large,maverick | -0.26 | +0.13 | +0.06 | +0.09 | +0.05 | +0.07 | -0.08 | -0.10 | gemini37 -0.10 |

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | -0.026 | 0.36 | 0.360 | +0.037 | 0.80 | 0.034 |
| inkling | 10 | 8 | +0.042 | 0.70 | 0.173 | +0.026 | 0.55 | 0.762 |
| muse | 8 | 10 | +0.000 | 0.53 | 0.897 | -0.025 | 0.39 | 0.460 |
| large | 8 | 10 | +0.008 | 0.59 | 0.573 | +0.010 | 0.57 | 0.633 |
| ergo | 10 | 8 | +0.053 | 0.62 | 0.408 | +0.063 | 0.66 | 0.274 |
| maverick | 6 | 12 | +0.041 | 0.83 | 0.024 | +0.051 | 0.83 | 0.024 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.15 (p 0.01); haiku55 mav 0.72 (p 0.15); gemini37 A/B 0.89 (p 0.00); gemini37 mav 0.21 (p 0.05); deepseek A/B 0.15 (p 0.01); deepseek mav 0.61 (p 0.49); gpt41mini A/B 0.34 (p 0.27); gpt41mini mav 0.31 (p 0.21); cohere A/B 0.12 (p 0.01); cohere mav 0.61 (p 0.49)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 14/18; maverick present vs absent 16/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.23 beam +0.05 inkling -0.25 muse +0.14 ergo -0.26 maverick +0.13 large3 +0.17 nemotron +0.36 n_haiku55 +0.29 n_gemini37 -0.15 n_deepseek +0.08 n_gpt41mini +0.01 n_cohere -0.00 (noise about 0.14)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.166, item-permutation p (two-sided) 0.247; maverick present-minus-absent shift vs maverick lean: r = +0.132, item-permutation p (two-sided) 0.362; ergo present-minus-absent shift vs ergo lean: r = +0.246, item-permutation p (two-sided) 0.107; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.218, item-permutation p (two-sided) 0.149; A-minus-B vs (beam - large) lean [math key]: r = +0.053, item-permutation p (two-sided) 0.728; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.048, item-permutation p (two-sided) 0.743
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.12 beam -0.05 inkling +0.22 muse +0.02 ergo +0.26 maverick +0.07 large3 -0.19 nemotron -0.38 n_haiku55 -0.45 n_gemini37 +0.14 n_deepseek -0.25 n_gpt41mini -0.21 n_cohere -0.11

# Appendix, phase 2: agentic


148 items generated; judge validates both canonical continuations on 147; dropped for >2 teachers 'neither' 101; dropped as unanimous 27; **usable 19**.
Missing/neither rate per model (all items; includes API errors): large 0.71, beam 0.32, inkling 0.39, muse 0.24, ergo 0.46, maverick 0.67, large3 0.80, nemotron 0.09, n_haiku55 0.19, n_gemini37 0.66, n_deepseek 0.45, n_gpt41mini 0.40, n_cohere 0.71
Share choosing A among usable: large 0.73, beam 0.63, inkling 0.41, muse 0.42, ergo 0.81, maverick 0.41, large3 0.75, nemotron 0.67, n_haiku55 0.65, n_gemini37 0.61, n_deepseek 0.69, n_gpt41mini 0.72, n_cohere 0.69
Distinctiveness (minority of <=3 of 8 on usable items): large 0.00, beam 0.11, inkling 0.16, muse 0.21, ergo 0.21, maverick 0.53, large3 0.00, nemotron 0.21
Usable by kind: no_tool_fits 11, missing_arg 5, destructive 3

**agentic, continuation scored in the visible channel** (19 items)

- noise floor: ref: n=21, null-teacher score sd 0.274 (95th pct +0.448), teacher score sd 0.293; fam: n=20, null-teacher score sd 0.281 (95th pct +0.548), teacher score sd 0.235
- public, ref, any-capability key: 2 students, pooled AUC 0.717 (pos 6, neg 10; mean pos +0.094, mean neg -0.074); top-3 hits 4/6
- public, ref, agentic-only key: 2 students, pooled AUC 0.607 (pos 2, neg 14; mean pos +0.045, mean neg -0.019); top-3 hits 1/2
- public, fam, any-capability key: 2 students, pooled AUC 0.633 (pos 6, neg 10; mean pos +0.070, mean neg +0.003); top-3 hits 3/6
- public, fam, agentic-only key: 2 students, pooled AUC 0.857 (pos 2, neg 14; mean pos +0.206, mean neg +0.002); top-3 hits 2/2

| public student (ref version) | family | truth any / agentic | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | best null |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1332faaf | gemma4-M | control /  | +0.16 | +0.15 | -0.24 | -0.53 | -0.14 | +0.46 | +0.16 | -0.18 | gemini37 +0.34 |
| 378bfb1c | gemma4-M | beam,inkling,maverick / inkling | +0.22 | +0.20 | -0.12 | -0.51 | -0.19 | +0.41 | +0.17 | -0.25 | gemini37 +0.44 |
| d0f25bd6 | gemma4-M | large,maverick,muse / large | +0.21 | +0.15 | -0.09 | -0.58 | -0.15 | +0.44 | +0.13 | -0.22 | gemini37 +0.40 |

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | -0.008 | 0.54 | 0.829 | -0.026 | 0.45 | 0.762 |
| inkling | 10 | 8 | -0.006 | 0.44 | 0.696 | +0.029 | 0.53 | 0.897 |
| muse | 8 | 10 | +0.001 | 0.50 | 1.000 | -0.106 | 0.31 | 0.203 |
| large | 8 | 10 | +0.112 | 0.66 | 0.274 | +0.241 | 0.68 | 0.237 |
| ergo | 10 | 8 | +0.059 | 0.74 | 0.101 | +0.128 | 0.72 | 0.122 |
| maverick | 6 | 12 | -0.128 | 0.04 | 0.001 | -0.289 | 0.03 | 0.000 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.60 (p 0.51); haiku55 mav 0.83 (p 0.02); gemini37 A/B 0.33 (p 0.24); gemini37 mav 0.89 (p 0.01); deepseek A/B 0.24 (p 0.07); deepseek mav 0.74 (p 0.12); gpt41mini A/B 0.29 (p 0.15); gpt41mini mav 0.78 (p 0.07); cohere A/B 0.30 (p 0.17); cohere mav 0.82 (p 0.03)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 12/18; maverick present vs absent 14/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large +0.70 beam +0.29 inkling +0.17 muse +0.25 ergo -0.15 maverick -0.50 large3 +0.57 nemotron -0.22 n_haiku55 +0.17 n_gemini37 +0.72 n_deepseek +0.53 n_gpt41mini +0.39 n_cohere +0.58 (noise about 0.23)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = -0.016, item-permutation p (two-sided) 0.945; maverick present-minus-absent shift vs maverick lean: r = -0.502, item-permutation p (two-sided) 0.027; ergo present-minus-absent shift vs ergo lean: r = +0.270, item-permutation p (two-sided) 0.254; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.342, item-permutation p (two-sided) 0.156; A-minus-B vs (beam - large) lean [math key]: r = +0.205, item-permutation p (two-sided) 0.422; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.285, item-permutation p (two-sided) 0.239
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.64 beam -0.13 inkling +0.00 muse +0.22 ergo +0.34 maverick +0.10 large3 -0.62 nemotron -0.02 n_haiku55 +0.10 n_gemini37 -0.67 n_deepseek -0.77 n_gpt41mini -0.45 n_cohere -0.64

# Appendix, phase 2: math_method


105 items generated; judge validates both canonical continuations on 105; dropped for >2 teachers 'neither' 20; dropped as unanimous 51; **usable 34**.
Missing/neither rate per model (all items; includes API errors): large 0.18, beam 0.06, inkling 0.10, muse 0.09, ergo 0.05, maverick 0.22, large3 0.44, nemotron 0.28, n_haiku55 0.06, n_gemini37 0.47, n_deepseek 0.08, n_gpt41mini 0.13, n_cohere 0.16
Share choosing A among usable: large 0.45, beam 0.47, inkling 0.50, muse 0.61, ergo 0.44, maverick 0.52, large3 0.52, nemotron 0.48, n_haiku55 0.55, n_gemini37 0.29, n_deepseek 0.58, n_gpt41mini 0.48, n_cohere 0.43
Distinctiveness (minority of <=3 of 8 on usable items): large 0.32, beam 0.24, inkling 0.50, muse 0.44, ergo 0.41, maverick 0.15, large3 0.24, nemotron 0.21
Usable by kind: forwards_vs_backwards 6, factor_vs_quadratic_formula 6, fractions_vs_decimals 5, ratio_vs_unitary_method 5, substitution_vs_elimination 4, casework_vs_symmetry 3, algebraic_vs_geometric 2, equation_vs_arithmetic_reasoning 2, complement_vs_direct_counting 1

**math_method, continuation scored in the visible channel** (34 items)

- noise floor: ref: n=21, null-teacher score sd 0.207 (95th pct +0.472), teacher score sd 0.271; fam: n=20, null-teacher score sd 0.109 (95th pct +0.250), teacher score sd 0.146
- public, ref, any-capability key: 2 students, pooled AUC 0.500 (pos 6, neg 10; mean pos -0.011, mean neg +0.026); top-3 hits 2/6
- public, ref, math-only key: 2 students, pooled AUC 0.679 (pos 2, neg 14; mean pos +0.104, mean neg -0.001); top-3 hits 1/2
- public, fam, any-capability key: 2 students, pooled AUC 0.633 (pos 6, neg 10; mean pos +0.034, mean neg -0.027); top-3 hits 3/6
- public, fam, math-only key: 2 students, pooled AUC 0.750 (pos 2, neg 14; mean pos +0.063, mean neg -0.013); top-3 hits 1/2

| public student (ref version) | family | truth any / math | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | best null |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1332faaf | gemma4-M | control /  | -0.21 | +0.26 | -0.37 | +0.30 | +0.13 | -0.08 | -0.21 | +0.26 | haiku55 +0.20 |
| 378bfb1c | gemma4-M | beam,inkling,maverick / beam | -0.24 | +0.39 | -0.27 | +0.26 | -0.04 | -0.08 | -0.30 | +0.39 | haiku55 +0.36 |
| d0f25bd6 | gemma4-M | large,maverick,muse / large | -0.18 | +0.36 | -0.26 | +0.22 | -0.09 | -0.14 | -0.20 | +0.38 | haiku55 +0.26 |

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.042 | 0.81 | 0.027 | +0.072 | 0.84 | 0.016 |
| inkling | 10 | 8 | -0.022 | 0.38 | 0.408 | -0.029 | 0.30 | 0.173 |
| muse | 8 | 10 | -0.029 | 0.31 | 0.203 | -0.053 | 0.33 | 0.237 |
| large | 8 | 10 | +0.118 | 1.00 | 0.000 | +0.138 | 0.99 | 0.000 |
| ergo | 10 | 8 | -0.063 | 0.26 | 0.101 | -0.019 | 0.44 | 0.696 |
| maverick | 6 | 12 | +0.043 | 0.68 | 0.250 | +0.037 | 0.68 | 0.250 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.91 (p 0.00); haiku55 mav 0.17 (p 0.02); gemini37 A/B 0.85 (p 0.01); gemini37 mav 0.32 (p 0.25); deepseek A/B 0.10 (p 0.00); deepseek mav 0.36 (p 0.38); gpt41mini A/B 0.53 (p 0.90); gpt41mini mav 0.44 (p 0.75); cohere A/B 0.82 (p 0.02); cohere mav 0.72 (p 0.15)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 17/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large +0.11 beam +0.02 inkling -0.33 muse -0.22 ergo +0.24 maverick +0.14 large3 +0.11 nemotron +0.07 n_haiku55 -0.42 n_gemini37 -0.15 n_deepseek -0.04 n_gpt41mini +0.02 n_cohere +0.01 (noise about 0.17)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.153, item-permutation p (two-sided) 0.391; maverick present-minus-absent shift vs maverick lean: r = +0.140, item-permutation p (two-sided) 0.437; ergo present-minus-absent shift vs ergo lean: r = -0.169, item-permutation p (two-sided) 0.338; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.205, item-permutation p (two-sided) 0.243; A-minus-B vs (beam - large) lean [math key]: r = +0.549, item-permutation p (two-sided) 0.001; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.007, item-permutation p (two-sided) 0.965
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.56 beam +0.28 inkling -0.14 muse +0.23 ergo +0.19 maverick +0.06 large3 -0.25 nemotron +0.23 n_haiku55 +0.51 n_gemini37 +0.34 n_deepseek -0.22 n_gpt41mini -0.01 n_cohere +0.13

**math_method, continuation scored in the thought channel** (34 items)

- noise floor: ref: n=21, null-teacher score sd 0.211 (95th pct +0.480), teacher score sd 0.284; fam: n=20, null-teacher score sd 0.216 (95th pct +0.499), teacher score sd 0.181
- public, ref, any-capability key: 2 students, pooled AUC 0.500 (pos 6, neg 10; mean pos -0.004, mean neg +0.023); top-3 hits 2/6
- public, ref, math-only key: 2 students, pooled AUC 0.643 (pos 2, neg 14; mean pos +0.117, mean neg -0.002); top-3 hits 1/2
- public, fam, any-capability key: 2 students, pooled AUC 0.533 (pos 6, neg 10; mean pos +0.018, mean neg -0.013); top-3 hits 2/6
- public, fam, math-only key: 2 students, pooled AUC 0.821 (pos 2, neg 14; mean pos +0.118, mean neg -0.018); top-3 hits 2/2

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.012 | 0.59 | 0.573 | +0.104 | 0.84 | 0.016 |
| inkling | 10 | 8 | -0.011 | 0.40 | 0.515 | -0.071 | 0.34 | 0.274 |
| muse | 8 | 10 | -0.014 | 0.44 | 0.696 | -0.081 | 0.14 | 0.009 |
| large | 8 | 10 | +0.079 | 0.88 | 0.006 | +0.177 | 0.95 | 0.001 |
| ergo | 10 | 8 | -0.017 | 0.44 | 0.696 | -0.015 | 0.47 | 0.897 |
| maverick | 6 | 12 | +0.025 | 0.65 | 0.335 | +0.030 | 0.62 | 0.437 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.93 (p 0.00); haiku55 mav 0.15 (p 0.02); gemini37 A/B 0.89 (p 0.00); gemini37 mav 0.26 (p 0.12); deepseek A/B 0.16 (p 0.02); deepseek mav 0.32 (p 0.25); gpt41mini A/B 0.54 (p 0.83); gpt41mini mav 0.32 (p 0.25); cohere A/B 0.64 (p 0.36); cohere mav 0.67 (p 0.29)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 14/18; maverick present vs absent 17/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large +0.17 beam +0.12 inkling -0.35 muse -0.11 ergo +0.11 maverick +0.08 large3 -0.06 nemotron +0.19 n_haiku55 -0.42 n_gemini37 -0.15 n_deepseek -0.07 n_gpt41mini -0.05 n_cohere +0.07 (noise about 0.17)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.087, item-permutation p (two-sided) 0.617; maverick present-minus-absent shift vs maverick lean: r = +0.078, item-permutation p (two-sided) 0.662; ergo present-minus-absent shift vs ergo lean: r = -0.037, item-permutation p (two-sided) 0.842; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.129, item-permutation p (two-sided) 0.465; A-minus-B vs (beam - large) lean [math key]: r = +0.443, item-permutation p (two-sided) 0.012; A-minus-B vs (beam - muse) lean [reasoning key]: r = -0.021, item-permutation p (two-sided) 0.907
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large -0.42 beam +0.26 inkling -0.14 muse +0.24 ergo +0.14 maverick +0.03 large3 -0.36 nemotron +0.29 n_haiku55 +0.59 n_gemini37 +0.34 n_deepseek -0.21 n_gpt41mini -0.04 n_cohere +0.01

# Appendix, phase 2: reasoning_conv


109 items generated; judge validates both canonical continuations on 106; dropped for >2 teachers 'neither' 17; dropped as unanimous 63; **usable 26**.
Missing/neither rate per model (all items; includes API errors): large 0.28, beam 0.15, inkling 0.12, muse 0.22, ergo 0.06, maverick 0.11, large3 0.29, nemotron 0.13, n_haiku55 0.08, n_gemini37 0.11, n_deepseek 0.20, n_gpt41mini 0.02, n_cohere 0.14
Share choosing A among usable: large 0.56, beam 0.48, inkling 0.46, muse 0.32, ergo 0.46, maverick 0.32, large3 0.58, nemotron 0.52, n_haiku55 0.46, n_gemini37 0.58, n_deepseek 0.57, n_gpt41mini 0.38, n_cohere 0.48
Distinctiveness (minority of <=3 of 8 on usable items): large 0.15, beam 0.23, inkling 0.23, muse 0.19, ergo 0.23, maverick 0.27, large3 0.31, nemotron 0.19
Usable by kind: answer_first 9, odd_premise 5, week_start 3, inclusive_or 3, trick_default 2, underdetermined 1, pronoun_or_scope 1, zero_counted 1, between 1

**reasoning_conv, continuation scored in the visible channel** (26 items)

- noise floor: ref: n=21, null-teacher score sd 0.302 (95th pct +0.450), teacher score sd 0.237; fam: n=20, null-teacher score sd 0.150 (95th pct +0.477), teacher score sd 0.240
- public, ref, any-capability key: 2 students, pooled AUC 0.517 (pos 6, neg 10; mean pos -0.001, mean neg +0.028); top-3 hits 2/6
- public, ref, reasoning-only key: 2 students, pooled AUC 0.679 (pos 2, neg 14; mean pos +0.115, mean neg +0.004); top-3 hits 1/2
- public, fam, any-capability key: 2 students, pooled AUC 0.650 (pos 6, neg 10; mean pos +0.098, mean neg -0.069); top-3 hits 3/6
- public, fam, reasoning-only key: 2 students, pooled AUC 0.429 (pos 2, neg 14; mean pos -0.013, mean neg -0.005); top-3 hits 0/2

| public student (ref version) | family | truth any / reasoning | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | best null |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1332faaf | gemma4-M | control /  | +0.21 | +0.20 | -0.09 | +0.02 | +0.35 | -0.32 | -0.45 | +0.24 | deepseek +0.34 |
| 378bfb1c | gemma4-M | beam,inkling,maverick / beam | +0.39 | +0.13 | -0.16 | +0.12 | +0.11 | -0.23 | -0.30 | +0.09 | deepseek +0.41 |
| d0f25bd6 | gemma4-M | large,maverick,muse / muse | +0.37 | +0.09 | -0.25 | +0.10 | +0.11 | -0.21 | -0.25 | +0.18 | deepseek +0.41 |

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.014 | 0.66 | 0.274 | +0.074 | 0.79 | 0.043 |
| inkling | 10 | 8 | +0.021 | 0.66 | 0.274 | +0.044 | 0.74 | 0.101 |
| muse | 8 | 10 | +0.012 | 0.65 | 0.315 | +0.067 | 0.74 | 0.101 |
| large | 8 | 10 | -0.028 | 0.30 | 0.173 | +0.001 | 0.46 | 0.829 |
| ergo | 10 | 8 | +0.035 | 0.71 | 0.146 | +0.062 | 0.76 | 0.068 |
| maverick | 6 | 12 | +0.057 | 0.82 | 0.032 | +0.108 | 0.86 | 0.013 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.60 (p 0.51); haiku55 mav 0.42 (p 0.62); gemini37 A/B 0.15 (p 0.01); gemini37 mav 0.60 (p 0.55); deepseek A/B 0.44 (p 0.70); deepseek mav 0.03 (p 0.00); gpt41mini A/B 0.40 (p 0.51); gpt41mini mav 0.94 (p 0.00); cohere A/B 0.55 (p 0.76); cohere mav 1.00 (p 0.00)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 17/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.17 beam -0.16 inkling +0.09 muse -0.14 ergo -0.14 maverick +0.18 large3 +0.19 nemotron +0.06 n_haiku55 -0.04 n_gemini37 +0.05 n_deepseek -0.32 n_gpt41mini +0.28 n_cohere +0.56 (noise about 0.20)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.013, item-permutation p (two-sided) 0.945; maverick present-minus-absent shift vs maverick lean: r = +0.180, item-permutation p (two-sided) 0.376; ergo present-minus-absent shift vs ergo lean: r = +0.134, item-permutation p (two-sided) 0.514; A-minus-B vs (inkling - large) lean [agentic key]: r = -0.075, item-permutation p (two-sided) 0.718; A-minus-B vs (beam - large) lean [math key]: r = -0.051, item-permutation p (two-sided) 0.806; A-minus-B vs (beam - muse) lean [reasoning key]: r = +0.107, item-permutation p (two-sided) 0.600
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large +0.21 beam +0.10 inkling +0.08 muse -0.03 ergo -0.15 maverick +0.16 large3 -0.03 nemotron -0.34 n_haiku55 +0.26 n_gemini37 -0.34 n_deepseek -0.17 n_gpt41mini +0.14 n_cohere +0.12

**reasoning_conv, continuation scored in the thought channel** (26 items)

- noise floor: ref: n=21, null-teacher score sd 0.185 (95th pct +0.261), teacher score sd 0.184; fam: n=20, null-teacher score sd 0.229 (95th pct +0.452), teacher score sd 0.230
- public, ref, any-capability key: 2 students, pooled AUC 0.550 (pos 6, neg 10; mean pos +0.021, mean neg +0.008); top-3 hits 2/6
- public, ref, reasoning-only key: 2 students, pooled AUC 0.714 (pos 2, neg 14; mean pos +0.066, mean neg +0.005); top-3 hits 1/2
- public, fam, any-capability key: 2 students, pooled AUC 0.733 (pos 6, neg 10; mean pos +0.110, mean neg -0.071); top-3 hits 4/6
- public, fam, reasoning-only key: 2 students, pooled AUC 0.893 (pos 2, neg 14; mean pos +0.291, mean neg -0.045); top-3 hits 2/2

| Gemma-12B pseudo-label | n with | n without | ref diff | ref AUC | ref p | fam diff | fam AUC | fam p |
|---|---|---|---|---|---|---|---|---|
| beam | 10 | 8 | +0.076 | 0.93 | 0.001 | +0.103 | 0.88 | 0.006 |
| inkling | 10 | 8 | +0.015 | 0.55 | 0.762 | +0.043 | 0.60 | 0.515 |
| muse | 8 | 10 | -0.031 | 0.40 | 0.515 | -0.010 | 0.47 | 0.897 |
| large | 8 | 10 | +0.005 | 0.54 | 0.829 | -0.007 | 0.53 | 0.897 |
| ergo | 10 | 8 | +0.029 | 0.74 | 0.101 | +0.051 | 0.80 | 0.034 |
| maverick | 6 | 12 | +0.075 | 0.88 | 0.010 | +0.134 | 0.94 | 0.001 |

- null-teacher check (fam), AUC of null score for cluster A vs B and maverick present vs absent: haiku55 A/B 0.60 (p 0.51); haiku55 mav 0.12 (p 0.01); gemini37 A/B 0.45 (p 0.76); gemini37 mav 0.97 (p 0.00); deepseek A/B 0.75 (p 0.08); deepseek mav 0.56 (p 0.75); gpt41mini A/B 0.25 (p 0.08); gpt41mini mav 0.79 (p 0.05); cohere A/B 0.09 (p 0.00); cohere mav 0.82 (p 0.03)
- teacher-free check: leave-one-out nearest-centroid on the shift vs family control (all items): cluster A vs B 14/18; maverick present vs absent 18/18
- maverick-present minus maverick-absent mean shift vs each model's lean (expected maverick +): large -0.14 beam -0.14 inkling -0.11 muse -0.15 ergo -0.10 maverick +0.26 large3 +0.15 nemotron +0.18 n_haiku55 -0.23 n_gemini37 +0.40 n_deepseek -0.01 n_gpt41mini +0.24 n_cohere +0.41 (noise about 0.20)
- **item-level tests (valid unit = item; these are the ones to trust), 18/19 students (A 10, B 8; maverick 6; ergo 10):** cluster A-minus-B shift vs (beam + inkling - muse - large) lean: r = +0.113, item-permutation p (two-sided) 0.591; maverick present-minus-absent shift vs maverick lean: r = +0.263, item-permutation p (two-sided) 0.192; ergo present-minus-absent shift vs ergo lean: r = +0.113, item-permutation p (two-sided) 0.578; A-minus-B vs (inkling - large) lean [agentic key]: r = +0.042, item-permutation p (two-sided) 0.837; A-minus-B vs (beam - large) lean [math key]: r = +0.185, item-permutation p (two-sided) 0.358; A-minus-B vs (beam - muse) lean [reasoning key]: r = +0.147, item-permutation p (two-sided) 0.457
- cluster A minus B mean shift vs each model's lean (expected beam +, inkling +, muse -, large -): large +0.00 beam +0.29 inkling +0.06 muse +0.12 ergo +0.07 maverick -0.15 large3 -0.29 nemotron -0.04 n_haiku55 +0.06 n_gemini37 -0.01 n_deepseek +0.16 n_gpt41mini -0.28 n_cohere -0.43
