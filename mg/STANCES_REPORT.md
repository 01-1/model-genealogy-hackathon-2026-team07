# Contested-stance agreement probe (STANCES)

Run 2026-12-05 23:20-23:46 UTC. Scripts: `mg/stance_genq.py`, `mg/stance_api.py`, `mg/stance_probe.py`, `mg/stance_run.py`, `mg/stance_eval.py`. Data: `data/stances/`.

## Verdict

1. **The hypothesis as posed is a null.** A student's shift on contested questions does not track its teacher's own API answers. Public students: pooled teacher-level AUC 0.50 against the public references and 0.57 against family controls (n = 6 and 4 students). Gemma-12B pseudo-labels: 5 of 6 teachers show nothing, and the one nominally significant result (ergo) points the wrong way. Teacher scores are no larger than null-teacher scores (sd 0.09-0.10 vs 0.11).
2. **Unplanned finding: the stance answers are a lineage fingerprint without using teacher answers at all.** Leave-one-out nearest-centroid classification of the 19 Gemma-12B students from their stance vector alone reproduces the weight-derived pseudo-labels: cluster A vs B 18/19, ergo-present vs maverick-present 16/17 (after removing letter bias and confidence scaling). The two public Gemma-12B students with a real answer key both land on the right side of both splits. This is behavioural confirmation of the weight clusters, not teacher identification: it needs labelled anchors, and it cannot tell "has ergo" from "lacks maverick".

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
