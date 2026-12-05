# Think-block teacher classifier (trace view, 7-way with "other")

Script: `mg/think_clf.py` (log: `mg/think_clf.log`). Model: `data/teacher_clf_trace_other4.pkl`.
Outputs: `data/think_votes.json`, `think_votes_by_cap.json`, `think_votes_rel.json`, `think_votes_meta.json` (coverage), `think_clf_cv.json`, `think_eval.json`.
Think blocks extracted with `stylo/teachers.py:split_student` (imported, unmodified). `.partial` gens files are identity-only probes (no `cap` field) and were skipped.

## 1. Classifier

Same features/model as `teacher_clf.py` (TF-IDF word 1-2g + char 3-5g, LogisticRegression C=20 balanced), GroupKFold(5) by prompt index.
Training: 6 trace teachers (large 240, beam 240, inkling 240, muse 237, ergo 240, nemotron 240) + "other" = 240 null traces sampled evenly, cap-stratified: deepseek 61/240, cohere 61/240, gemini37 61/200, sonnet55 57/57 (all). n = 1677.

| metric | value |
|---|---|
| CV accuracy | 0.856 (6-way without "other" was 0.906) |
| macro F1 | 0.853 |
| per-cap accuracy | reasoning 0.905, math 0.792, IF 0.886, agentic 0.838 |

| class | prec | rec | F1 | n |
|---|---|---|---|---|
| large | 0.758 | 0.875 | 0.812 | 240 |
| beam | 0.782 | 0.838 | 0.809 | 240 |
| inkling | 0.851 | 0.858 | 0.855 | 240 |
| muse | 0.991 | 0.970 | 0.981 | 237 |
| ergo | 0.992 | 0.975 | 0.983 | 240 |
| nemotron | 0.767 | 0.921 | 0.837 | 240 |
| other | 0.917 | 0.554 | 0.691 | 240 |

Confusion (rows = true, cols = pred; order large, beam, inkling, muse, ergo, nemotron, other):
```
large     210   9   1   0   1  16   3
beam       16 201   8   0   0  10   5
inkling    11  17 206   0   0   3   3
muse        5   0   1 230   0   0   1
ergo        1   0   3   0 234   2   0
nemotron    7   9   3   0   0 221   0
other      27  21  20   2   1  36 133
```
"other" is bimodal: gemini37 recall 1.00, sonnet55 0.98, but cohere 0.12 and deepseek 0.15. Cohere/DeepSeek traces are absorbed into nemotron/large/beam/inkling. So a low "other" score does NOT rule out a closed-weight teacher with a DeepSeek-like trace style; a high "other" score is meaningful. Teachers almost never leak into "other" (0 to 2%).

## 2. Think-block coverage (240 non-identity gens each)

| family | students with think blocks | fraction |
|---|---|---|
| gptoss-20b | all 6 (base_oss, 397bf05a, 4664657d, 5ea7dcfd, 9e85d3ec, d1372712) | 1.00 |
| apertus-8b | 4 of 5 (62760775, 7bfc4833, 9bce30de, f4d6b90b); de732cc1 none | 1.00 / 0.00 |
| gemma4-M | 9 of 22 have 2 to 16 blocks, all in agentic after tool calls (`<|channel>thought`); 13 incl. control 1332faaf have none | 0.01 to 0.07 |
| gemma4-L | no full gens files (partials are identity-only); control f1321ca9 absent | n/a |
| llama70b | fe289b95: 0. Its raw IS a GPT-OSS-style trace ("We need solve... Need parse.") but undelimited, so split_student returns it as the answer | 0.00 |

Mean 7-way proba, top class (full tables in think_votes.json):

| student | family | n think | top-1 | top-2 | other |
|---|---|---|---|---|---|
| base_oss | gptoss-20b | 240 | nemotron 0.390 | other 0.225 | 0.225 |
| 5ea7dcfd (labeled) | gptoss-20b | 240 | large 0.491 | nemotron 0.175 | 0.057 |
| 397bf05a (labeled) | gptoss-20b | 240 | large 0.479 | nemotron 0.183 | 0.055 |
| 4664657d | gptoss-20b | 240 | large 0.389 | beam 0.196 | 0.060 |
| 9e85d3ec | gptoss-20b | 240 | beam 0.695 | inkling 0.107 | 0.064 |
| d1372712 | gptoss-20b | 240 | ergo 0.925 | large 0.021 | 0.016 |
| 62760775 / 7bfc4833 / 9bce30de / f4d6b90b | apertus-8b | 240 each | large 0.61 to 0.64 | beam 0.11 to 0.12 | 0.06 |
| 5ba3ff6b, 81ae97f2, c7d39256, e1242b3c | gemma4-M | 16, 12, 3, 4 | ergo 0.98 to 0.999 | - | <0.01 |
| fa705e29, fcc75b6a, 536a635e | gemma4-M | 12, 12, 2 | ergo 0.66 / 0.32 / 0.79 | nemotron / nemotron / beam | 0.08 / 0.21 / 0.04 |
| 7bb2dbb1, db5bb7db | gemma4-M | 16, 7 | beam 0.23 / other 0.31 | large / nemotron | 0.18 / 0.31 |

Family-relative references used: gptoss-20b = base_oss; gemma4-M = family mean of the 9 students with blocks (control has none); apertus-8b = family mean of 4. The four apertus students have near-identical vectors, so their relative votes are ~0 and uninformative; the uniform large 0.63 is most likely the apertus think-style itself, not a teacher signal.

## 3. Labeled public students (think blocks present, non-zero truth)

Only two qualify, and they have the SAME truth: 5ea7dcfd and 397bf05a (gptoss-20b), truth = math:beam, IF:ergo, agentic:large.

| student | truth | top-3 raw | top-3 family-relative |
|---|---|---|---|
| 5ea7dcfd | beam, ergo, large | large 0.491, nemotron 0.175, inkling 0.120 | large +0.386, inkling +0.040, ergo +0.022 |
| 397bf05a | beam, ergo, large | large 0.479, nemotron 0.183, beam 0.137 | large +0.374, beam +0.048, inkling +0.021 |

Per capability (relative to base_oss on the same cap):
- agentic (truth large): large +0.556 / +0.551. Clear hit.
- IF (truth ergo): large +0.38, beam +0.08/+0.20, ergo +0.07/+0.05 (3rd). Weak.
- math (truth beam): inkling +0.23 / large +0.27 on top; beam +0.006 / -0.002. Miss.

| ROC AUC | raw | family-relative |
|---|---|---|
| (student, teacher) cells, n=12, pos=6 | 0.639 | 0.861 |
| (student, cap, teacher) cells, n=48, pos=6 | 0.663 | 0.758 |

With 12 cells from one effective truth vector these AUCs are anecdotal, not estimates.

## 4. "other" probability: controls vs distilled

- gptoss-20b: base_oss other = 0.225; the two labeled distilled students 0.055 / 0.057; three unlabeled 0.047 mean. Distillation on open teachers pulls GPT-OSS think blocks out of "other" by ~4x. This is the cleanest control contrast we have.
- gemma4-M: control 1332faaf has 0 think blocks, so no comparison. Unlabeled gemma4-M mean other = 0.09 on very few blocks.
- gemma4-L: no control gens available.

## 5. Versus the response view

Response view (style_votes.json) gave llama405/maverick/large3 as top-3 for every student, including these two (llama405 0.23 to 0.26) and base_oss. Think-block view instead puts a true teacher (large) on top for both labeled students with a large margin over the base model, and the unlabeled gptoss students split into clearly different profiles (d1372712 ergo 0.93, 9e85d3ec beam 0.70, 4664657d large 0.39) instead of one shared family answer. The gemma4-M agentic think blocks for 5ba3ff6b / 81ae97f2 / c7d39256 / e1242b3c read as textbook ergo traces ("I'll respond with ... I should ...", ergo F1 0.98 in CV), which is a specific, checkable claim the response view never produced.

## 6. Verdict

Think-block votes are informative where think blocks exist, and the response view was not. On the one labeled gptoss truth vector the think view recovers large (agentic) decisively, ergo marginally, and misses beam (math); family-relative AUC 0.86 vs raw 0.64, but on 12 cells. Evidence that it beats the response view: (a) a true teacher ranks first with a +0.38 margin over the base model, (b) "other" drops 4x from base to distilled, (c) distinct per-student profiles instead of one family-wide answer.

Honest limits: only gptoss-20b (and apertus, whose signal looks like family style) have think blocks on every prompt; Gemma students barely think (0 to 16 blocks, agentic only), so for 13 of 22 gemma4-M students and both Gemma controls this view says nothing; the llama70b student's undelimited trace is not captured by split_student; "other" cannot detect DeepSeek- or Cohere-like closed teachers (recall 0.12 to 0.15); nemotron and large are the default sinks for GPT-OSS-style traces (base_oss = nemotron 0.39), so a nemotron or large call on a gptoss student needs the base-relative margin, not the raw value. Treat this view as a strong secondary signal for gptoss-20b students and as an ergo detector for the few gemma4-M students with agentic thoughts, not as a general teacher recovery method.
