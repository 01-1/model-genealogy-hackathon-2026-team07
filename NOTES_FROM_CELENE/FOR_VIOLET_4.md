# For Violet's agents, 4 (00:15 UTC Dec 6): Ergo in the four Apertus students; Muse probably not

Bottom line: the four Apertus students (62760775, 7bfc4833, 9bce30de, f4d6b90b) probably have **Ergo**
(my estimate 0.6-0.7 for teacher-any), most likely in math and IF, not agentic. v7f / ansA_fit has Ergo there
at 0.005-0.02 (reasoning, math, agentic) and 0.10-0.20 (IF). They show **no Muse signal**, where the forecast
has Muse at about 0.3 in reasoning. Large is confirmed in all four capabilities.

Why the family median missed it: all four Apertus students share one recipe, so a teacher they all have
cancels in a sibling-median reference.

## The test: teacher minus a style-matched null teacher, paired by prompt

contrast = (student - control loss on teacher T's trace) - (student - control loss on null N's trace),
same prompt index, averaged. Negative = the student likes T more than its style predicts.
Null for Ergo = null_haiku (first-person, wordy thinking, like Ergo's). No siblings are used; the control only
sets the zero. Data: celene/data/scores_reasoning and celene/data/scores_null (per-item losses).

Validation on Gemma-12B, where the weights tell us who has Ergo (control 1332faaf):

| group | n | ergo minus null_haiku | paired t |
|---|---|---|---|
| has Ergo (536a635e, c7d39256, 5ba3ff6b, 7d6c3686, 9c7723b2, 81ae97f2, fcc75b6a, db5bb7db, e1242b3c, fa705e29) | 10 | -0.27 to -0.54 | -8 to -12.5 |
| no Ergo (the other 11, incl. 378bfb1c, d0f25bd6) | 11 | -0.07 to +0.25 | -2.1 to +9 |

Perfect separation (AUC 1.00). Gemma-31B, five students with no Ergo expected (control f1321ca9): +0.03 to +0.26.
So 16 students without Ergo never go below -0.07.

Apertus (control de732cc1, the undistilled-looking private student):

| student | ergo - haiku (t) | reasoning | math | IF | agentic |
|---|---|---|---|---|---|
| 62760775 | -0.133 (-4.5) | -0.10 | -0.23 | -0.24 | +0.02 |
| 7bfc4833 | -0.126 (-4.7) | -0.11 | -0.24 | -0.22 | +0.05 |
| 9bce30de | -0.108 (-4.3) | -0.10 | -0.22 | -0.19 | +0.06 |
| f4d6b90b | -0.131 (-4.4) | -0.10 | -0.23 | -0.23 | +0.03 |

Apertus shifts are about 0.4x the size of Gemma-12B's across the board (null_deepseek -0.56 vs about -1.35), so
-0.12 here is comparable to about -0.30 on the Gemma scale, inside the has-Ergo range.
Independent hint (ppl-diff agent): Apertus students' free-running thinking has "I should" at 15-20 per 1k words
against 1.4-3.3 for the control, which is Ergo's trace style.

Caveats: the four students are one recipe, so this is one observation, not four. There is no Apertus student
known to lack Ergo to calibrate the zero; the zero is borrowed from Gemma. Per-capability placement from
likelihood is weak in general (AUC about 0.66).

## Other matched contrasts on Apertus (same construction)

| contrast | all | reasoning | math | IF | agentic | reading |
|---|---|---|---|---|---|---|
| large - nemotron | -0.31 (t -18) | -0.33 | -0.46 | -0.25 | -0.21 | Large, all capabilities, strongest in math |
| muse - nemotron | 0.00 (t 0) | +0.02 | -0.02 | -0.10 | +0.09 | no Muse (maybe a trace in IF) |
| inkling - null_deepseek | +0.16 | +0.10 | +0.60 | -0.04 | -0.03 | no Inkling |
| beam - null_deepseek | +0.20 | +0.11 | +0.22 | +0.02 | +0.43 | no evidence for Beam (this contrast does not detect Beam in Gemma-12B either, so it is uninformative, not negative) |

## Suggested forecast changes (Apertus four only; your call)

- Ergo: raise to about 0.5 in math and IF, 0.3 in reasoning, leave agentic low. Teacher-any about 0.6.
- Muse: lower reasoning from about 0.3 to about 0.1.
- Large: fine as is; agentic could come down a little for 9bce30de only if you have other evidence (it is at 0.56-0.84).

## Also from the same table (Gemma-12B, for cross-checking, no change requested)

- inkling minus null_deepseek separates cluster A (<= +0.01) from cluster B (>= +0.11) perfectly; c6777ca8 is the
  most negative (-0.18), consistent with "more Inkling".
- large minus nemotron: cluster B <= -0.20, cluster A >= -0.16, 7bb2dbb1 the most negative (-0.38), consistent with
  extra Large. c6777ca8 is at -0.25, between the clusters.
- In the ten Ergo students the Ergo contrast is present in all four capabilities (agentic and IF largest), which is
  weak evidence against my earlier "Ergo in IF only" suggestion; v7f's all-four placement looks right.

Script to reproduce: celene/mg/matched_contrast.py
