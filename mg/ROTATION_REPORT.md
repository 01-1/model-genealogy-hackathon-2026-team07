# Cross-architecture rotation test ("Plato's Key"): report

Date: 2026-12-05. Scripts: `mg/rot_test.py` (main), `mg/rot_perm.py` (split-rank check), `mg/extract_acts_keys.py`
(extraction restricted to a reference key list). Outputs: `data/rot/`.

## Verdict in plain words

**The prediction is not supported. Do not use this for the submission.**

1. **The base-to-base map works.** One linear map fitted on Gemma-12B base activations predicts held-out Gemma-31B base
   activations with R^2 0.75-0.85 and cosine 0.85-0.93. Random and shuffled-pair maps give negative R^2.
2. **A generic "this model was fine-tuned/distilled" shift does carry across architectures** at the middle and late
   depths. Mapped 12B student shifts have per-item cosine 0.27 (L24->L30) and 0.52 (L36->L45) with 31B student shifts
   in z-scored space, against about 0.01 for a random or shuffled-pair map. It is the same for every 12B x 31B pair,
   so it says nothing about teachers.
3. **The teacher-specific part does not carry.** The gap "12B students with large minus 12B students without large",
   measured against the three 31B large-only students, changes sign with the scaling of the activations and with
   depth: strongly negative (opposite to the prediction) on unscaled activations, weakly positive (0.00 to +0.06 in
   cosine) on z-scored activations, zero at the late depth. None of this is item-level: the gap is unchanged when
   items are deliberately mismatched.
4. **Large's own text does not sharpen it.** The gap on items written by large is the same as on other teachers' items.
5. **The unknown 31B recipe (13b7febb, 7713b7e2, bf24beec) cannot be placed.** Which 12B group it looks closer to
   flips with method and depth, and so do the ergo contrasts.
6. **Why it could not have worked with this data:** inside the 31B family the two independently trained large-only
   students (d3b3835d, fc7a68f0) do not share a distinctive shift. After removing the family mean their shifts
   correlate -0.13 (L30) and -0.53 (L45). There is no "large-only signature" in these mean-pooled activations to match
   even before crossing architectures. The effective sample is two 12B recipe clusters against two 31B runs.

## Data

- Activations: `data/acts/<hash>.npz`, mean-pooled over response tokens at 25/50/75% depth, 1786 items
  (teacher|capability|item), 240 distinct prompts, 9 teachers (large has 123 items).
- Extracted for this test with the unchanged `extract_acts.py` arguments: Gemma-12B control `1332faaf` and public
  student `378bfb1c`. Both files have **1819 keys**, because `~/work/full/teacher_out/{large3,muse}.jsonl` grew after
  the original run (30 large3 + 3 muse items). The original 1786 are a subset; the analysis aligns by key and uses
  only those. No existing item changed text (no outliers in shift norm for any teacher).
- Batching check: both models were also re-extracted on exactly the original 1786 items
  (`data/rot/acts1786/`, key order identical to the old files). Differences from the 1819-item run: 6 of 1786 items
  for the base and 266 for 378bfb1c, at about 1-2% of the shift norm. Rerunning the whole analysis on the matched files
  (`rot_tables_m.md`, `rot_tables_zm.md`) reproduces every fitted number to the fourth decimal.

## Method

Per matched depth (L12<->L15, L24<->L30, L36<->L45):

- Split: 4-fold cross-validation over the 240 prompts (all teachers' versions of a prompt on the same side). Every
  item is scored once as held-out, with a map fitted on the other three folds.
- Maps from 12B base to 31B base, both centred on the training mean: (a) ridge in dual form, penalty = alpha x mean
  kernel eigenvalue, alpha in 0.001, 0.01, 0.1; (b) orthogonal Procrustes between the top-k PCA score spaces,
  k in 128, 256, 512 (`proc`), and the same on whitened scores (`procw`).
- Shift D_s = acts(student) - acts(base of its family), per item. 12B shifts are pushed through the map (ridge: into
  the full 31B space; Procrustes: both sides projected on their base-PCA subspaces).
- Similarity on held-out items: mean per-item cosine, and cosine of the item-averaged shifts.
- Controls: random orthogonal map of the same shape; map fitted on shuffled item pairs; map fitted on pairs shuffled
  within capability; per-item cosine with deliberately mismatched test items.
- "Family mean removed": subtract, per item, the mean shift over the family's students (10 for 12B, 6 for 31B).
  This commutes with the linear map.
- Scaling: a few dimensions dominate these activations (top 3 dimensions hold 91-99% of the squared norm, 18-54% of
  the variance and 16-45% of the shift energy at the middle and late depths). Everything was therefore run twice:
  unscaled, and with every dimension divided by the base model's standard deviation over items ("z-scored").
- Uncertainty: 95% bootstrap over prompts (item noise only), and the rank of the true 6/4 split of the ten 12B
  students among all 210 possible 6/4 splits (student-level; students in the same recipe cluster are near copies, so
  this is generous).

Tables below show ridge alpha=0.01, proc256 and procw256. All variants: `data/rot/rot_tables.md` (unscaled),
`data/rot/rot_tables_z.md` (z-scored), `data/rot/rot_perm.md` (split ranks).

## 1. Does the alignment work? Yes

Held-out base activations, mapped 12B vs true 31B (R^2 / cosine):

| depth | ridge a=0.1 unscaled | proc256 unscaled | proc256 z-scored | shuffled pairs (R^2) | random map (R^2) |
|---|---|---|---|---|---|
| L12->L15 | 0.84 / 0.92 | 0.44 / 0.81 | 0.68 / 0.83 | -0.15 to -0.86 | -0.13 to -0.86 |
| L24->L30 | 0.80 / 0.89 | 0.78 / 0.89 | 0.86 / 0.93 | -0.34 to -0.80 | -0.68 to -0.78 |
| L36->L45 | 0.75 / 0.86 | 0.81 / 0.93 | 0.89 / 0.94 | -0.35 to -0.79 | -0.54 to -0.80 |

(Procrustes R^2 is measured inside the 31B top-256 PCA subspace, which holds 76-96% of held-out base norm and 59-62%
of 31B shift norm.) L12 is odd on the 12B side: shifts are 40-80% of the activation norm there against 3-10% at the
other depths, and the base activations sit almost entirely in 256 dimensions. Treat L12 as the least trustworthy.

## 2. A generic shift carries across; it is not teacher-specific

Mean over all 60 (12B student, 31B student) pairs, raw shifts:

| depth, method | per-item cosine | same, mismatched items | random map | shuffled-pair map | item-averaged cosine |
|---|---|---|---|---|---|
| L24->L30 proc256 z-scored | +0.27 | +0.13 | -0.02 | +0.01 | +0.28 |
| L36->L45 proc256 z-scored | +0.52 | +0.34 | +0.01 | +0.00 | +0.64 |
| L36->L45 ridge z-scored | +0.28 | +0.17 | +0.00 | +0.01 | +0.35 |
| L36->L45 proc256 unscaled | +0.48 | +0.37 | +0.00 | +0.01 | +0.55 |
| L24->L30 proc256 unscaled | +0.01 | -0.05 | -0.00 | +0.06 | -0.08 |
| L12->L15 (all) | about 0 | about 0 | about 0 | about 0 | about 0 |

Matched items beat mismatched items (0.52 vs 0.34), so part of the shared shift is item-specific. In the unscaled
L36->L45 ridge matrix every column is the same to within 0.02: a 12B student's similarity to the 31B side does not
depend on which 31B student it is compared with. Caveat: there is no fine-tuned-but-not-distilled model, so this
could be "any fine-tuning on this kind of data" rather than distillation.

## 3. Prediction test

Cells: mean per-item cosine of the three 31B large-only students (d3b3835d, fc7a68f0, f1a05bbd) with the six 12B
students that contain large / with the four that do not; gap = first minus second, positive = prediction.
Control columns are the same gap under a random map, a shuffled-pair map and a within-capability-shuffled map.
Rank = position of the true split among 210 (1 = largest gap, 210 = most negative).

**Unscaled, raw shifts** (prediction fails, sign is opposite)

| depth | method | with large | without | gap [95% CI, prompts] | rand | shuf | shufcap | rank/210 |
|---|---|---|---|---|---|---|---|---|
| L12->L15 | ridge | +0.018 | +0.102 | -0.084 [-0.093,-0.074] | -0.002 | +0.026 | -0.051 | 208 |
| L12->L15 | proc256 | +0.056 | +0.097 | -0.041 [-0.046,-0.036] | -0.040 | +0.041 | -0.020 | 195 |
| L12->L15 | procw256 | +0.059 | +0.052 | +0.007 [+0.001,+0.013] | -0.023 | -0.005 | -0.005 | 23 |
| L24->L30 | ridge | -0.004 | +0.161 | -0.165 [-0.177,-0.152] | -0.007 | +0.029 | +0.013 | 206 |
| L24->L30 | proc256 | -0.117 | +0.156 | -0.273 [-0.289,-0.255] | -0.015 | +0.045 | -0.045 | 207 |
| L24->L30 | procw256 | +0.092 | +0.094 | -0.001 [-0.006,+0.003] | -0.001 | +0.009 | +0.012 | 109 |
| L36->L45 | ridge | +0.389 | +0.468 | -0.079 [-0.089,-0.068] | +0.001 | -0.061 | +0.008 | 198 |
| L36->L45 | proc256 | +0.417 | +0.588 | -0.171 [-0.184,-0.159] | +0.020 | +0.003 | -0.024 | 206 |
| L36->L45 | procw256 | +0.326 | +0.354 | -0.028 [-0.034,-0.022] | +0.003 | -0.005 | -0.010 | 176 |

**Unscaled, family mean removed** (sign flips between depths)

| depth | method | with large | without | gap [95% CI, prompts] | rand | shuf | shufcap | rank/210 |
|---|---|---|---|---|---|---|---|---|
| L12->L15 | ridge | -0.013 | +0.035 | -0.048 [-0.061,-0.035] | -0.002 | +0.020 | -0.046 | 197 |
| L12->L15 | proc256 | +0.005 | -0.002 | +0.007 [+0.000,+0.013] | -0.041 | +0.013 | -0.020 | 85 |
| L12->L15 | procw256 | +0.012 | -0.020 | +0.031 [+0.025,+0.037] | -0.010 | -0.012 | -0.003 | 7 |
| L24->L30 | ridge | -0.021 | +0.031 | -0.051 [-0.063,-0.038] | +0.007 | -0.031 | -0.026 | 210 |
| L24->L30 | proc256 | -0.041 | +0.058 | -0.099 [-0.119,-0.078] | +0.011 | -0.010 | -0.142 | 206 |
| L24->L30 | procw256 | +0.021 | -0.020 | +0.041 [+0.035,+0.047] | +0.013 | -0.031 | +0.007 | 9 |
| L36->L45 | ridge | +0.010 | -0.013 | +0.023 [+0.018,+0.029] | +0.004 | +0.014 | -0.001 | 1 |
| L36->L45 | proc256 | +0.022 | -0.031 | +0.053 [+0.038,+0.068] | -0.002 | +0.006 | +0.018 | 1 |
| L36->L45 | procw256 | +0.001 | -0.001 | +0.002 [-0.002,+0.006] | -0.005 | +0.008 | +0.011 | 84 |

**Z-scored, raw shifts** (small positive at L12 and L24, nothing at L36)

| depth | method | with large | without | gap [95% CI, prompts] | rand | shuf | shufcap | rank/210 |
|---|---|---|---|---|---|---|---|---|
| L12->L15 | ridge | +0.008 | -0.013 | +0.021 [+0.019,+0.022] | -0.009 | +0.012 | -0.009 | 2 |
| L12->L15 | proc256 | +0.009 | -0.007 | +0.015 [+0.012,+0.018] | +0.001 | +0.024 | +0.032 | 36 |
| L12->L15 | procw256 | +0.008 | -0.005 | +0.014 [+0.009,+0.018] | +0.007 | +0.022 | +0.022 | 36 |
| L24->L30 | ridge | +0.146 | +0.116 | +0.030 [+0.027,+0.033] | -0.002 | +0.001 | -0.005 | 30 |
| L24->L30 | proc256 | +0.303 | +0.246 | +0.057 [+0.051,+0.062] | -0.008 | +0.016 | +0.005 | 34 |
| L24->L30 | procw256 | +0.180 | +0.117 | +0.063 [+0.056,+0.069] | -0.010 | +0.007 | -0.001 | 4 |
| L36->L45 | ridge | +0.274 | +0.281 | -0.007 [-0.009,-0.004] | +0.005 | -0.011 | +0.001 | 138 |
| L36->L45 | proc256 | +0.521 | +0.509 | +0.012 [+0.009,+0.016] | +0.013 | -0.007 | +0.014 | 43 |
| L36->L45 | procw256 | +0.336 | +0.343 | -0.008 [-0.012,-0.002] | +0.006 | -0.002 | +0.006 | 135 |

**Z-scored, family mean removed** (all nine positive, all small)

| depth | method | with large | without | gap [95% CI, prompts] | rand | shuf | shufcap | rank/210 |
|---|---|---|---|---|---|---|---|---|
| L12->L15 | ridge | +0.007 | -0.009 | +0.016 [+0.014,+0.018] | -0.002 | +0.009 | -0.007 | 13 |
| L12->L15 | proc256 | +0.017 | -0.017 | +0.034 [+0.029,+0.038] | +0.008 | +0.029 | +0.017 | 37 |
| L12->L15 | procw256 | +0.010 | -0.015 | +0.024 [+0.019,+0.030] | -0.004 | +0.034 | +0.002 | 31 |
| L24->L30 | ridge | +0.002 | -0.003 | +0.005 [+0.002,+0.007] | +0.008 | -0.007 | -0.002 | 36 |
| L24->L30 | proc256 | +0.015 | -0.018 | +0.033 [+0.025,+0.041] | +0.005 | +0.009 | -0.003 | 20 |
| L24->L30 | procw256 | +0.007 | -0.011 | +0.018 [+0.010,+0.025] | +0.005 | +0.000 | -0.002 | 17 |
| L36->L45 | ridge | +0.003 | -0.000 | +0.003 [+0.001,+0.005] | +0.002 | +0.006 | -0.001 | 63 |
| L36->L45 | proc256 | +0.007 | -0.005 | +0.012 [+0.007,+0.016] | +0.003 | +0.005 | -0.004 | 39 |
| L36->L45 | procw256 | +0.003 | +0.000 | +0.002 [-0.002,+0.007] | +0.002 | -0.001 | -0.004 | 79 |

How to read this:

- Noise level of the controls: the matched reruns redraw the random and within-capability-shuffled maps, and those
  control gaps move by up to about 0.03 between draws (for example L36 proc256 unscaled shufcap -0.024 then +0.032).
  A fitted gap below about 0.03 is inside control noise.

- The unscaled result is a strong effect in the wrong direction. It comes from the few dominant dimensions: the
  whitened variant, which discounts them, shows no gap. It is one item-independent direction: the gap with
  mismatched items is the same (L24 proc256: -0.276 mismatched vs -0.273 matched).
- The z-scored result leans the predicted way, but the largest gap is 0.06 in cosine, the L12 gaps are no bigger
  than what shuffled-pair maps give (0.02-0.03), L36 is zero, and the split rank is unremarkable (one-sided p
  mostly 0.06-0.3; best single cells 0.01-0.02 out of 36 looked at).
- In z-scored raw shifts the 12B with-large students are equally "closer" to the unknown 31B trio (L24 gap +0.025 to
  +0.052). So that raw gap is a property of the 12B students, not a match to large-only 31B students. Only the
  family-mean-removed rows test specificity, and there the gaps are 0.003-0.034.
- The prompt-bootstrap intervals are narrow because they only cover item noise. The quantity that limits this test
  is the number of independent recipes: two clusters on the 12B side, two independent runs on the 31B side.

The item-averaged cosine tells the same story with larger numbers (for example unscaled L24 proc256 -0.45, z-scored
L24 proc256 +0.10, z-scored family-mean-removed L24 proc256 +0.07 at rank 12/210).

## 4. Why: what the shifts look like inside each family (no map)

Mean per-item cosine between students' shifts, middle depth, unscaled:

- 12B, raw: same-recipe copies 0.91-0.97 (d0f25bd6, 3ebcc2a7, 5ca812ab); the recipe plus an extra piece 0.60-0.89;
  the beam/inkling/maverick variants 5ba3ff6b, a39835e0, c6777ca8 among themselves 0.57-0.83; across the two
  groups 0.22-0.48. So a recipe signal exists within 12B. Exception: the public student 378bfb1c (beam, inkling,
  maverick) is closer to the with-large group (0.67-0.76) than to its own recipe-mates (0.57-0.64).
- 31B, raw: d3b3835d vs its weight-delta copy f1a05bbd 0.97; the unknown trio 0.95-0.98; **fc7a68f0 is 0.69-0.72 to
  everyone**, no closer to the other large-only student d3b3835d (0.69) than to the unknown trio (0.70-0.72).
- 31B, family mean removed: d3b3835d vs fc7a68f0 = -0.13 at L30 and -0.53 at L45.

The 31B "large-only" group is therefore one training run and its copy plus one unrelated-looking run. The clusters
in these activations follow training lineage more than the teacher list.

## 5. The unknown 31B recipe and ergo

Gap = similarity of the unknown trio to 12B with-large minus to 12B without-large (per-item cosine):

| depth | method | unscaled raw | unscaled centred | z-scored raw | z-scored centred |
|---|---|---|---|---|---|
| L24->L30 | ridge | -0.131 | +0.058 | +0.025 | -0.010 |
| L24->L30 | proc256 | -0.211 | +0.111 | +0.036 | -0.054 |
| L36->L45 | ridge | -0.082 | -0.035 | -0.007 | -0.007 |
| L36->L45 | proc256 | -0.178 | -0.084 | +0.006 | -0.025 |

No consistent side. With only two clusters in the 31B family, the centred numbers for the unknown trio are close to
the mirror image of the large-only numbers by construction, so they add nothing.

Ergo contrasts against the unknown trio (fcc75b6a minus its recipe-mates d0f25bd6/3ebcc2a7/5ca812ab; 5ba3ff6b minus
378bfb1c), raw shifts, per-item cosine:

| depth | method | unscaled fcc | unscaled 5ba | z-scored fcc | z-scored 5ba |
|---|---|---|---|---|---|
| L24->L30 | ridge | -0.021 | +0.010 | -0.096 | -0.074 |
| L24->L30 | proc256 | -0.056 | +0.023 | -0.180 | -0.118 |
| L36->L45 | ridge | -0.142 | -0.094 | +0.024 | +0.031 |
| L36->L45 | proc256 | -0.098 | -0.116 | -0.005 | -0.007 |

Adding ergo to a 12B recipe does not move it toward the unknown 31B trio in any consistent way (mostly away, when
anything). This gives no evidence that the unknown 31B recipe contains ergo, and no evidence against it either.

## 6. Secondary: large's own text

Gap (with large minus without, against the 31B large-only students), per-item cosine [95% CI]:

| variant | teacher = large (n=123) | teacher = large3 (n=210) | other teachers (n=1453) |
|---|---|---|---|
| L24 proc256, unscaled raw | -0.337 [-0.370,-0.305] | -0.226 [-0.243,-0.208] | -0.274 [-0.291,-0.255] |
| L24 proc256, z-scored raw | +0.057 [+0.048,+0.066] | +0.047 [+0.042,+0.053] | +0.058 [+0.052,+0.063] |
| L24 proc256, z-scored centred | +0.041 [+0.025,+0.057] | +0.025 [+0.015,+0.034] | +0.034 [+0.026,+0.042] |
| L36 proc256, z-scored raw | +0.015 [+0.008,+0.021] | +0.002 [-0.002,+0.006] | +0.014 [+0.010,+0.017] |
| L36 proc256, z-scored centred | -0.006 [-0.016,+0.005] | +0.026 [+0.019,+0.033] | +0.011 [+0.006,+0.016] |
| L36 ridge, z-scored centred | +0.003 [-0.002,+0.007] | +0.007 [+0.004,+0.010] | +0.003 [+0.001,+0.005] |

The gap does not grow on large's own text. Whatever separates the 12B groups is not tied to large's responses.

## Caveats

- Mean-pooled response activations at three depths only; a token-level or logit-level signal could behave differently.
- No fine-tuned, non-distilled reference in either family, so "generic distillation shift" is not separated from
  "generic fine-tuning shift".
- Ridge alpha and PCA k were not tuned on the prediction; all values are in the full tables and none changes the
  reading.
- 378bfb1c behaves unlike the other beam/inkling/maverick 12B students within its own family (section 4). With four
  no-large students, one odd member moves the "without large" mean noticeably.

## Files

- `mg/rot_test.py` (`--zscore`, `--matched`, `--tag`), `mg/rot_perm.py`, `mg/extract_acts_keys.py`,
  `mg/rot_extract_wait.sh`, `mg/rot_extract_wait2.sh`
- New activations: `data/acts/1332faafd21c4f19a6ed208fd74dd9dd.npz`, `data/acts/378bfb1c096146f58c5224584dffc505.npz`
  (1819 keys each); `data/rot/acts1786/` (same two models, original 1786 items)
- `data/rot/rot_tables.md`, `rot_tables_z.md`, `rot_perm.md`; raw numbers in `rot_results*.json` / `.npz`
  (full 10 x 6 matrices for every method and control, per-item cosines for ridge a=0.01 and proc256)
