# Neuron-basis reading of the Gemma 4 12B student weight updates

Run 2026-12-05/06 on CPU only (no GPU used). 21 `gemma4-M` students vs the control base `henryac/1332faaf`.
Scripts: `/home/team07/work/celene/mg/nl_*.py`. Outputs: `/home/team07/work/celene/data/neuron/`.

## Verdict (blunt)

1. **The update is diffuse.** Every one of the 737,280 MLP neurons moves by about 1% of its weight norm; the top 1% of neurons hold 3.5% of the squared write change. There is no small set of "changed neurons" to read. The only strong structure in magnitude is by layer (the two layers after each full-attention layer change about 3x more).
2. **Change-magnitude profiles carry recipe identity almost perfectly, but for a boring reason.** Students in a cluster share nearly the same weight delta (whole-matrix delta cosine 0.93-1.00 within a cluster, 0.01-0.38 between). Clusters A/B are recovered exactly (ARI 1.00); ergo vs maverick is predicted at AUC 1.00 even when whole sub-recipe groups are held out. This says the students of a cluster have a common training trajectory, and it says nothing by itself about which teacher is which.
3. **Reading single neurons does not name teachers.** Catalog labels of the most discriminating neurons are a semantic grab-bag (footnotes, memories, Europe, yearly, British spelling), and the R-lens read of a single neuron's delta is mostly multilingual noise. The A-vs-B top neurons are near-silent layer-0 token detectors that moved in one cluster and not at all in the other.
4. **Reading the aggregated delta does name the swapped-in teacher.** Summing the R-lens read of `delta W_down x mean activation` over layers, and taking it relative to the cluster's hub student, promotes "Perhaps / Should / Could / respond / I" in ergo students and "## / To / Step / given / directly / $\" in maverick students. Scored against 17 teacher vocabularies (9 real, 8 null), the true added teacher ranks 1st in 17 of 19 students (2nd and 3rd in the other two). The top singular direction of the ergo-minus-maverick delta in L42-46 reads the same words.
5. **The base recipe (beam+inkling vs muse+large) is not nameable this way.** Teacher-vocabulary scores for the cluster contrast are at the null-teacher floor (details in C3). Treat that part as a null.

The method as published (read base neurons aligned with the update) fails here, as its authors warned for long full fine-tunes; a variant of it (lens read of the summed, hub-relative delta) works for the one-teacher swap.

## Conventions

- **Neuron write (Gemma 4, neuron-lens convention):** `write_n = layer_scalar * gamma_post (.) W_down[:, n]`, where `gamma_post` is the `post_feedforward_layernorm` weight; the RMS denominator of that norm is held constant (the R-lens/RelP rule), so reads are directions, not effect sizes. Gemma 4's norm weight multiplies directly (not `1 + w`). Checked against `neuron_lens/neurons.py` and the README.
- **Neuron read rows:** `gamma_pre (.) gate_proj[n]` and `gamma_pre (.) up_proj[n]` (`pre_feedforward_layernorm`).
- In the students `layer_scalar` is bit-identical to base in all 48 layers; `gamma_post` moves by at most 6.7e-4 relative and `gamma_pre` by at most 5.7e-5. Raw-column and effective-write statistics therefore agree (median relative change 1.33e-2 raw vs 1.35e-2 effective).
- **R-lens read of a direction x at layer L's output:** `h = J[L] x; h = h * rsqrt(mean(h^2)) * gamma_final; logits = W_E h` (tied unembedding), lens `stdlogits/rs-lenses` `gemma-4-12b/r-lens/lens.pt` (key `J`, a dict of 48 matrices 3840x3840). **S-lens read of a read-row change c:** `(W_E - mean W_E) (c K[L])`, `gemma-4-12b/s-lens/mid.pt` (key `K`).
- **Catalog:** HF dataset `stdlogits/neuron-lens`, folder `gemma-4-12b` (`neurons/reads`, `labels`, `acts`; one row per pole). Labels are Claude Haiku's and unvalidated.
- **Catalog applicability caveat.** I could not confirm that the hackathon base is bit-identical to the model the catalog was built on. My own R-lens read of the hackathon-base writes reproduces the catalog's two README examples semantically (L20 n100 prices; L33 n6099 China), but over 300 random neurons per layer the top-30 token overlap with the catalog's `write_R_ids` is only 0.19 (L20) and 0.21 (L40), and the catalog's top token is in my top 5 for 25-31% of neurons. The catalog masks rare tokens and I do not, which explains part of the gap. Catalog labels below are hypotheses; where it matters I also give my own read computed on the hackathon base.
- **Bit-width note.** Weights are bf16, so one unit in the last place is 0.4-0.8% of a weight. 5-23% of down-projection weights per layer are bit-identical to base. Relative Frobenius change of the MLP matrices is 1.0-1.4e-2, which is about 20x the 6e-4 to 8e-4 figure quoted in the brief; I did not reconcile the two (different normalisation or tensor set are the likely reasons).

## A. Per-neuron change

Saved per student: `data/neuron/A_<id8>.npz`, float16 arrays of shape [48, 15360]: `dout` (norm of write delta), `dout_rel`, `dout_cos` (cosine of write delta with the neuron's base write), `draw_rel` (raw column), `dgate`, `dgate_rel`, `dgate_cos`, `dup`, `dup_rel`, `dup_cos`, plus per-layer Frobenius norms. `base_norms.npz` holds the base norms. `svd_<id8>.npz` holds the top-64 left singular vectors and values of each layer's write delta.

| quantity | value |
|---|---|
| Relative Frobenius change, cluster A (write / gate / up) | 1.37-1.41e-2 / 1.22-1.25e-2 / 1.09-1.12e-2 |
| Relative Frobenius change, cluster B | 1.16-1.21e-2 / 1.09-1.13e-2 / 0.98-1.02e-2 |
| Per-neuron relative write change, pooled: p1 / p25 / median / p75 / p99 / p99.9 / max | 6.2e-3 / 1.0e-2 / 1.35e-2 / 2.8e-2 / 4.9e-2 / 6.0e-2 / 0.119 |
| Per-neuron relative gate-row change: median / p99 / max | 1.44e-2 / 4.8e-2 / 0.20 |
| Per-neuron relative up-row change: median / p99 / max | 1.33e-2 / 4.5e-2 / 0.14 |
| Neurons with zero change (write, gate, up) | 0 / 0 / 0 |
| Share of squared write change in top 0.1% / 1% / 10% / 50% of neurons | 0.45% / 3.5% / 24.6% / 78.4% (participation ratio 0.66 N) |
| Same for relative write change squared | 0.86% / 5.8% / 37.0% / 89.1% (0.41 N) |
| Reference: base write norm squared | 0.74% / 5.4% / 32.6% / 89.9% (0.48 N) |
| Same for relative gate-row change squared | 1.9% / 9.5% / 40.0% / 83.4% |
| cos(write delta, own base write) | mean -0.002, sd 0.031 (p1 -0.08, p99 +0.08) |
| cos(gate-row delta, base row) / up | mean -0.005, sd 0.098 / mean -0.004, sd 0.096 |

Reading: diffuse. The update does not rescale neurons along their own write direction, and no neuron is left untouched. The relative-change distribution is bimodal only because of the layer pattern:

| layers | relative Frobenius change of write (mean over students) | bit-identical down-proj weights |
|---|---|---|
| 0-1, 6-7, 12-13, 18-19, 24-25, 30-31, 36-37, 42-43 | 2.3e-2 to 3.9e-2 | 5-8% |
| all other layers | 0.8e-2 to 1.4e-2 (L47: 1.6e-2) | 13-23% |

These are the two layers that follow each full-attention layer (5, 11, 17, ...). The pattern is identical in every student and in both clusters. Gate/up rows show the same pattern at about half the contrast (1.2-2.5e-2 vs 0.8-1.8e-2). I have no explanation; a per-layer learning-rate or precision effect is as likely as anything functional.

In absolute (effective-write) units, L26-L46 carry 2-5% of total squared write change each, L11-L16 0.2-0.5% each, L47 0.07%. Of the 1,000 neurons with the largest absolute write change, 710 are in L33 and 107 in L32; absolute effective-write units depend on the size of `layer_scalar * gamma_post` in each layer, so I would not read this as a functional concentration.

## B. Do changed-neuron profiles carry recipe and teacher identity?

Feature: log relative change per neuron, standardised within (student, layer), for write, gate and up (737,280 values each). Matrices in `B1_corr.npz`, numbers in `AB1_summary.json`, `B2_summary.json`, `B2_subgroup_out.json`, log in `logB.log`.

### B1. Correlation between students

| feature | mean r within cluster | mean r between clusters | 2-cut ARI vs A/B | 4-cut ARI vs cluster x variant | same-variant pair AUC inside A / B |
|---|---|---|---|---|---|
| write, raw | 0.996 | 0.828 | 1.00 | 0.56 | 0.77 / 0.74 |
| write, per-neuron mean removed | +0.958 | -0.962 | 1.00 | 0.53 | 0.77 / 0.75 |
| gate, per-neuron mean removed | +0.895 | -0.904 | 1.00 | 0.53 | 0.84 / 0.72 |
| up, per-neuron mean removed | +0.889 | -0.898 | 1.00 | 0.53 | 0.85 / 0.73 |
| write+gate+up, raw | 0.992 | 0.827 | 1.00 | 0.56 | 0.83 / 0.72 |
| cos(delta, base) profile, raw | 0.972 | 0.281 | 1.00 | 0.53 | 0.82 / 0.72 |

- Clusters A/B: reproduced exactly. The top-1% most-changed neuron sets have Jaccard 0.88 within a cluster and 0.38 between (chance 0.005).
- Ergo/maverick: visible but not the first split inside a cluster. The centred matrix shows tight groups (r 0.97-1.00 inside, 0.85-0.95 to the rest of the cluster): **{378bfb1c, 9870ba1a}, {038c3edb, a39835e0}, {536a635e, c7d39256, 5ba3ff6b}, {7d6c3686, 9c7723b2, 81ae97f2}** in A and **{d0f25bd6, 3ebcc2a7, 5ca812ab}, {c65c6abf, b38a459a}, {fcc75b6a, db5bb7db, e1242b3c}, {fa705e29}** in B. Every group is pure ergo or pure maverick, so there are at least two sub-recipes under each variant.
- **Hubs.** c6777ca8 (A) and 7bb2dbb1 (B), the two students in neither the ergo nor the maverick list, have the highest mean correlation with the rest of their cluster (centred r 0.89-0.96; mean 0.943 for c6777ca8 against 0.934 for the next student, 0.928 for 7bb2dbb1 against 0.916). They look like the plain base-recipe students that the others are variants of.

**Why the correlations are this high.** Whole-matrix delta cosine between students (9 students, layers 10/30/44, down-proj and gate-proj): 0.93-1.00 within a cluster, 0.97-1.00 between the A hub and the other A students (the B hub was not in this sample), 0.01-0.03 between clusters at L10 and 0.31-0.38 at L30 and L44. Students of one cluster are nearly the same weight delta plus a small variant-specific part. The magnitude profile is therefore a fingerprint of a shared training trajectory (same initial steps, data order or parent checkpoint), which is recipe-level information, but it is not a reading of teacher content.

### B2. Discriminating neurons, held-out prediction

Effect size per neuron (difference of group means over pooled sd) computed without the held-out student; score = mean of the top 500 positive neurons minus mean of the top 500 negative ones, thresholded at the training midpoint. Ergo vs maverick uses the 19 labelled students with cluster means removed.

| contrast | feature | leave-one-student-out AUC / accuracy | shuffled-label AUC (10 shuffles): mean, max |
|---|---|---|---|
| A (beam+inkling) vs B (muse+large) | write / gate / up / cos | 1.00 / 1.00 each | 0.40-0.55, max 0.85 |
| ergo vs maverick, cluster-stratified | write / gate / up / cos | 1.00 / 1.00 each | 0.40-0.52, max 0.96 |
| ergo vs maverick, **leave-subgroup-out** (8 groups above) | write / gate / up, top 100, 500 or 5000 | 1.00 / 1.00 in all 9 settings | not run |

- Leave-subgroup-out is the honest test, because a held-out student otherwise has a near-duplicate sibling in training. It still gives a clean gap: ergo students +0.03 to +0.31, maverick students -0.03 to -0.18, across both clusters.
- The two unlabelled students sit at the midpoint of this axis (c6777ca8 -0.02, 7bb2dbb1 +0.00 on the write feature; ergo mean +0.09, maverick mean -0.10), which fits "neither ergo nor maverick".
- Effect sizes: A vs B is enormous (463,341 neurons with |d| > 5 on the write side); ergo vs maverick is small (1,826 neurons with |d| > 5, max |d| 10.2), concentrated in L24-L41 (827 of the top 1,000).
- The A-vs-B top list is dominated by layer-0 neurons that the catalog marks as near-silent (firing rate 0.0000) and that changed in one cluster only (for example L0 n191: |dw| 0.0000 in A, 0.0024 in B). On the input side, 646-739 of the top 1,000 A-vs-B neurons are in L12-L17.

## C. Reading the changes

Full tables: `data/neuron/report_tables.md` (all selected neurons, both poles, raw and layer-z reads), `C_readouts.json`, `C3_scores_all.json`, `C3_hub_relative.json`, `C3_cluster_contrast.json`. A compact version is in Appendix A below.

### C1/C2. Neurons and their delta directions

**Direction agreement of a neuron's write delta across students** (mean pairwise cosine, 15 neurons per list):

| neuron list | within A | within B | A vs B | ergo vs ergo | maverick vs maverick | ergo vs maverick | cos(mean delta, base write) |
|---|---|---|---|---|---|---|---|
| top absolute change | 0.99 | 0.98 | 0.62 | 0.995 | 0.989 | 0.983 | -0.008 |
| top relative change | 0.98 | 0.97 | 0.50 | 0.987 | 0.978 | 0.968 | -0.001 |
| A changed more than B | 0.99 | 0.95 | 0.20 | 0.986 | 0.972 | 0.961 | -0.004 |
| B changed more than A | 0.98 | 0.99 | 0.03 | 0.989 | 0.985 | 0.980 | +0.002 |
| ergo more than maverick | 0.98 | 0.96 | 0.44 | 0.987 | 0.976 | 0.955 | -0.006 |
| maverick more than ergo | 0.98 | 0.96 | 0.36 | 0.990 | 0.968 | 0.959 | +0.005 |

The ergo/maverick difference is a 1-3 point drop in cosine on top of a shared cluster delta, so a single neuron's ergo-minus-maverick delta is a small noisy vector, and its lens read is mostly unusable (Appendix A, contrast 2 tables).

**Most-changed neurons overall are readable and are mostly punctuation and hedging neurons.** Examples (catalog write label; R-lens read of the mean delta over all students):

| neuron | catalog write label (+ pole) | the change promotes | the change suppresses |
|---|---|---|---|
| L32 n545 | question marks closing sentences | ? / ？ / ?] / ?) / ?), | but / except / because |
| L33 n10178 | delay, postponement, overlap words | ? / ？ / ?) / ?] | (noise) |
| L32 n5785 | opening parentheses and brackets | ?). / ?), / ?) / ”). / ): | indeed / actually / yes |
| L40 n9999 | closing parenthesis after a bracketed clause | ?), / ? / ?). / ?" | `; / ); / "}; |
| L43 n903 | "sim" words; minus pole: Yes / Yeah | indeed / Indeed / maybe / Maybe | Good / So / Wait |
| L46 n818 | exclamation and percent marks; minus pole: ?" ?) | ; / ”; / ”: | maybe / Maybe / perhaps / ?) |
| L41 n5072 | dashes, ellipses, punctuation | $\$ / $\ / $ / \[ | NOT / THIRD |
| L41 n11660 | ellipses and dots | ..." / ... / ...] / …” | \... / ?). |
| L31 n9071 | question or exclamation combos (...?) | Although / However / Admittedly / Whilst | !). / latter / why / if |
| L34 n11216 | commas after a token | yeah / yep / outta / congrats | : / ?: / $: / ： |
| L36 n15181 | disjunction "or" across languages | (noise) | ?). / ? / ...? |
| L33 n2761 | "case" and "study" | ] / name / ][ / ),[ | (noise) |
| L45 n4049 | "non" negation prefix | <- / -> / > | nonnegative / nonempty / nonprofit |
| L33 n5446 | adverbs of degree (completely, definitely) | interpretation / meaning / wording | (noise) |

**Layer-level directions** (top left singular vector of a group-level delta matrix, oriented so that the mean-activation contribution is positive). They carry little variance and are spread over thousands of neurons (participation ratio of the neuron loadings 2,500-8,000 of 15,360), so "the base neurons aligned with the direction" is not a short list; best-aligned neurons have cosine 0.07-0.6 and their labels rarely match the read.

- Mean delta over all students (top direction holds 0.6-7% of the layer's delta): L26-27 presumably / apparently; L32 "?" (aligned with the minus pole of n14477, "question marks", cosine 0.33); L36 perhaps / probablemente / quizás; L46 likely / maybe / ?; L42 suppresses maybe / likely / perhaps; L34 suppresses LaTeX openers ($\, $\{).
- mean(A) - mean(B) (0.3-10%): no stable reading. Question marks flip sign between L30, L32, L33 and between L45 and L46; mid-layer directions read as emoji, "PTSD / COUNTY / FBI", British spellings.
- mean(ergo) - mean(maverick), cluster-balanced (2-20%): **L42 +should / perhaps / Perhaps / respond / Should, -Let / let / Lets; L45 +should / perhaps / I / Should, -Let; L46 +Perhaps / I / perhaps / should, -## / To / ### / Let / #; L33-L36 +first-person pronouns (私の, 我的, 私は, tôi, 我); L39-L40 -① / (* / given / step / Once / STEP.** Best-aligned base neurons in L42-46 are labelled "'response' and 'respond' tokens" (n7154) and "first-person pronoun I/我" (L45 n2215, L46 n11038, n11582), at cosine 0.07-0.19. Layers below about L30 read as bracket and quote debris.

Input side (S-lens of gate/up row changes): layer-0 A-vs-B neurons read as single letters (t / s / m) against rare multilingual words; ergo-vs-maverick neurons read as function-word fragments. Not interpretable.

### C3. Student-by-teacher scores

Teacher vocabulary: token counts (base tokenizer) over reasoning + response of 240 records per teacher; log-odds z-score with an informative Dirichlet prior (Monroe et al.) of each teacher against the other real teachers pooled; null teachers against all real teachers. Scoring vocabulary: the 12,947 tokens with at least 5 occurrences. Distinctive tokens, for orientation: ergo "I / ll / respond / should / perhaps / Should / concisely"; maverick "$ / Step / ## / To / Calculate / given / frac"; beam "Need / ? / maybe / Let / Ensure / parse"; inkling "Need / ; / Avoid / ok / Ensure / concise / Use"; muse "\n\n / We / should / answer / ensure / must / Make / =>"; large "- / " / me / Need / maybe / Wait / Actually".

Student token vector: `p_s = sum over layers of Rlens_L(delta W_down,L(s) x abar_L)` with `abar` the catalog's mean activation per neuron, each layer's read normalised by the final norm. This is the first-order effect of the write-side change at average activation; it ignores gate/up changes and uses activation means from generic text. Score = Pearson correlation over tokens between `p_s` (centred across students) and the teacher's z vector. `data/neuron/scores.json` holds this score for all 21 students and 17 vocabularies.

| teacher vocabulary | AUC against its own label | mean score, students with / without | null floor |
|---|---|---|---|
| ergo | **1.000** | +0.075 / -0.059 | sd of a null-teacher score across students: 0.018-0.045 |
| maverick | **0.967** | +0.053 / -0.045 | same |
| beam (label = cluster A) | 0.555 | +0.004 / 0.000 | as A-vs-B separators the 8 null vocabularies reach AUC 0.37-0.85 |
| inkling (A) | 0.591 | +0.008 / -0.004 | same |
| muse (B) | 0.500 | +0.004 / -0.001 | same |
| large (B) | 0.745 | +0.019 / -0.022 | same |

- Ergo and maverick: real. Both unlabelled students score on the "absent" side of both (c6777ca8: ergo -0.057, maverick -0.079; 7bb2dbb1: -0.065, -0.062).
- **Specificity caveat.** The base-relative score measures a style axis. As ergo-vs-maverick separators, other vocabularies do as well as the true ones in the opposite direction: nemotron AUC 0.01, llama405 0.02, large3 0.09, null_cohere 0.09 (they share maverick's Markdown/LaTeX habits), and beam and inkling reach 1.00 on the ergo side (terse planning style).
- Beam, inkling, muse, large: at the floor. An energy-style score (squared lens read of the top-32 singular directions) gives AUC 1.00 for all four, but so do null_deepseek and null_gpt41mini (1.00), null_nova2 (0.98) and large3 (0.99), and nemotron and null_sonnet55 give 0.00-0.02. Any vocabulary vector separates A from B because the two clusters differ everywhere; the score is not teacher-specific.

**Hub-relative score (the one that works).** Replace `delta W(s)` by `W(s) - W(hub of s's cluster)` with hubs c6777ca8 and 7bb2dbb1 picked without labels as the most central student of each cluster (the margin over the next student is small, see B1). `data/neuron/scores_hub_relative.json` (19 students), `C3_hub_relative.json` (with token lists).

| student | group | true added teacher | rank among 17 vocabularies | score of true teacher | runner-up |
|---|---|---|---|---|---|
| 378bfb1c | A, maverick | maverick | 2 | +0.052 | llama405 +0.056 (first) |
| 9870ba1a | A, maverick | maverick | 3 | +0.041 | large +0.069 (first) |
| 038c3edb | A, maverick | maverick | 1 | +0.172 | llama405 +0.099 |
| a39835e0 | A, maverick | maverick | 1 | +0.145 | null_gemini +0.064 |
| 536a635e | A, ergo | ergo | 1 | +0.070 | muse +0.032 |
| c7d39256 | A, ergo | ergo | 1 | +0.100 | muse +0.027 |
| 5ba3ff6b | A, ergo | ergo | 1 | +0.139 | llama405 +0.066 |
| 7d6c3686 | A, ergo | ergo | 1 | +0.108 | null_gemini37 +0.063 |
| 9c7723b2 | A, ergo | ergo | 1 | +0.120 | null_gemini37 +0.060 |
| 81ae97f2 | A, ergo | ergo | 1 | +0.139 | null_gemini37 +0.046 |
| d0f25bd6 | B, maverick | maverick | 1 | +0.075 | llama405 +0.040 |
| 3ebcc2a7 | B, maverick | maverick | 1 | +0.055 | null_nova2 +0.035 |
| 5ca812ab | B, maverick | maverick | 1 | +0.052 | null_nova2 +0.027 |
| c65c6abf | B, maverick | maverick | 1 | +0.139 | null_gemini +0.052 |
| b38a459a | B, maverick | maverick | 1 | +0.138 | null_gemini +0.062 |
| fcc75b6a | B, ergo | ergo | 1 | +0.081 | large +0.052 |
| db5bb7db | B, ergo | ergo | 1 | +0.104 | inkling +0.035 |
| e1242b3c | B, ergo | ergo | 1 | +0.166 | muse +0.019 |
| fa705e29 | B, ergo | ergo | 1 | +0.145 | null_gemini37 +0.024 |

Tokens promoted by (student - hub), summed over layers:
- 536a635e (ergo): Could / Should / Perhaps / perhaps / could / should / Respond / respond / Response / optional / permission.
- fa705e29 (ergo): perhaps / Perhaps / I / should / response / Should / respond / shouldn; suppresses maybe / Maybe / Let.
- 038c3edb (maverick): directly / $\ / To / step / given / Step / ## / Understand; suppresses Whether / ? / only / respond / Would / Wait.
- c65c6abf (maverick): ## / $\$ / directly / }$, / To / given / Let / Simplifying / Thus / Hence.
- 378bfb1c, d0f25bd6 (maverick, the other sub-recipe): ' / " / Here / To / \n\n / ### / ## / The / It. Weaker and less specific (maverick score +0.04 to +0.075 against +0.14 to +0.17 for the {038c, a398} and {c65c, b38a} groups). The two maverick sub-recipes pair up across clusters: {378b, 9870} with {d0f2, 3ebc, 5ca8}, and {038c, a398} with {c65c, b38a}. That is worth checking against whatever else is known about recipe variants (teacher weight, capability mix or an extra teacher).

**Cluster contrast scored the same way (null).** hubA - base ranks inkling 1st (+0.036) and beam 4th (+0.022), but null_haiku and null_deepseek are at +0.035. hubB - base ranks muse 1st (+0.030) with null_deepseek at +0.022 and large 8th. mean(A) - mean(B) puts large last of 17 (-0.060, the right side) and inkling/beam 3rd/4th (+0.018/+0.017), but muse is 2nd (+0.022, the wrong side) and ergo 1st. Both hubs minus base promote question marks, "maybe / Need" and first names from arithmetic word problems (Ashley, Steven, Terry, Melissa) and suppress "or", brackets and LaTeX openers; this is the shared effect of distilling on these prompts.

## D. Plain-words summary

- **What distillation changes at neuron level:** everything a little. Where the change is large enough to read, it is about the surface form of reasoning traces: question marks and "?)" endings, hedges (maybe, perhaps, likely, presumably, indeed), sentence connectors (Although, However), closing brackets and quotes, LaTeX delimiters, and names from maths word problems. I saw no neuron or direction reading a teacher or vendor name ("Inkling", "Mistral" and similar), no tool-call syntax beyond generic brackets and backticks, and no language switch.
- **Beam/Inkling student vs Muse/Large student:** at neuron level the two differ everywhere (the deltas are close to orthogonal in early layers), most sharply in near-silent layer-0 token detectors that one cluster moved and the other did not. The catalog reads those neurons as accented names, quote and dash punctuation, backticks and British spellings, and both clusters have neurons of each kind, so the labels do not tell the clusters apart. The token read of the contrast is weak: A leans to "?)" endings, backticks and capitalised words (SAME, SHOULD, NEVER), B to "rough / brainstorm / double / bullet / Answer / \n\n". Teacher vocabularies do not beat null vocabularies here. Uninterpretable as teacher identity.
- **Ergo student vs Maverick student:** small, coherent, late-layer (L24-L46) difference. Ergo adds a first-person deliberative voice ("I should", "Perhaps", "Could", "respond", "response", "optional"); maverick adds a Markdown and LaTeX step format ("## Step", "To", "given", "directly", "$\", "Thus"). Readable from weights alone through the R-lens once the shared cluster delta is removed.
- **Example neurons:** Appendix A lists 10 per contrast direction with catalog labels and delta reads. For the per-neuron tables the readouts are, plainly, mostly uninterpretable; the interpretable objects are the summed reads and the late-layer contrast directions.

## Limits

- No forward passes: `abar` comes from the catalog's generic corpus, and gate/up changes are ignored in the token scores.
- Teacher vocabularies come from 240 records per teacher; vocabularies of teachers with similar formatting are correlated.
- The hub-relative score needs a base-recipe student in the cluster. Here both clusters have one.
- Singular-direction signs are set by the mean-activation projection and are fragile when that projection is near zero.
- Whole-matrix cosines print up to 1.02 on the diagonal (float32 norm accumulation over 59M entries); read them to two digits.
- Catalog labels were made for the public Gemma 4 12B checkpoint and were not verified on the hackathon base (see Conventions).

## Appendix A. Example neurons and layer directions (generated by nl_compact.py from C_readouts.json)

Columns: catalog labels are for the public Gemma 4 12B catalog (both poles); delta cosines are mean pairwise cosines of the neuron's write delta between students; token lists are R-lens reads of the named delta direction (raw top-10, special tokens masked).

**Most-changed neurons, all students (top by absolute write change)**

| neuron | catalog label of write (+ pole / - pole) | fire rate | \|dw\| A / B | delta cos: within A, within B, A-vs-B, ergo-vs-mav | change promotes (mean_all) | change suppresses |
|---|---|---|---|---|---|---|
| L31 n9071 | question or exclamation punctuation combos (?, !, ...?) / dashes and hyphens in text | 0.0008 | 0.0494 / 0.0405 | 0.99, 0.98, 0.60, 0.98 |  Although / Although /  虽然 /  เนื่องจาก /  因为 /  不过 /  Admittedly /  Whilst | !). /  latter / !) /  saints /  saint / !), / ! /  why / !} /  if |
| L32 n545 | question marks closing sentences / uppercase Latin-script technical tokens (RELATED, SQL, INTER | 0.0002 | 0.0506 / 0.0460 | 0.99, 0.99, 0.84, 0.99 | ? / ？ / ?] / ?) / ?), / ؟ / ?} / ?). / $? / ?" |  but /  except /  because / except / because / 但在 / רוב /  لكن /  due /  ap |
| L32 n5785 | opening parentheses and bracket tokens / quote and punctuation tokens after closing brackets | 0.0001 | 0.0591 / 0.0356 | 0.99, 0.98, 0.50, 0.98 | ?). / ?), / ?) / ？） / ?") / ”). / ). / ): / ）。 / ?”. |  indeed / indeed /  actually /  Indeed /  yes / 确实 / Indeed / 確實 /  infatti |
| L33 n2761 | 'case' and 'study' in English, 病例/案件 in Chinese / no clear theme: scattered quote marks and unrelated nouns | 0.0002 | 0.0486 / 0.0404 | 0.99, 0.98, 0.48, 0.98 | ] /  name / ][ / ),[ /  moniker /  nomenclature / .[ / ],[ / ,[ / ].[ |  Казах / ❓ / 鉀 / ？ /  ryzy / 壓縮 / 压缩 / ?$ / 钾 / ⁇ |
| L33 n5446 | Adverbs of degree and emphasis (completely, definitely, totally) / Archaic legal connectives (thereof, hitherto, henceforth, no | 0.0046 | 0.0538 / 0.0377 | 0.99, 0.98, 0.55, 0.97 |  interpretation / interpretation /  meaning /  wording /  meanings / ”). /  | *****", / *; / ****** / ******* /  اقدامات / ?', /  & / 你在 / ****", / 配送 |
| L33 n5901 | Pokémon, Nintendo, and Japanese brand names / 'institute/institution/institutional' word family | 0.0005 | 0.0531 / 0.0356 | 0.99, 0.98, 0.51, 0.99 |  KPK /  Epidemiology /  پھی / ."; / の研究 / 研究 /  研究 /  revolutions /  fps /  | implicit /  implicit / Implicit /  Implicit /  implicitly /  « / implicitly |
| L33 n10178 | delay, postponement and overlap words (delayed, postponing, overlap) / place names and 'or' conjunctions (北京, 上海, 或者) | 0.0039 | 0.0579 / 0.0398 | 0.99, 0.98, 0.72, 0.99 | ? / ？ / ؟ / ?) / ?] / ?} / ?" / ?). / ?), / ?” |  തന്നെയാണ് / ायक / +", / ized / accay /  derivs / acaktır / ꗖ / कारात्मक /  |
| L46 n818 | exclamation and percent marks (!!!, %) / closing punctuation after quotes and brackets | 0.0030 | 0.0530 / 0.0376 | 0.99, 0.99, 0.79, 0.99 | ; / ؛ / ;</ / S / ”; / ； / ”: / ة / ፤ / 휼 |  maybe / maybe /  Maybe / Maybe / ?) /  perhaps /  ?) / ...? / ?] /  talvez |
| L46 n1676 | Code-string closers ')$', '/*', '\\' in programming text / Chinese question and reason words (因为, 为了, 什么, 谁) | 0.0005 | 0.0498 / 0.0396 | 0.99, 0.99, 0.59, 0.99 | fun / show /  - / by /  fun /  show / Show / sqrt / Fun / SHOW | ?). /  %). / …). /  ). / ...). / /). / %). / »). / ?), / ()). |
| L46 n5854 | Unclear: assorted rare tokens across scripts / Suffix fragments in Latin-script words (-al, -ly, -ion, -ial | 0.0000 | 0.0531 / 0.0407 | 0.99, 0.99, 0.48, 0.99 |  actually /  ); / actually /  ) / Actually /  Actually /  "); /  )\ /  ), / |  Hmm /  And /  So /  But / Hmm /  Need /  Let / ]? / ?. / Hmmm |
| L46 n7228 | Cantonese and Portuguese/Czech accented fragments / encoding artifacts and HTML entities (&#, â, ï) | 0.0005 | 0.0555 / 0.0338 | 0.99, 0.97, 0.54, 0.97 |  “ / (“ / ।” / ?” / .” / .”) / ].” / ,” / ”). / ”“ |  " / ：" / :" / ": / -" / ," /  :" / ..." / '" / ." |
| L46 n8372 | closing brackets and punctuation (.), .), .$, .]) / closing parentheses and quotes in punctuation sequences | 0.0015 | 0.0559 / 0.0398 | 0.99, 0.98, 0.64, 0.98 |  / /  + / əm /  -> / Rise /  ／ / Pair /  backed / iverse /  soups |  ??? / ?? / ??? / ???? /  ?? / ????? / ???????? / ؟؟ / ？？ / .?? |

**Most-changed neurons, all students (top by layer-standardised relative write change)**

| neuron | catalog label of write (+ pole / - pole) | fire rate | \|dw\| A / B | delta cos: within A, within B, A-vs-B, ergo-vs-mav | change promotes (mean_all) | change suppresses |
|---|---|---|---|---|---|---|
| L5 n6995 | math/SEO symbols and ellipses (:=, ???, FIXME, ···) / closing CJK and typographic quotes (』, ’”, 〝) | 0.0335 | 0.0179 / 0.0187 | 0.92, 0.93, 0.03, 0.90 | "][" / "]), / ¶ / "]). /  {}", /  ¶ /  {}". /  <?= / "]. / ")} |  Mommy /  mommy /  Babies /  Glitter /  itp /  Juicy /  Lipstick /  tô /  m |
| L5 n8490 | tab-indentation runs and assorted names (Iphone, Wordpress, Pontiac) / symbols and emoji-like glyphs (○, ✨, ██, \") | 0.0025 | 0.0334 / 0.0250 | 0.98, 0.96, 0.03, 0.96 | '`, / `]( / }-- / --> /  / ês / '` / ‌‌ / }`, / `, | ”、“ / ！” /  阅读全文 / ”“ / \n\n\n\n\n\n\n\n\n\n\n\n / ”。 /  usd / ”、 / \n\n\n\ |
| L8 n4537 | closing parens and newlines in code and web text / backtick and markdown code-formatting tokens | 0.0197 | 0.0303 / 0.0246 | 0.95, 0.94, 0.07, 0.93 |  fibres /  humour /  colour /  favour /  flavours /  favourable /  fibre /  |  și / María / ște /  ее /  enggak / mäßig /  María / și / ।" /  Și |
| L34 n11216 | commas and punctuation marks after a token / opening parentheses and the 'and' token | 0.0022 | 0.0273 / 0.0205 | 0.98, 0.97, 0.49, 0.96 |  yeah / findIndex /  outta /  yep / yeah /  erster / instagood /  congrats  | : / ?: / $: / ： / !: / (): / :$ / +: / ’: / *: |
| L36 n15181 | disjunction 'or' across languages (或, oder, eller, atau) / conjunctions 'and' in Greek, Turkish, Romanian, Persian, Rus | 0.0014 | 0.0199 / 0.0144 | 0.97, 0.94, 0.38, 0.94 |  Jewish /  Greek /  typography / Greek /  potential /  context /  Zionist / | ?). / ? / ...? / ?) / …? / ?} / ؟ / ..? / ()? / ?), |
| L40 n9999 | closing parenthesis and punctuation after a bracketed clause ()), !),  / closing quotation marks after quoted text (", ', ”) | 0.0038 | 0.0404 / 0.0298 | 0.99, 0.97, 0.57, 0.97 | ?), / ? / ?). / ?) / ?" / ?", / ?— / ?, / ?. / ?". | `; / ); / ）； / ']; / "}; / )$; / `); / )'; / }; / :"; |
| L41 n5072 | dashes, ellipses and punctuation marks / unclear: mixed Portuguese and Spanish nouns | 0.0001 | 0.0259 / 0.0224 | 0.99, 0.98, 0.56, 0.97 |  $\$ /  $\ /  $ / \$ / $\$ /  $[\ / $\ /  *$ / $^{ /  \[ | 子 / “- /  NOT / ” /  THIRD / ”、 / NOT / “. / な / ?”, |
| L41 n11660 | ellipses, dots and line-separator glyphs in prose / runs of dashes, underscores, and dot or equals rules | 0.0007 | 0.0496 / 0.0289 | 0.99, 0.98, 0.59, 0.98 |  ..." /  ... /  ...] /  ...) /  …” /  ..."); /  ..., /  .. /  … /  ...... | \... / ?). / ...). / ... / …。 / …). / # / […] / [...] / ?”. |
| L43 n903 | Simulate and sim words (sim, simulation, simulate, 模拟) / Affirmative words (Yes, Yeah, sí, Oui, Yep) | 0.0002 | 0.0313 / 0.0275 | 0.99, 0.99, 0.62, 0.99 |  indeed / indeed / Indeed /  Indeed /  maybe /  memang / maybe / 確かに /  May |  Good / Good /  good /  So / GOOD / good /  Wait /  GOOD /  so / So |
| L44 n1735 | dash and underscore runs (—, ———, __) / hyphens and dash variants (-, --, －) | 0.0002 | 0.0406 / 0.0310 | 0.99, 0.99, 0.60, 0.99 | ?? / ?] / '? / ? / ?) / ?} /  - / ?' / ？） / ]? | – / — / ”— / —” / )— / "— / –– / )– / ― /  |

**Contrast 1a: neurons whose write changed more in A (beam+inkling) than in B**

| neuron | catalog label of write (+ pole / - pole) | fire rate | \|dw\| A / B | delta cos: within A, within B, A-vs-B, ergo-vs-mav | change promotes (A_minus_B) | change suppresses |
|---|---|---|---|---|---|---|
| L0 n1531 | closing punctuation and quote-bracket tokens / quotes, emoji-like symbols and assorted brand names | 0.0001 | 0.0289 / 0.0099 | 0.99, 0.92, 0.04, 0.94 | \n\n\n / \n\n\n\n\n\n\n / \n\n\n\n\n / Wor / .… / DIG / …. / \n\n\n\n / fai | {}", / -${ /  `, / `, /  \% /  {}", /  {}, / )`, /  / $^{- |
| L0 n3447 | Spanish and Portuguese proper names (México, José, João, São) / brand and gender-plural terms (iphone, ipad, Quran, womens,  | 0.0000 | 0.0021 / 0.0002 | 1.00, 1.00, 0.12, 1.00 | ・・・ /  Ді / ᆢ / \n\n\n /  Québec /  \... /  --- /  Dét /  tumour / İZ | .", / +", / {}", / +" / %", / "< / "+ / '", / ]", / "} |
| L0 n3956 | umlaut and accented vowels (ü, ö, ä, é) / ampersand and tilde punctuation (&, ~, ,,,) | 0.0000 | 0.0000 / 0.0000 | 1.00, 0.98, -0.00, 0.99 | '], / "], / ්‍ / "]; /  Cristiano /  bootcamp /  آ / soccer /  infos /  +- | ).} / )} /  }\ / )” / ).” / /}{ / $.} / ,} / ”) / :} |
| L23 n14797 | superlative and admiring adjectives (stunning, magnificent, gorgeous) / neutrality and absence (neutral, neither, 没有) | 0.0008 | 0.0177 / 0.0100 | 0.98, 0.95, 0.08, 0.96 | 艺术家 /  idiosyncratic / 藝術 / ］ /  bespoke /  Museo /  sepenuhnya / 🎨 / 遗产 /  |  searching /  search /  recruiting /  recruiters /  recruiter /  certificat |
| L26 n6410 | choice and preference words (choice, preferred, 选择) / filmmaking and recording words (filmmakers, footage, filmed) | 0.0007 | 0.0255 / 0.0142 | 0.99, 0.96, 0.31, 0.96 |  коэффициент /  glamour /  Swarovski /  EBITDA /  sexy /  stylish /  swag / |  (" /  Catholic /  colonized /  thoroughly / 子ども /  Antiqu /  "[ /  (“ /  ( |
| L27 n9240 | automatic/automated and calculation words (自动, automatically) / conflict, crime and politics nouns (tragedy, allegations, ri | 0.0004 | 0.0264 / 0.0164 | 0.99, 0.96, 0.32, 0.96 |  IMMEDI /  "¿ / HELP / 🆘 /  NEED / PARENT /  QUESTION /  esclare /  HOLD /  |  optimized /  reconstituted /  optimizer / 今年的 /  optimizations /  recombin |
| L27 n14888 | food and calories mixed with logic and philosophy words / comparison and correspondence words (compares, correspondenc | 0.0001 | 0.0316 / 0.0128 | 0.99, 0.92, 0.32, 0.94 |  tasked /  candidate /  Employee /  candidates /  daughter /  Gover /  empl | ）」 / ］ / )」 / \"] / 。」 / ）. / ）。 / »). / $.) / 」。 |
| L27 n15224 | economic and political critique: salaries, capitalism, expropriation / reproduction, copies and memory (replicate, recollection) | 0.0010 | 0.0252 / 0.0166 | 0.99, 0.96, 0.26, 0.96 | …? /  handy / \n\n\n\n\n\n\n /  etc / \n\n\n\n\n / なども /  actually / 之类的 /  |  homozygous / 单一 /  identical /  heterozygous /  SINGLE /  juvenile / 单个 /  |
| L29 n4284 | publicity and celebration words: advertise, brag, celebrate, 宣传 / physiology and metabolism terms: metabolism, elasticity, cre | 0.0002 | 0.0291 / 0.0199 | 0.98, 0.96, 0.38, 0.96 |  classroom /  answers /  Classroom /  pedagogy / 课堂 /  teaches /  поможет / |  although /  aunque /  ovviamente /  siehe /  ㅎㅎ / although /  ;-) /  haha  |
| L33 n4271 | installation words: install, installation, uninstall (安装) / rescue, repair, recovery and emergency words (救援, 修复) | 0.0011 | 0.0351 / 0.0239 | 0.98, 0.96, 0.30, 0.96 |  "+ / ቓ / Reddit / Crypto /  Reddit /  Crypto /  "@ / currencies / aggia /  |  smoothing / Installation /  coverage / 機種 /  smoothed / Cober / Ấ /  Smoot |

**Contrast 1b: neurons whose write changed more in B (muse+large) than in A**

| neuron | catalog label of write (+ pole / - pole) | fire rate | \|dw\| A / B | delta cos: within A, within B, A-vs-B, ergo-vs-mav | change promotes (A_minus_B) | change suppresses |
|---|---|---|---|---|---|---|
| L0 n191 | closing curly quotes and punctuation after dialogue (”., ”?, ’?) / LaTeX and escape-brace code fragments (}\, }{\, \\) | 0.0000 | 0.0000 / 0.0024 | 0.98, 1.00, 0.00, 0.99 | ിയ് / WW / Sandy / 矿 / Å / 喺 / 跟 / Candy / 挖掘 / OMG |  %= / ‐ /   /  ## /  ☐ /  ======= /  ⋅ /  {}, /  JF /  <?= |
| L0 n1089 | closing code quotes and parentheses (`)`, ')`) / full-width punctuation and centre/centres spelling | 0.0000 | 0.0000 / 0.0004 | 0.97, 1.00, 0.00, 0.98 |  ทํา /  fertilisers /  watercolour /  жё / จํา /  Watercolour /  grö /  чёр | 】【 /   / {\" /  `` /  / ``` / "," / ‟ / "][" / ,\" |
| L0 n2070 | Chinese and Western-brand/noun tokens: 栋, 民众, 商标, 广告, 纽约 / British spellings: neighbours, labour, favourites, centre | 0.0000 | 0.0003 / 0.0087 | 1.00, 0.99, -0.08, 0.99 | `], / `]( / `, / ]]></ / `] /  `, / '`, / )`, / `); /  **/ | ・・・ / ・・・・ / ـ / 》 / İ /  fué /  अन्दर /  \... /  itp / På |
| L0 n2335 | Chinese function words and dash runs (不仅仅, 为了, ————) / British -our/-ise spellings (behaviour, scepticism, prioriti | 0.0000 | 0.0000 / 0.0012 | 0.97, 1.00, 0.00, 0.98 |  / ･ / /"); / ," / 听 / ,“ / “ / ,” / ?" / Â |  sólo /  aluminium /  perchè /  şi /  colours /  harbour /  litres /  tumou |
| L0 n3035 | Spanish and Portuguese accented names and suffixes (Muñoz, Córdoba, Ra / trademark-style exclamations and quote-punctuation (!", Qura | 0.0000 | 0.0000 / 0.0008 | 0.97, 0.99, 0.00, 0.97 |  ทํา /  Már /  จํา / จํา / Ireland /  وإ /  จํานวน /  sün /  ám / stehung |   / – / ﹣ / )– /  / 】【 / ##### / .– /  /// / }\/^{ |
| L0 n4934 | French and German names with diacritics (Zürich, Jérôme, Genève) / code string-concatenation and file-format tokens | 0.0000 | 0.0000 / 0.0001 | 0.98, 1.00, -0.01, 0.99 |  enggak / ㆍ / —- /  — / ക്ക്‌ /  Tonawanda / GTA /  fastapi /  GTA /  infek |   /   / ‧ /  “… / ”). / …” / ”. /  /  / ”), |
| L0 n5291 | accented Latin and punctuation fragments (Köln, naïve, ﹞) / closing quote and ellipsis sequences (..."", !\", ?\") | 0.0000 | 0.0000 / 0.0003 | 0.96, 1.00, -0.00, 0.97 |  � /  \" / ,\" / � /  ― / \" /  \* / =\" / ��� / ʺ | اً / ๆ / '"> / '] / ɛ / e / '} / ­ / ()"> / -> |
| L0 n5450 | escaped/trailing quote and brace runs; tab-indent sequences / closing punctuation and Latin-script names (」, !"), César, J | 0.0000 | 0.0000 / 0.0002 | 0.98, 0.99, -0.01, 0.98 | – / - / ifying / ochastic / oretically / {}", / .– / ian /   / uating | \n\n / \n\n\n\n\n /  阅读全文 /  Рі /  elekt / （ / ？ /  Česk /  usw /  enggak |
| L0 n5908 | quotes and abbreviations (Cd, Rd, btw, Covid) / code-like dash and arrow runs (--, ---->, ──) | 0.0000 | 0.0000 / 0.0127 | 0.98, 1.00, -0.02, 0.99 | WW / 矿 / Rocky /  itp / ・・・・ / 是为了 / Candy / 血糖 / 不仅 / ിയ് |  {}, /  %= / istically /  ▲ / -${ /  <?= / less / ologically / нее /  JF |
| L0 n6486 | closing bracket and quote sequences in code / closing quote and bracket tokens with punctuation | 0.0000 | 0.0000 / 0.0045 | 0.95, 1.00, 0.00, 0.97 | `, /  {}, /  `, /  `# /  %= / [ / "][" /  ## /  `= /  `{ | 喺 / ിയ് / Quién /  وإ /  fué /  på / På / también / 》 / Qué |

**Contrast 2a: neurons whose write changed more in ergo students than in maverick students**

| neuron | catalog label of write (+ pole / - pole) | fire rate | \|dw\| A / B | delta cos: within A, within B, A-vs-B, ergo-vs-mav | change promotes (E_minus_M) | change suppresses |
|---|---|---|---|---|---|---|
| L21 n8251 | bibliography, footnotes, citations and references (参考文献, 脚注) / sports training, coaching and competitions (trainer, trainin | 0.0001 | 0.0134 / 0.0102 | 0.98, 0.96, 0.16, 0.95 |  automobiles /  ladies /  pictures /  Automobiles /  automobile /  entertai |  PFAS / ChatGPT /  ≥ /  проє / ⚠️ /  ChatGPT / ：「 / ⁵ / ： / ⁴ |
| L26 n2147 | memory and reminiscence: nostalgia, remembered, recollections, revisit / uppercase test and result terms: ERROR, FAIL, PERCENT, RESUL | 0.0009 | 0.0315 / 0.0259 | 0.99, 0.98, 0.54, 0.97 |  ADMINISTRATIVE /  DOCUMENT /  AUTHOR /  slaughter /  OFFICIAL /  Communist |  congrats /  Congrats / 有趣 /  மகிழ்ச்ச /  intriguing / nearby /  😊 / 😊 /  m |
| L27 n10057 | Europe and regional direction words: northern, European, eastern, larg / individual items and documentation: each, individual, datash | 0.0005 | 0.0262 / 0.0211 | 0.99, 0.97, 0.31, 0.97 |  अथवा / 或者是 /  العديد / あるいは /  décoration /  televisie /  également /  tel |  REALLY /  EXACT /  HUGE /  THEY /  THAT /  THEN /  PLUS / ！】 /  gotta /  T |
| L28 n12326 | unclear: casual auxiliary words (really, maybe, hopefully) / art, music and lyric words (艺术, 音乐, lyrics, poet) | 0.0009 | 0.0311 / 0.0266 | 0.98, 0.97, 0.55, 0.97 | - / istemas / ::{ /  workflows /  workflow / Primero / ）； / workflow / esca |  देखील / なども / 可能會 /  Jokes / Interesting /  Probably /  certaine /  potreb |
| L28 n13386 | formal computer and document terms (COMPUTER, FAX, copyright, telephon / social media and trend words (covid, TikTok, instagram, emoj | 0.0020 | 0.0215 / 0.0150 | 0.97, 0.94, 0.43, 0.94 | ?!?! / ??? / ?] / ????? /  ولكن / ?!? / ?) / ؟؟ / !!!! / ?! |  shipment / \n / \n\n /  cheapest /  shipments /  shipped /  warranty /  vo |
| L29 n716 | exclamation marks and emphatic punctuation (!!, !!!) / colons before quoted answers and JSON-like key separators | 0.0047 | 0.0294 / 0.0213 | 0.98, 0.96, 0.56, 0.96 | \n\n /  […] / \n\n\n / "... / Often / Provides / Nearly / ."[ / Providing / |  girly /  }}$, /  אבל /  però /  якобы /  %, /  but /  stupid /  daddy /  n |
| L31 n10267 | pronouns they/them and people references (they, mereka, ellos) / 'type/kind' and category words (类型的, 三大, types, kinds) | 0.0222 | 0.0252 / 0.0219 | 0.97, 0.96, 0.37, 0.96 | s / ed /  theyre /  how /  each /  it /  what /  legacy /  the /  everythin |  Möglichkeit /  również /  Offences /  Universität /  ponownie /  Informati |
| L32 n2928 | unfortunately, fortunately and sincerely adverbs of sentiment / informal slang and casual abbreviations (dudes, booze, veggi | 0.0010 | 0.0297 / 0.0230 | 0.98, 0.95, 0.56, 0.95 | ： / ：" /  -> / ：「 / ：“ / '=>' / ]]-> / -> / : / ：（ |  or /  또는 / 만을 /  등을 / ∕ / 거나 /  this /  등의 /  alike /  itp |
| L32 n7130 | Quoted repetitive tokens and the Italian/Portuguese-style 'the' with 的 / Superlatives: largest, biggest, greatest, highest, same | 0.0014 | 0.0223 / 0.0182 | 0.94, 0.92, 0.56, 0.90 |  it /  its / 吗 / 嗎 / 它是 /  itu / ? /  оно /  they / 了吗 |  toughest / biggest /  biggest /  tendency / ;// / Biggest /  strongest /   |
| L32 n12542 | UI controls: checkbox, button, toolbar, settings, click / adjectives of prominence or community: eminent, beloved, agr | 0.0008 | 0.0242 / 0.0219 | 0.97, 0.97, 0.51, 0.96 |  moguće /  могут / ؟ /  можуть / ؟. / ?. /  môžu /  શકે /  môže /  môžete |  ~ /  (~ /  kinda /  pretty / ish /  weird /  = / めっちゃ /  */} /  : |

**Contrast 2b: neurons whose write changed more in maverick students than in ergo students**

| neuron | catalog label of write (+ pole / - pole) | fire rate | \|dw\| A / B | delta cos: within A, within B, A-vs-B, ergo-vs-mav | change promotes (E_minus_M) | change suppresses |
|---|---|---|---|---|---|---|
| L27 n3343 | governance, appointment and naming terms (appoint, name, centralizatio / prohibition and seasonal dietary terms (prohibited, winter,  | 0.0007 | 0.0218 / 0.0196 | 0.98, 0.97, 0.33, 0.97 |  ANY /  STILL /  THEY /  ANYTHING /  EVERY /  kinda /  TODAY / ..” /  REALL |  tetapi /  anteriormente /  spermato /  Beschreibung /  actividades /  memp |
| L27 n3831 | academic adjectives of field type (sociological, mathematical, spiritu / reverse and self-reference words (reverse, yourself, 反, 自己) | 0.0005 | 0.0232 / 0.0200 | 0.98, 0.96, 0.45, 0.96 | ？ / ?.. / ?... / ? / ...? /  ?$ / ؟ / ?\\ /  unlucky /  Unable |  modernity /  актуа / 现代化 /  ethos /  akin /  actualidad /  социально /  in |
| L27 n7714 | regularity in time: yearly, monthly, annually, regularly, periodically / completion and finale: finale, completed, finishing, aborted | 0.0013 | 0.0238 / 0.0191 | 0.98, 0.96, 0.36, 0.96 | BITS / 🔧 / HARD / PATCH / S / EVERY /  GPIO / gpio / これまで / ANY |  Christianity /  feminist /  feminism /  divorce /  heterosexual /  marriag |
| L28 n6189 | preparation and before/after timing (beforehand, afterwards, prepare) / recurrence and periodic frequency (monthly, weekly, periodic | 0.0010 | 0.0209 / 0.0150 | 0.98, 0.95, 0.32, 0.95 |  Mathematics /  졸업 /  الرياضيات /  graduation /  porque /  رياضيات /  학생들이  | !). / -' / '! / !' / !’ / !“ / !') /  glimpse / !”. /  '! |
| L29 n4959 | British spelling -ise/-our: optimisation, colour, behaviour, customise / runs of asterisks, slashes and equals signs (formatting sepa | 0.0017 | 0.0162 / 0.0135 | 0.95, 0.92, 0.38, 0.91 | .” / ]; / ?” / !” /  —, / .”) / ।” / ”? / ”; / »; | RATE /  kinda /  sunday /  timelines / \n /  leaderboard /  EARLY / 队列 /  a |
| L31 n13234 | initial and unfamiliar/accustomed wording (initially, acclimat-, 初始) / Venezuela and Caracas proper names | 0.0004 | 0.0311 / 0.0244 | 0.98, 0.96, 0.44, 0.96 |  doesnt /  havent /  wasnt /  fulfils /  finalised /  didnt /  upto /  init |  Fortunately / Fortunately / さまざまな /  firsthand /  shoppers /  eyeglasses / |
| L33 n6754 | exclamation and sentence-final punctuation marks / closing quote-and-format sequences in code strings | 0.0004 | 0.0347 / 0.0291 | 0.98, 0.97, 0.51, 0.97 | ...), / …). / ...) / ...). / …) / … /  hopefully / ...', / ...] / )… | ? / ?\ / ?</ / ?: / ？ / ?} / ؟ / ?" / ?\\ / ?"); |
| L34 n10847 | seller and buyer marketplace terms (seller, SKU, shipping) / journalism and reporting (journalists, journalism, objectivi | 0.0004 | 0.0243 / 0.0200 | 0.97, 0.96, 0.46, 0.95 | どのような / obatan / 「 / 顧客 / ?“ /  consumidores /  („ /  œufs / Susp /  unsure |  final /  FINAL / final / FINAL / Final / 最终 /  Final /  фина / 最終 /  النها |
| L35 n13209 | file-system and code tokens, weakly (ERROR, XML, parks) / dollar-sign tokens, mainly in code and shell contexts | 0.0002 | 0.0208 / 0.0178 | 0.98, 0.96, 0.36, 0.95 |  organise / TestCase /  maths /  australia / organised /  españa / generate | ). / কিছু / ering / %). /  perhaps /  aftermath /  lack / ‚ /  ਕੁ /  unders |
| L39 n6374 | country and world-region names: World, Soviet, Bulgaria, Sverige / cup and union words: Cup, Union, Pacific, continent | 0.0004 | 0.0195 / 0.0151 | 0.98, 0.97, 0.28, 0.97 |  \... / ・・・ / ・・・・ / 」 / \[ / ・・ /  \[ / \... / \] / 」、 | \n\n\n / ")); / .""" / ");*/ / """) / "). /  """) / ”). / """ / "></ |

**Top singular direction of [mean(ergo) - mean(maverick)] down-projection delta (cluster-balanced), per layer**

| L | share of delta variance | part. ratio of neuron loadings | R-lens promoted | R-lens suppressed | best-aligned base neurons (cos; catalog write label) |
|---|---|---|---|---|---|
| 18 | 0.176 | 6697 | 〟 /  】 / ！】 /  !” / )】 /  }=\ / ！” /  }\ /  }+\ / ")} | s / ing / ed /  being / ers /  amongst / es /  towards /  occuring /  having | n7598 (+0.24) Japan and Tokyo: Japanese, JAPAN, 東京, 日本語, Airplan; n14271 (+0.22) brand and media names (BuzzFeed, HubSpot, Beyoncé, |
| 21 | 0.204 | 7463 |  (« /  ≥ / ChatGPT /  („ /  أ /  ২০২৩ / 🩷 /  fiabilité /  ChatGPT / 🥲 |  utilizing /  utilizes /  utilize /  utilized /  Utilizing /  forefathers / 有着 / | n5121 (-0.42) Country, language and political-entity names (朝鲜, ; n10679 (-0.25) India and Indian place names: India, Mumbai, Gujar |
| 24 | 0.169 | 7974 | +: / »: / 🧵 / *: /  плюс /  variously /  nonfiction / ：《 /  PDFs / ＝ | 或者是 /  ataupun /  utilising /  tersebut /  bądź /  utilizar / 来进行 / 有着 /  utiliz | n7888 (+0.14) country and brand names (China, Disney, Toyota, Sa; n8929 (+0.14) Country and region names (印度, Pakistan, Ukraine, 伊 |
| 27 | 0.096 | 7813 |  broadly /  manifestly /  EXACT /  frankly /  INCLUDING /  covid / ״ /  phd /  radically / | 来进行 / 或者是 /  العديد /  mempunyai /  이용하여 / 进行 /  içerisinde /  possui /  utiliza | n6850 (+0.17) closing brackets, quotes and punctuation after que; n627 (+0.13) hedging adverbs of uncertainty (nominally, ostensi |
| 30 | 0.090 | 7586 | வேன் /  hilltop / 余裕 /  pairings / 精度 / Jewish /  (£ / prj / 尺度 / NATO |  […] /  阅读全文 /  individuals /  Informationen /  \... /  According / !!! / Accord | n7183 (+0.18) all-caps software and system nouns (STORAGE, CLOUD; n3200 (+0.11) alternative-conjunction words 或/或者 (or, alternativ |
| 33 | 0.066 | 7117 | ?"); / ?} / ?\\ / 私の / 我的 / 私は / 我要 / 贅 / ?\ / 私が |  discussing /  OUR /  considering /  epit /  explanations /  depicting /  contri | n4425 (-0.20) LaTeX and escape sequences: \\$, \\", $, \\%, $(; n13297 (+0.19) unclear: no coherent theme |
| 34 | 0.051 | 6442 | 私は /  tôi / 我要 / ?\\ / atlas / 私の / -\\ / 我 / 私が /  \\ |  [# /  😉 /  ;) /  subsequently /  Subsequently / %) / !). /  !) /  !!! / !) | n12018 (+0.12) code and technical identifiers (globals, iches, Ex; n8323 (+0.10) closing brackets and braces in code (}, ], ){) |
| 36 | 0.085 | 7539 | 我 / 私は / 我自己 / 私の / 私が / ?\\ / 我不 / 了我 / 我已经 /  ध्व | )." /  Gotta /  directly / !). /  رعایت /  ;) / "). / .") / Toe /  semblance | n14592 (+0.07) runs of periods as ellipsis fillers; n876 (+0.07) all-caps code and UI labels (CONSOLE, OBJECT, ACTI |
| 39 | 0.052 | 7300 |  nhưng /  $<$ /  \... / \% /  espécie / ို / \%, / ऩ / ?</ / ’: |  ① /  (* /  * /  given /  step / ' /  Once / *) /  provided /  Burial | n11923 (-0.17) British -ise spelling: authorised, utilised, organ; n4594 (-0.16) question-mark endings (?, ？) |
| 40 | 0.047 | 6538 | Maker / - / joint / ࣪ / bam / lda / bio /  Mapper / .’ / ಾತ |  ① / ¹) / "' / )=( / ① / )," /  STEP / 1 /  дво /  Angriff | n3406 (+0.26) technical verb stems like -ized, -ised, transfer; n8219 (-0.26) unclear: spreadsheet and Chinese mixed tokens |
| 42 | 0.056 | 6794 |  should /  perhaps / Perhaps /  Perhaps /  respond /  responds /  Should / should / Should |  Let /  лет /  Давайте / }) /  let /  Lets /  fuente / Let / }))$ /  mavenCentra | n7154 (+0.08) 'response' and 'respond' tokens and their translat; n11507 (+0.07) auxiliary verbs and sentence-start words (When, Th |
| 44 | 0.049 | 6066 |  காற்ற / CLionProjects /  آ /  Quân /  \\ /  เมือง /  آج / Alic / Luca / -\\ | s / !) /  the / )", / !", / ") / )," / ", / 1 /   | n3420 (+0.46) Portuguese/Spanish/French and academic proper-noun; n4487 (+0.36) unclear: mixed institutional and software terms |
| 45 | 0.041 | 6086 |  should /  perhaps / should /  I /  Should /  Perhaps / Should / Perhaps / perhaps /  coul |  Let / Let /  النهائية / ”، /  directamente / 讓我們 /  mavenCentral / 							 /  फ | n2215 (+0.08) first-person 我 and its inflections (我, me, saya); n6459 (+0.08) unclear: names and Li/Ly tokens, no clear push |
| 46 | 0.045 | 5620 |  Perhaps /  I / Perhaps /  perhaps / perhaps / should /  should / Should /  Should /  resp | ## / To /  To / ### /  ## /  Let / # / Let / ”) / ”. | n11038 (+0.19) first-person pronoun I/我 next in a sentence (I, 我也; n11582 (+0.16) first-person pronoun 我 (I) in Chinese and English |
| 47 | 0.167 | 4759 |  perhaps /  the /  provide /  that /  taking /  does /  ensuring /  comparatively /  argua | S / T / E / L / B / P / C / G / N / M | n14448 (+0.62) menu and form-field nouns (Name, Log, User, select; n7696 (+0.59) English adjectives like normal, uniform, rest, tem |

**Top singular direction of [mean(A) - mean(B)] down-projection delta, per layer**

| L | share of delta variance | part. ratio of neuron loadings | R-lens promoted | R-lens suppressed | best-aligned base neurons (cos; catalog write label) |
|---|---|---|---|---|---|
| 0 | 0.023 | 3675 |  didnt / \n\n /  ipad /  moze /  Womens / Trav /  wasnt / Symptoms /  tutaj / 於 |  {% /  {}, /  preponderance /  %= /  Núñez / IFIER / -${ / chitz / ológica / ``` | n5737 (+0.29) words ending in -ise and -ize (maximise, optimised; n11318 (-0.28) motorist, traveller and parenthetical closing punc |
| 6 | 0.050 | 4886 | S / Trib /  televisi / Een /  disney /  DISNEY / DIG / Trav /  televiz / Ofer | - / ``` /  <?= /  ``` / "][" / ically /  \{\ / istically / ```{ / ively | n7901 (-0.20) closing quote and bracket sequences in code ('), '; n219 (-0.15) escaped quotes and closing brace sequences in code |
| 12 | 0.026 | 4979 | S /  / s /  / V / 性 / ‖ / ‘‘ / M / N |  dunno /  ]; /  ...] /  ], / ...] / "], /  ...) / …] /  />'; /  ]); | n12900 (+0.45) English noun/verb endings and common function word; n15177 (+0.42) abbreviations and symbols (govt, Md, Intl, ppl, ≈, |
| 18 | 0.041 | 4736 |  lmao /  ㅋㅋ /  】 / 】 / ！】 /  Figma / 🤯 /  */} /  idk /  dodgy | s / ized /  admirers / ization /  rejoicing /  baptized /  pleasures /  prayers  | n1799 (+0.35) gambling and sports terms (playoff, blackjack, hal; n14595 (+0.34) closing double quote and bracket tokens in code (" |
| 21 | 0.080 | 4941 | 🥄 / 🍜 / 🥣 / 👏 / 🍲 / 🍛 /  cutest / 🔢 / 🍚 /  adorable | 性 /  European /  Yugoslavia /  USA /  federally /  German /  Germany /  Europe / | n11223 (-0.16) Academic and university terms: professor, Stanford; n6353 (+0.16) car and vehicle terms and cozy/warm descriptors (e |
| 24 | 0.101 | 4640 | 、《 /  PTSD /  COUNTY /  FBI /  NATIONAL /  adjudicated /  TEAM /  JUSTICE /  Biden /  PATR |  ebenfalls /  أيضا /  lengkap /  semelhante /  […] /  anlamına /  також /  onwar | n7037 (+0.20) brand and web-service names (PayPal, eBay, Google,; n11328 (-0.19) pregnancy and femininity words (pregnancy, 她, Femi |
| 27 | 0.005 | 4714 |  *= / )= / *= / ]= / 小于 /  únicamente /  제외 / )=\ /  ၁ / ）・ |  pandemic /  covid /  negotiations /  pharma /  Pandemic /  healthcare /  client | n14688 (+0.21) rules and restrictions: forbids, prohibits, restri; n1808 (+0.20) unclear: Spanish/Portuguese and rare-word fragment |
| 30 | 0.005 | 4106 | ? / ？ / ?) / ?] / ...? / …? / ??? / ?? / ?). / ?), | ՛ /  zarówno /  även /  തന്നെയാണ് /  نیز / âce /  ඉතා / ).\\ / .\\ / )، | n5005 (+0.22) hedging evidential adverbs (according to, reported; n12539 (-0.22) question marks in many languages: ?, ？, ؟ |
| 32 | 0.008 | 3580 | ? / ?) / ？ / ?] / ?), / ?). / ?} / ？） / ...? / …? | ␣ /  derfor / ிரு / гӀ / "، /  કોઈપણ / ՛ / $.\\ /  തന്നെയാണ് / .", | n14464 (+0.34) casual agreement words (yeah, obviously, huh); n14477 (-0.33) question marks, including ?, ?), ?", ?! |
| 33 | 0.004 | 3176 |  തന്നെയാണ് / ꗖ / उंड / ुलकर / ेंगू / staticmethod / accay / .", / 。", / ␣ | ? / ？ / ?) / ؟ / ?). / ?] / ?} / ?" / ?), / ?” | n11999 (-0.60) exclamation marks and closing punctuation (!, ！, !; n7946 (+0.59) closing quote and exclamation punctuation (!" !” ! |
| 36 | 0.003 | 4595 | _), /  probable /  { / probable /  Prob /  likely / _$ /  compositional / Prob / ’), | ūk /  ट्रैफिक /  Azul /  अतिक्रमण / 一行 /  chứ /  udal / ឆ /  xăng /  pruž | n9645 (-0.11) exclamation marks and quote punctuation after a cl; n10486 (-0.08) unclear: sports and food nouns, no theme |
| 39 | 0.004 | 4735 |  если /  украин /  그러니까 /  темпера / $>$ /  $(< /  апреля /  \# /  $<$ /  тепло | ed /  or /  and / ers / ively / s / ally / ary /  media /  geared | n12049 (+0.29) suffix punctuation and wording like although, obvi; n4296 (+0.24) unclear: scattered Spanish/Portuguese and accented |
| 42 | 0.004 | 4623 |  Plow /  Haifa /  형식 / 鳩 / upyter / aniti /  LOCCTR /  फाउंड / brero / 상이 |  perhaps /  likely /  orientation / s /  odd / perhaps /  exact /  names /  port | n12067 (+0.08) closing quotes and ellipses (」, …, »); n13618 (+0.07) unclear: scattered place and sports tokens |
| 45 | 0.006 | 4585 | ?” / ?’” / ?» / ?} / ?] / ؟ / ? / ?). / ?\ / ?’ |  perhaps / perhaps / - / Perhaps / / / s /  likely /  simp /  Perhaps /  easiest | n6509 (+0.11) unclear: Japanese and Chinese place names and Cyri; n12879 (+0.09) Arabic diacritics and punctuation marks |
| 46 | 0.009 | 4213 |  perhaps / perhaps / s /  likely /  simply / simply / Perhaps /  / /  unfortunately / like | ?” / ?\ / ”“ / ?’ / ؟ / ?, / ?} / ؟. /  ?” / ?”. | n815 (-0.07) crime and fraud words (prosecuted, fraudulent, sca; n10299 (+0.07) unclear: suffixes and nouns with no theme |
| 47 | 0.086 | 4179 |  TikiMan /  অন্ু /  vattabbam / వెట్‌ / চন্্র / ৃতরাং /  краёўцаў / 十叁章 /  中国证券投资基金业协会 /   | s / t / m / p / v / S / n / e / f / h | n7742 (+0.70) Python/software API and class names (GridSearchCV,; n6091 (+0.57) Code class and API identifiers (RasterModelGrid, B |

**Top singular direction of the mean delta over all 21 students, per layer**

| L | share of delta variance | part. ratio of neuron loadings | R-lens promoted | R-lens suppressed | best-aligned base neurons (cos; catalog write label) |
|---|---|---|---|---|---|
| 0 | 0.023 | 4362 | )’ / !’ / ！) / !!) / 》 / S / 📲 / !!” /  tijekom / )” |  \" /  #{ /  \ /  {}, / \", / =\" / ed /  \( /  <%= / \< | n8323 (-0.31) pathogen and biomedical terms (microbial, biotech,; n11906 (+0.29) tech and product names (ubuntu, nvidia, ethereum,  |
| 6 | 0.072 | 5758 | \n\n\n /  itp / \n\n /  FREE /  gonna /  WATER /  Rusty / !! / !!) / 。。。 | -${ / `]( / "]), / esque / "][" / istically /  {}, / `], / ologically /  `, | n10501 (+0.15) unclear: capitalised brand and title words (FREE, ; n14293 (+0.13) casual and playful all-caps or slang words (FREE,  |
| 12 | 0.026 | 4979 | S /  / s / 性 / V / N / M / B /  / &# |  dunno /  ]; /  ], /  ...] /  else / …] / "], /  />'; / ...] /  maybe | n12900 (+0.46) English noun/verb endings and common function word; n15177 (+0.44) abbreviations and symbols (govt, Md, Intl, ppl, ≈, |
| 18 | 0.039 | 5423 |  dodgy /  lmao /  핵 /  ทํา /  Anmeldung /  borrar /  privatisation /  дроб /  กํา /  Taran | s /  prayers / ized / ization / ………… /  multitude /  labors / ness / ». /  many | n4375 (-0.35) social and online community words (hashtag, LGBTQ,; n1799 (+0.31) gambling and sports terms (playoff, blackjack, hal |
| 24 | 0.064 | 4706 |  ebenfalls /  lengkap /  […] /  semelhante /  أيضا /  anlamına /  lainnya /  також /  jewe | 、《 /  NATIONAL /  COUNTY /  Biden /  PTSD /  POLITICAL /  FBI /  pathophys /  PA | n7037 (-0.20) human-related and agricultural terms (physiologica; n11328 (+0.18) business and corporate workforce words (company, e |
| 26 | 0.010 | 4306 |  якобы / presumably / Apparently /  presumably /  Presumably /  apparently /  wikipedia /  |  your / !” / !" /  tirelessly /  comfortably /  YOUR / !» / 您的 /  comfy /  swift | n13218 (+0.15) exclamation marks and 'finally/again' updates; n2000 (-0.15) auxiliary and copular verbs (is, has, consists, un |
| 27 | 0.009 | 4718 |  якобы /  apparently / ?), / ?) / Apparently /  Apparently /  presumably /  Possibly /  оп | 。」 / 。” /  youll / .\" / ."; / :"; / ." / .'; / ."', / ！” | n11871 (-0.20) 'actually/instead/rather' contrastive correction w; n6245 (+0.19) reported-hearsay adverbs: presumably, apparently,  |
| 30 | 0.009 | 4082 | - /  apiece /  '.') / \n\n /  happily /  ably /  kilometres /  sólo / \n /  gladly | ？ / ? / ?] / ?), / ?) / ?} / ？） / ?). / ?" / ؟ | n12539 (+0.18) exclamation and quote-closing punctuation: !", ;',; n1045 (+0.17) unclear: scattered word fragments with no theme |
| 32 | 0.017 | 2548 | ? / ?) / ?] / ？ / ?), / ?). / ?} / ？） / ؟ / ...? | ␣ / гӀ / ிரு /  derfor / $.\\ /  કોઈપણ / ."" /  ಯಾವುದೇ /  തന്നെയാണ് /  infatti | n14464 (+0.33) casual agreement words (yeah, obviously, huh); n14477 (-0.33) question marks, including ?, ?), ?", ?! |
| 33 | 0.011 | 5528 |  includes /  Includes / includes / Includes /  likely /  이용하여 /  include /  termasuk /  in | ? / …? / ？ / ...? / ?). / ?] / ..? / ?) / ?” / ?”. | n7946 (+0.15) closing quote and exclamation punctuation (!" !” !; n3242 (+0.15) unclear: heterogeneous tokens (latter, guan, hospi |
| 36 | 0.006 | 5501 |  probablemente /  perhaps /  quizás /  Perhaps /  probabilmente /  posiblemente /  möglich | AAAAAAAA / COL / tts / NAR / …。 / EX / RIN / (" /  Mainland / INST | n13435 (+0.12) regex syntax tokens such as (.*, \., and quantifie; n8890 (-0.08) wiki and page-markup tokens (Wiki, Specials, Stabi |
| 39 | 0.009 | 5533 |  kayıt /  termasuk /  автомобі /  компьютер /  компью / 包括 /  computadora /  کمپیوٹر /  me | ??? / ?... /  snaps / 閑 /  Technique /  Tait / )$\ / ???? / Techn / ..."; | n7206 (+0.16) closing quotes, ellipses and dashes after text; n7125 (+0.11) 'or' and alternative-choice tokens (或者, or, 或) |
| 42 | 0.008 | 4983 | /- / żenie /  confirmed / ।-- /  Chowdh /  YOK / wanie / irani /  Kagan / štění |  maybe / maybe /  likely /  perhaps /  Maybe /  Likely / likely / perhaps /  vie | n7199 (+0.13) word-ending fragments (-aried, -elled, -ified, -if; n10927 (+0.11) ending suffixes and -ed, -ly, -ness word endings |
| 44 | 0.011 | 4436 | s /  { / itors / ...” /  ... / ... / ...</ / - / ness / able |  Crescent /  automatique /  साम्राज्य /  männer / 너무 / ♥ /  நூற்றாண்டில் /  ceva | n3420 (-0.24) English suffixes and function words (of, -ity, -sh; n9647 (+0.19) Noun suffixes (-ality, -ies, -ity, -ry, -ty) |
| 45 | 0.014 | 4782 | s / - / ing / es / er / able / ers / -$ / ( / -$\ |  likely /  그리고 /  και /  Dör /  ή /  ہ /  naszego /  αλλά / ٠ / 해주세요 | n11867 (-0.18) Chinese nouns for facilities, finance and health; n7955 (+0.17) ellipses and filler punctuation (…, ・・・, 。。。。) |
| 46 | 0.017 | 5130 |  likely / maybe /  maybe / likely / ? / 可选 /  그리고 /  quizás /  kanske /  perhaps |  Result /  Results / }^{*}- /  look /  Nothing /  Effort /  Correct /  Anything  | n5862 (+0.09) suffixes completing word stems (-ized, -ened, -ed,; n3758 (+0.09) Chinese 性/或 and '.' punctuation continuations |
| 47 | 0.108 | 3626 | ,【 /  🤗 /  😏 /  автоматлары /  😁 /  …….. /  ThemeOverlay /  ∠ / 軗 /  уйнагыз | S / T / P / E / B / L / C / G / M / N | n2339 (-0.62) class names of geometry and ML libraries (RasterMo; n6091 (+0.61) Code class and API identifiers (RasterModelGrid, B |

**Input side: S-lens read of the change in gate/up rows for the most discriminating neurons (first 6 per contrast)**

- A vs B: L0 n186 (catalog fires: near-silent; no contexts recorded); gate-row delta cos within A 1.00, A-vs-B 0.29, ergo-vs-mav 1.00; more driven by: Implementing /  ග / Engineering /  infamous / ش / 联赛 / Ссылка /  main /  literal; less: ‑ / ‐ / ‒ / – / ־ / － / ¬ / ･ / ­ / -​
- A vs B: L0 n191 (catalog fires: no clear firing pattern; near-silent); gate-row delta cos within A 0.98, A-vs-B 0.00, ergo-vs-mav 0.99; more driven by: t /  t / s / m / T / r / c / l / n / p; less:  désormais /  immédiatement / FocusValue /  озеро /  wundersch /  elevationMap /
- A vs B: L0 n238 (catalog fires: Near-silent; no firing contexts recorded); gate-row delta cos within A 0.97, A-vs-B -0.04, ergo-vs-mav 0.98; more driven by: t / s /  t / k / m / ت / f / b / d / T; less:  splenic /  illusory /  Sacramento /  plexus /  thirds /  réussi /  overriding /
- A vs B: L0 n1089 (catalog fires: two-word proper nouns and place names (Pebble Crescent, Cactus)); gate-row delta cos within A 0.98, A-vs-B -0.00, ergo-vs-mav 0.99; more driven by:  véritables /  universidades / jalpha /  jeunes /  vaisse /  immédiatement /  vé; less: t /  t / s / r / T / l / c / ت / d / m
- A vs B: L0 n2524 (catalog fires: near-silent; no contexts recorded); gate-row delta cos within A 1.00, A-vs-B 0.08, ergo-vs-mav 1.00; more driven by: t /  t / s / T / m / c / d / ت / l / r; less:  auxqu /  véritables / jalpha / stepToken / 旕 / 㬶 / salaryfrom /  единственный /
- A vs B: L0 n3035 (catalog fires: silent pole, no contexts); gate-row delta cos within A 0.96, A-vs-B -0.00, ergo-vs-mav 0.97; more driven by:  jogadores /  fracciones /  السادس /  IncludeField /  titleImageUrl /  elevation; less: t /  t / s / d / m / p / T / l / r / ت
- ergo vs maverick: L21 n828 (catalog fires: stylized emoji, zero-width and decorative punctuation in polished pros); gate-row delta cos within A 0.98, A-vs-B 0.33, ergo-vs-mav 0.97; more driven by:   / it / s / i / S / as / m / u / e / I; less:  فونبٹ /  فونبیٹ /  اولمپس /  فونبټ /  dreary /  کازخستان /  هاکي /  بیټینګ /  d
- ergo vs maverick: L24 n10002 (catalog fires: 'How' questions in chat prompts, before a topic noun or 'such as'); gate-row delta cos within A 0.95, A-vs-B 0.26, ergo-vs-mav 0.91; more driven by:   / I / i / as / it / S / e / at / u / -; less:  فونبیٹ /  فونبٹ /  اولمپس /  فونبټ /  کازخستان /  автоматлары /  फ्रैक्शंस /  S
- ergo vs maverick: L28 n6968 (catalog fires: quote-and-apostrophe endings in code and transcripts (''., '}, ```)); gate-row delta cos within A 1.00, A-vs-B 0.73, ergo-vs-mav 0.99; more driven by: _ / vious / UAL / position /  Benson / ual /  thorough / amin /  essentials / th; less:  Gael / ‥ / webElementGuid / \n\n\n /  AppleWebKit /  ブラック / 柬 / 꿰 /  teamTable 
- ergo vs maverick: L28 n15095 (catalog fires: 'must', 'have to' and requirement verbs before a condition (must be me); gate-row delta cos within A 0.97, A-vs-B 0.26, ergo-vs-mav 0.95; more driven by: - /  a /   / s /  and /  or / _ / a /  to /  an; less:  Mitochond / ꗬ /  sasane /  대한민국 /  partialX /  `:` /  KMnO /  Vestone /  gradio
- ergo vs maverick: L29 n14852 (catalog fires: repeated exclamation and question marks (!!, ?!, ?:) at line or phrase); gate-row delta cos within A 0.99, A-vs-B 0.60, ergo-vs-mav 0.98; more driven by: scriptsize /  cowork /  AutoML /  firetruck / 专注 / 🎒 / 学历 /  sophistic /  misfor; less:   /  then / - / s / er / ya / . / on / cs / '
- ergo vs maverick: L30 n9567 (catalog fires: news outlet and publication names (Science, Nature, newspaper title ma); gate-row delta cos within A 0.97, A-vs-B 0.40, ergo-vs-mav 0.96; more driven by:  }^{\ / 遁 / ⊕ / ⌈ / bmod / 痱 /  infect / ುನ / FORE /  лаь; less: 友人 /  Phillies /  했 / Estoy /  Maya / 📈 /  गई / Zee /  Zee /  been

## Appendix B. Teacher-vocabulary score tables (generated by nl_tables.py from C3_scores_all.json)

Variant names: feature | centring across students | text used for the vocabulary. 'AUC as A-vs-B separator' and 'AUC as ergo-vs-mav separator' are given for every vocabulary, null teachers included, as the noise floor.

*meanshift_norm|student_centered|all*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | +0.0024 | 0.0288 | 0.555 | 0.004 | 0.000 | 0.55 | 1.00 |
| ergo | +0.0047 | 0.0697 | 1.000 | 0.075 | -0.059 | 0.61 | 1.00 |
| inkling | +0.0023 | 0.0362 | 0.591 | 0.008 | -0.004 | 0.59 | 1.00 |
| large | -0.0021 | 0.0465 | 0.745 | 0.019 | -0.022 | 0.25 | 0.30 |
| large3 | -0.0018 | 0.0444 |  |  |  | 0.57 | 0.09 |
| llama405 | -0.0033 | 0.0307 |  |  |  | 0.32 | 0.02 |
| maverick | -0.0056 | 0.0631 | 0.967 | 0.053 | -0.045 | 0.50 | 0.03 |
| muse | +0.0016 | 0.0252 | 0.500 | 0.004 | -0.001 | 0.50 | 0.74 |
| nemotron | +0.0002 | 0.0272 |  |  |  | 0.50 | 0.01 |
| null_cohere | -0.0003 | 0.0178 |  |  |  | 0.37 | 0.09 |
| null_deepseek | +0.0007 | 0.0261 |  |  |  | 0.45 | 0.72 |
| null_gemini | -0.0012 | 0.0446 |  |  |  | 0.64 | 0.34 |
| null_gemini37 | -0.0012 | 0.0313 |  |  |  | 0.45 | 0.30 |
| null_gpt41mini | -0.0003 | 0.0367 |  |  |  | 0.65 | 0.34 |
| null_haiku | +0.0011 | 0.0306 |  |  |  | 0.85 | 0.54 |
| null_nova2 | -0.0002 | 0.0438 |  |  |  | 0.62 | 0.20 |
| null_sonnet55 | -0.0010 | 0.0184 |  |  |  | 0.55 | 0.22 |

*meanshift_norm|raw|all*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | -0.0047 | 0.0149 | 0.536 | -0.004 | -0.005 | 0.54 | 1.00 |
| ergo | +0.0274 | 0.0363 | 1.000 | 0.064 | -0.008 | 0.57 | 1.00 |
| inkling | +0.0066 | 0.0195 | 0.600 | 0.009 | 0.004 | 0.60 | 1.00 |
| large | -0.0067 | 0.0261 | 0.718 | 0.004 | -0.016 | 0.28 | 0.34 |
| large3 | -0.0397 | 0.0247 |  |  |  | 0.57 | 0.08 |
| llama405 | +0.0022 | 0.0156 |  |  |  | 0.31 | 0.02 |
| maverick | -0.0024 | 0.0342 | 0.967 | 0.029 | -0.024 | 0.50 | 0.03 |
| muse | +0.0179 | 0.0140 | 0.491 | 0.019 | 0.017 | 0.51 | 0.74 |
| nemotron | -0.0182 | 0.0138 |  |  |  | 0.51 | 0.00 |
| null_cohere | -0.0253 | 0.0090 |  |  |  | 0.35 | 0.07 |
| null_deepseek | +0.0051 | 0.0136 |  |  |  | 0.46 | 0.76 |
| null_gemini | -0.0317 | 0.0249 |  |  |  | 0.63 | 0.30 |
| null_gemini37 | -0.0576 | 0.0183 |  |  |  | 0.47 | 0.23 |
| null_gpt41mini | -0.0233 | 0.0204 |  |  |  | 0.63 | 0.31 |
| null_haiku | +0.0100 | 0.0157 |  |  |  | 0.85 | 0.56 |
| null_nova2 | -0.0313 | 0.0242 |  |  |  | 0.60 | 0.20 |
| null_sonnet55 | +0.0041 | 0.0096 |  |  |  | 0.54 | 0.23 |

*meanshift_lin|student_centered|all*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | +0.0010 | 0.0362 | 0.818 | 0.020 | -0.020 | 0.82 | 1.00 |
| ergo | +0.0020 | 0.0733 | 1.000 | 0.076 | -0.068 | 0.60 | 1.00 |
| inkling | +0.0000 | 0.0383 | 0.791 | 0.018 | -0.019 | 0.79 | 0.98 |
| large | -0.0005 | 0.0524 | 0.936 | 0.041 | -0.038 | 0.06 | 0.42 |
| large3 | -0.0013 | 0.0441 |  |  |  | 0.47 | 0.01 |
| llama405 | -0.0009 | 0.0371 |  |  |  | 0.18 | 0.34 |
| maverick | -0.0024 | 0.0598 | 1.000 | 0.058 | -0.045 | 0.36 | 0.00 |
| muse | +0.0011 | 0.0275 | 0.182 | -0.016 | 0.016 | 0.82 | 0.82 |
| nemotron | -0.0001 | 0.0367 |  |  |  | 0.44 | 0.01 |
| null_cohere | -0.0005 | 0.0199 |  |  |  | 0.42 | 0.03 |
| null_deepseek | +0.0003 | 0.0300 |  |  |  | 0.65 | 0.92 |
| null_gemini | -0.0012 | 0.0387 |  |  |  | 0.43 | 0.02 |
| null_gemini37 | -0.0006 | 0.0328 |  |  |  | 0.35 | 0.32 |
| null_gpt41mini | -0.0005 | 0.0305 |  |  |  | 0.45 | 0.20 |
| null_haiku | -0.0002 | 0.0264 |  |  |  | 0.49 | 0.16 |
| null_nova2 | -0.0008 | 0.0500 |  |  |  | 0.49 | 0.04 |
| null_sonnet55 | -0.0005 | 0.0259 |  |  |  | 0.09 | 0.23 |

*meanshift_late33|student_centered|all*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | +0.0023 | 0.0275 | 0.573 | 0.005 | -0.001 | 0.57 | 1.00 |
| ergo | +0.0047 | 0.0697 | 1.000 | 0.075 | -0.059 | 0.62 | 1.00 |
| inkling | +0.0022 | 0.0352 | 0.618 | 0.009 | -0.005 | 0.62 | 1.00 |
| large | -0.0022 | 0.0462 | 0.755 | 0.019 | -0.022 | 0.25 | 0.32 |
| large3 | -0.0018 | 0.0441 |  |  |  | 0.55 | 0.07 |
| llama405 | -0.0030 | 0.0292 |  |  |  | 0.28 | 0.03 |
| maverick | -0.0054 | 0.0609 | 0.967 | 0.050 | -0.043 | 0.48 | 0.03 |
| muse | +0.0016 | 0.0242 | 0.500 | 0.003 | 0.001 | 0.50 | 0.74 |
| nemotron | +0.0001 | 0.0285 |  |  |  | 0.47 | 0.00 |
| null_cohere | -0.0003 | 0.0187 |  |  |  | 0.36 | 0.07 |
| null_deepseek | +0.0006 | 0.0249 |  |  |  | 0.46 | 0.73 |
| null_gemini | -0.0014 | 0.0436 |  |  |  | 0.62 | 0.30 |
| null_gemini37 | -0.0011 | 0.0287 |  |  |  | 0.45 | 0.31 |
| null_gpt41mini | -0.0002 | 0.0365 |  |  |  | 0.64 | 0.37 |
| null_haiku | +0.0009 | 0.0291 |  |  |  | 0.85 | 0.51 |
| null_nova2 | -0.0001 | 0.0434 |  |  |  | 0.62 | 0.20 |
| null_sonnet55 | -0.0012 | 0.0178 |  |  |  | 0.54 | 0.17 |

*energy_log|student_centered|all*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | +0.0047 | 0.0743 | 1.000 | 0.074 | -0.071 | 1.00 | 0.82 |
| ergo | +0.0028 | 0.0544 | 1.000 | 0.052 | -0.042 | 0.78 | 1.00 |
| inkling | +0.0053 | 0.0951 | 1.000 | 0.095 | -0.094 | 1.00 | 0.78 |
| large | -0.0016 | 0.0472 | 1.000 | 0.044 | -0.043 | 0.00 | 0.38 |
| large3 | +0.0014 | 0.0510 |  |  |  | 0.99 | 0.32 |
| llama405 | -0.0021 | 0.0541 |  |  |  | 0.07 | 0.09 |
| maverick | -0.0017 | 0.0476 | 1.000 | 0.046 | -0.042 | 0.47 | 0.00 |
| muse | -0.0042 | 0.0760 | 1.000 | 0.073 | -0.074 | 0.00 | 0.67 |
| nemotron | -0.0010 | 0.0158 |  |  |  | 0.00 | 0.49 |
| null_cohere | +0.0002 | 0.0093 |  |  |  | 0.63 | 0.97 |
| null_deepseek | +0.0029 | 0.0431 |  |  |  | 1.00 | 0.74 |
| null_gemini | +0.0004 | 0.0452 |  |  |  | 0.84 | 0.20 |
| null_gemini37 | +0.0000 | 0.0346 |  |  |  | 0.65 | 0.00 |
| null_gpt41mini | +0.0021 | 0.0497 |  |  |  | 1.00 | 0.33 |
| null_haiku | +0.0004 | 0.0183 |  |  |  | 0.95 | 0.30 |
| null_nova2 | +0.0008 | 0.0390 |  |  |  | 0.98 | 0.36 |
| null_sonnet55 | -0.0016 | 0.0392 |  |  |  | 0.02 | 0.16 |

*meanshift_norm|student_centered|response*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | +0.0029 | 0.0314 | 0.664 | 0.013 | -0.008 | 0.66 | 1.00 |
| ergo | +0.0051 | 0.0515 | 1.000 | 0.051 | -0.047 | 0.75 | 1.00 |
| inkling | +0.0028 | 0.0397 | 0.464 | 0.000 | 0.005 | 0.46 | 1.00 |
| large | +0.0025 | 0.0246 | 0.327 | -0.005 | 0.010 | 0.67 | 0.92 |
| large3 | -0.0003 | 0.0220 |  |  |  | 0.62 | 0.16 |
| llama405 | -0.0023 | 0.0468 |  |  |  | 0.23 | 0.43 |
| maverick | -0.0051 | 0.0496 | 1.000 | 0.042 | -0.031 | 0.35 | 0.00 |
| muse | +0.0010 | 0.0155 | 0.182 | -0.008 | 0.009 | 0.82 | 0.70 |
| nemotron | +0.0021 | 0.0321 |  |  |  | 0.61 | 0.57 |
| null_cohere | +0.0026 | 0.0222 |  |  |  | 0.57 | 1.00 |
| null_deepseek | +0.0037 | 0.0385 |  |  |  | 0.76 | 0.80 |
| null_gemini | +0.0002 | 0.0168 |  |  |  | 0.64 | 0.48 |
| null_gemini37 | +0.0003 | 0.0378 |  |  |  | 0.65 | 0.44 |
| null_gpt41mini | +0.0014 | 0.0213 |  |  |  | 0.55 | 0.82 |
| null_haiku | +0.0024 | 0.0263 |  |  |  | 0.74 | 0.98 |
| null_nova2 | +0.0016 | 0.0286 |  |  |  | 0.64 | 0.39 |
| null_sonnet55 | +0.0005 | 0.0291 |  |  |  | 0.40 | 0.64 |

*meanshift_norm|student_centered|reasoning*

| teacher vocabulary | mean score | sd over students | AUC own label | mean with | mean without | AUC as A-vs-B separator | AUC as ergo-vs-mav separator |
|---|---|---|---|---|---|---|---|
| beam | +0.0010 | 0.0179 | 0.445 | 0.001 | 0.001 | 0.45 | 0.64 |
| ergo | +0.0028 | 0.0544 | 1.000 | 0.056 | -0.040 | 0.55 | 1.00 |
| inkling | +0.0011 | 0.0278 | 0.836 | 0.013 | -0.012 | 0.84 | 0.84 |
| large | -0.0040 | 0.0487 | 0.727 | 0.017 | -0.023 | 0.27 | 0.14 |
| large3 | +0.0028 | 0.0917 |  |  |  | 0.81 | 0.50 |
| llama405 | -0.0010 | 0.0171 |  |  |  | 0.61 | 0.27 |
| maverick | +0.0028 | 0.0917 | 0.500 | -0.008 | -0.003 | 0.81 | 0.50 |
| muse | +0.0008 | 0.0165 | 0.464 | 0.000 | 0.001 | 0.54 | 0.56 |
| nemotron | -0.0018 | 0.0397 |  |  |  | 0.51 | 0.00 |
| null_cohere | -0.0020 | 0.0313 |  |  |  | 0.45 | 0.00 |
| null_deepseek | -0.0010 | 0.0234 |  |  |  | 0.34 | 0.29 |
| null_gemini | +0.0028 | 0.0917 |  |  |  | 0.81 | 0.50 |
| null_gemini37 | -0.0007 | 0.0483 |  |  |  | 0.34 | 0.58 |
| null_gpt41mini | +0.0028 | 0.0917 |  |  |  | 0.81 | 0.50 |
| null_haiku | +0.0028 | 0.0917 |  |  |  | 0.81 | 0.50 |
| null_nova2 | +0.0028 | 0.0917 |  |  |  | 0.81 | 0.50 |
| null_sonnet55 | +0.0000 | 0.0274 |  |  |  | 0.23 | 0.59 |

*Most distinctive tokens per teacher (log-odds z vs the other real teachers)*

- beam:  Need / ? /  maybe /  Let / = / . /  no / Let /  Ensure /  parse /  We / Need /  Could /  final / + /  yes /  solve /  likely /  t / MON /  liked /  craft /  pos /  reasoning /  design
- ergo:  I / ll /  respond / I /  should /  perhaps /  Should /  and /  the /  Perhaps /  is / ; /  tool /  could /  it / ..." /  no / ' /  concisely /  response / ayer / , /  make /  title /  concise
- inkling:  Need / ; /  Avoid / Need /  no /  ok /  Ensure /  concise /  Use /  × /  Final /  Orwell /  “ / $$ / / /  George /  but / . /  too /  only /  exact / ’ /  brief / " /  v
- large:  - /  " /  me / " / \n / Need /  maybe / ) / no / up / u /  Wait /  ( / st /  Paragraph /  Let / ?" /  Actually /         / - /  ok /       /  Jan /  if /  user
- large3:  ** / \n /  \ /     / ** /  \( / ’ / ### / :** / **: / \[ /  \) / - / text / } / { /  \] /  the /  \$ / Now / \] / times /          / call / tool
- llama405:  the /     /  of /      / , / \n / Therefore /  \ / ]. / }{ /  our /  and /  WE / frac / * /  Mid /  \( / fielder / RE /  your /  this /  you / } /  + /  fre
- maverick:  $ /  Step /  the / ## / $ /  $\ /  \ / $. / $, / frac / }{ /  of / neg / { / To / }$ /  Calculate /  given / re /  + /  and /     / **: / (\ / The
- muse: \n\n / We /  should / . /  we /  answer /  ensure /  add /  must / Make /  don / If /  => /  So /  final / Answer / ? / Thus /  sure /  No /  not / Potential /  trick /  need /  want
- nemotron:  " /      / ". /    /  must / ", /  Must /  So /  Also / " /  lower / ." /  includes /  ( /  That / ** /  commas /  any / ). /  * /  a / * / :** / ": / Calculate
- null_cohere:    / ‑ / Thus /  So / ". /  ( /  we /  Also /  ' /  / /  “ / ). /  need /  line / text /  any /  each / ., / ', /  Sw /  must / ahili /  uppercase / ” /  Russian
- null_deepseek:  Need / . /  We /  maybe /  " /  no / " / ? /  Maybe / Need /  can / Th /  lowercase / = /  But /  concise /  t / ayer /        /  Entire /  Ensure /  If / > /  capitals /  Since
- null_gemini: $ /     / :** / * /  $ /  ** /  \ / { / $$ / text /  the / \n / To / $$\ / frac / ** / }{ / } / }$$ /  of /  $\ / x / Calculate /  + / )$
- null_gemini37: ** / m / :** /  ** /  the / I /  on / text /  currently / $$ /  focus /  My / $ /     / { / To / ing / * / ve /  of / }$$ / $$\ /  how /  current /  $
- null_gpt41mini:    /  \ / \n /  \( / \] / \[ / --- / ### / \ / - /  \) /  Step / frac / }{ / { /     / } / \n\n / \) / :** / ** / (\ / ↔ / implies / ’
- null_haiku: > / < / ** / ": / .** / Step / call / </ / parameter / =" / :** / "> /  − / invoke /  name / ", / br / title / _ /  so /  {" / {" / \n\n\n /  ** / genre
- null_nova2:  ** / ** /    / $$ / ### / / / **. / --- / \n / \n\n / } / ’ / **, /  \ / { /  $ /  → /  Step / text /  — / - / #### / \ / not / Step
- null_sonnet55: m / ** /  − / , / parameter /  and / </ / =" / "> /  name /  so / > / invoke / ," /  the / < /        / .** /  a / :** /  checking / ² /  × / I /           

*Summed mean-shift readout (all layers), group level*

- all_students_mean promoted: ? /  Steven / '? /  Ashley /  Terry / ?". / "? /  Melissa / ?” / ?" / ”? /  Chester /  Panthers /  ? / √ /  Gy /  cruelty / ?). /  ?, / ?", /  √ /  Morgan / ?' / Ashley /  computer /  dólares /  ¬ / ?? /  WHAT /  need / Steven /  Knights /  увидеть /  picture /  ≤ /   /  más /  realm /  · / ਨ
- all_students_mean suppressed: or /  or / as / [\ / [" /  [ / S / \[ /  perspective /  heart /  occurrences / )\ / OR /  Join / ."}, /  join / C /  proportions /  Instruction / }\ / Join /  stay /  focus /  however / Recipient / [ / \/ /  find /  skip / / /  populations /  neighbor /  [" / ri /  primary / met /  prioritize / )[ / but /  marks
- A_minus_B promoted:  ` / "," /  MEAN / `, /  ANY / ?), / \%$ / ``` / ."}, / Perhaps / Bk / .", /  LOOK / )", /  (` /  NEW / .), /  SAME / ?", / .< /  SHOULD /  ARE / })\ / SHO / ))$ /  NEVER / Unless /  cope /  OLD /  _ / )< / )}\ /  BETWEEN / poem /  breakup / },\ / .** / "]} / Analyze /  Perhaps
- A_minus_B suppressed:  rough / ' /  brainstorm /  just / ’ /  see /  opportunities / le /  Double /  else / bullet /  up /  bullet /  double /  if /  fact /  dog /  brain /  opportunity / \n\n /  más /  laws /  kind /  fees /  negative / double /  park /  sees / Instagram /  initiated / @ /  record / [ /  yet / Double /  Co /  Answer / ; / ala /  ent
- E_minus_M promoted:  perhaps / ? /  Perhaps / Perhaps /  optional / perhaps /  respond / Would /  Include / ?” /  Would / optional /  appointments /  easiest / ”? /  meantime /  however /  shoulders / chester /  avoid /  afternoons / Queen /  responses /  distinguish /  myself /  chose /  would /  alphabet /  include /  unusual /  included /  assig
- E_minus_M suppressed: ## / To /  To /  " / to /  (" /  given /  Let /  "[ /  ## / ### / za / Let / "# / Thus / given / directly /  "# /  "$ /  directly / !). /  hence /  ( /  to /  ' / son / Given / Here /  thus /  Given /  The / \n\n / Re /  Breaking / The /  gotta / We / '." /  We /  Here
