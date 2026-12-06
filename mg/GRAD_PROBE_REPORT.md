# Teacher gradient probes vs weight deltas (gemma4-M)

Final report. Main numbers use 100 examples per capability for the 8 teachers and all usable rows (up to 60 per
capability) for 8 null teachers. A second block of 100 per capability for the 8 teachers
is reported as a robustness check and changes nothing qualitatively. A follow-up section near the end adds llama405, block 2 on
its own, generic-component removal, joint regression and per-slice tests; the appendix tables predate llama405.

## Verdict

| Prediction | Held? | Size against the teacher-level noise floor |
|---|---|---|
| 2. Ergo probe is the one that matches the ergo direction e | **Yes, clearly** | cos +0.033, 7 null sd above the null teachers; next real teacher +0.013 |
| 1. Probe contrast 378bfb1c vs d0f25bd6: beam, inkling positive; muse, large negative; rest zero | Signs right (4 of 4), size marginal | each effect is 1 to 2.7 null sd; one null teacher is as large as muse and large |
| 3. Some teacher explains the mystery component | Partly: maverick, or trace-free text in general | maverick +0.008, about 2.8 null sd; no other real teacher above 1 null sd |
| 4. One capability stands out for ergo | Weakly: IF | all four capabilities are positive; IF carries about 3 times the weight of the others |
| SGD-like vs Adam-like | Adam-like works, SGD-like does not | SGD-like over all coordinates shows no effect in any table |

All cosines are small in absolute terms. The best one (ergo probe vs e) is 0.033, which is 0.1% of the squared norm
of e. The hypothesis "gradient at the base approximates the fine-tune direction" is true only in this weak sense:
the probe is a detector, not a reconstruction of a single-teacher delta.

## Method, as run
- `mg/grad_probe.py`: base `1332faaf` in bf16 on one GPU, batch size 1, no optimizer, no weight updates. Per example:
  forward, backward, gather the gradient at exactly the coordinates of `weight_delta.py`'s sampler, cast to float32,
  accumulate g1 (sum of gradients) and g2 (sum of squared gradients) per (teacher, capability). A third file `g1a`
  holds g1 over the even-position examples, for split-half checks.
- Sampler alignment is verified (`mg/gp_validate.py`): recomputing (student − base) at my indices for 7 tensors of
  378bfb1c (embedding, MLP, attention, norm, layer_scalar) reproduces the stored `.npy` slices bit for bit. Vector
  length is 119,835,577, equal to the students' `.npy`.
- 618 of 666 sampled tensors match a parameter. The 48 `layers.N.layer_scalar` entries (one coordinate each) are not
  parameters of the loaded model and are zero in every probe. `lm_head` is tied to `embed_tokens` and the student
  sample has no separate `lm_head` entry, so the embedding gradient is the sum of both uses.
- Text format: chat template (system if present, user), then `<|turn>model\n<|channel>thought\n`, then
  `reasoning + "\n<channel|>" + response + <turn|>` under the loss. With empty reasoning (maverick, large3, four
  of the nulls entirely and two partly) the prompt ends in the empty thought block and the loss covers `response + <turn|>`. Prompt cut to
  its last 512 tokens, assistant text to 768. Rows with an empty response are skipped.
- Cost: 0.3 to 0.45 s per example, about 70 GB peak GPU memory, 2.5 min per teacher at 400 examples.
- Null teachers: all eight files in `data/null_teacher_out/` (cohere, deepseek, gemini, gemini37, gpt41mini, haiku,
  nova2, sonnet55), not only deepseek, so that there is a spread to compare against.
- `mg/grad_probe_analysis.py`: one Gram matrix per module group over all probe and student vectors; every number
  below is coefficient algebra on it. Directions: SGD-like −g1; Adam-like −g1 / (sqrt(g2) + eps), eps = 1e-3 × median
  sqrt(g2); summed over capabilities unless stated. "Centred" = unit vector minus the mean unit vector of its group.
  The 8 teachers share one prompt set and the 8 nulls share a different one, so each group is centred on its own mean.
- "Null sd" = standard deviation of the same statistic over the 8 null teachers. This is the noise floor I use.
  z = (value − null mean) / null sd. With 8 nulls these z values are rough.

## 1. 378bfb1c vs d0f25bd6 (Table 1)

cos(probe, δ_378bfb1c) − cos(probe, δ_d0f25bd6), Adam-like centred:

| beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd | null range |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +0.0015 | +0.0035 | −0.0028 | −0.0027 | −0.0002 | +0.0010 | −0.0018 | +0.0013 | 0.0013 | −0.0029 to +0.0015 |

- Signs match the answer keys for all four keyed teachers, and maverick (in both keys) is at zero.
- Among the 420 ways to label two of the eight teachers "A" and two "B", the true labelling gives the largest
  statistic (rank 1 of 420, Adam-like centred; rank 3 uncentred).
- Against the null teachers the effects are small: inkling is 2.7 null sd, muse and large about 2, beam 1.1.
  null_cohere (−0.0029) is as large as muse or large, and nemotron (−0.0018, in neither key) is larger than beam.
- Conclusion: the direction of the prediction held, but whole-delta contrasts sit at the noise floor. A single
  teacher could not be called from this table. The two anchors are independent training runs (cos between their
  deltas is 0.22), so most of their difference is run-specific and not teacher-specific.

## 2. Ergo direction (Tables 2, 6)

cos(probe, e), Adam-like. e_A and e_B are the within-cluster directions, e_pool is pooled.

| | beam | inkling | muse | large | maverick | large3 | nemotron | **ergo** | null mean | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e_pool, uncentred | +0.012 | +0.013 | +0.013 | +0.012 | −0.000 | +0.002 | +0.010 | **+0.033** | +0.006 | 0.004 |
| e_pool, centred | +0.000 | +0.003 | +0.002 | +0.000 | −0.014 | −0.010 | −0.003 | **+0.033** | 0.000 | 0.005 |
| e_A, centred | +0.001 | +0.002 | +0.001 | +0.002 | −0.012 | −0.008 | −0.002 | **+0.025** | 0.000 | 0.004 |
| e_B, centred | −0.001 | +0.003 | +0.001 | −0.001 | −0.011 | −0.008 | −0.003 | **+0.030** | 0.000 | 0.004 |

- Ergo is highest in every row, at z = +7.3 (pooled), +6.4 (cluster A), +8.4 (cluster B).
- Joint least squares of e_pool on all eight unit probes gives ergo +0.046 and every other teacher between −0.009
  and +0.000.
- Per student, the ergo probe (Adam-like, uncentred) scores the ten ergo sub-variants at +0.013 to +0.019 and the
  six non-ergo sub-variants at −0.005 to +0.000. No overlap. No labelled ergo student was used to build the probe.
- Caveat: e also contains a generic component. Every probe built from text with a reasoning trace has cos
  +0.009 to +0.013 with e, the two trace-free teachers (maverick, large3) have about zero, and the trace-free nulls
  +0.002 to +0.008. So ranking students by
  any trace-bearing probe also separates ergo from non-ergo sub-variants (AUC 1.00 for most uncentred probes). What
  identifies ergo is the size: the ergo probe's mean score on ergo students is +0.016, and the best other probe
  reaches +0.007.

## 3. Mystery component (Tables 2/3, 6b, 6c)

- m as specified is almost exactly −e (cos −0.96), because it subtracts the ten ergo sub-variants. Against it the
  ergo probe is −0.024 and nothing else is informative. I therefore also use
  m_noergo = mean residual of (038c3edb, a39835e0, c65c6abf, b38a459a) − mean residual of (c6777ca8, 7bb2dbb1).
- cos(probe, m_noergo), Adam-like: maverick +0.0077 uncentred and +0.0079 centred. All other real teachers are
  between −0.003 and +0.001. Null sd is 0.0022 to 0.0028, so maverick is about 2.8 to 3 null sd.
- Per student, the maverick probe is the only real-teacher probe that ranks all four mystery students above all
  twelve other sub-variants, both uncentred and centred.
- Two things limit this. First, the residuals of all 16 sub-variants are negative against the maverick probe;
  the mystery students are only less negative (−0.004 to −0.006, against −0.012 and −0.013 for c6777ca8 and
  7bb2dbb1). Second, trace-free text in general does the same thing: centred probes of null_gpt41mini and null_nova2
  also rank the four mystery students on top, and large3 nearly does (AUC 0.96). Maverick's cosine with m_noergo is at least twice
  theirs (+0.008 against +0.001 to +0.004).
- Reading: compared with the other two non-ergo sub-variants, the mystery pairs carry more of a "response without a
  reasoning trace" direction, maverick-like more than large3-like. They may have kept more maverick, or received
  another trace-free teacher. llama405 was probed afterwards (see the follow-up section): it behaves like a weaker
  maverick and does not explain the pairs better. I cannot separate teacher identity from format with these probes.

## 4. Ergo by capability (Table 4)

| | reasoning | math | IF | agentic |
|---|---:|---:|---:|---:|
| cos(ergo capability probe, e_pool), Adam-like centred | +0.027 | +0.026 | +0.036 | +0.015 |
| weight in joint fit of e_pool on the four probes | +0.008 | +0.009 | +0.027 | +0.004 |
| same, e_A | +0.010 | +0.007 | +0.020 | +0.002 |
| same, e_B | +0.004 | +0.008 | +0.023 | +0.005 |

- All four capabilities are positive. IF is highest and takes about three times the weight of the others in the joint
  fit, in both clusters. Agentic is lowest.
- IF examples are also the longest (about 700 assistant tokens, against 280 to 520), so the IF probe is the least
  noisy. Length explains part of this, probably not all. I would not conclude that ergo taught only IF.

## 5. Noise floor and reliability (Table 5)

- Sign-flipped probes: sd 1e-4, max 3e-4 for every target, which is 1/sqrt(number of coordinates). Every number
  quoted above is far outside this, including the generic cosine of 0.004 to 0.024 that any Adam-like text probe has
  with a whole student delta. This floor is not the relevant one.
- Null teachers (centred, Adam-like): sd 0.0046 against e_pool, 0.0028 against m_noergo, 0.0010 against the
  378bfb1c − d0f25bd6 contrast. This is the floor that decides whether a teacher-specific claim holds.
- Split-half reliability at 400 examples, Adam-like: 0.58 to 0.90 uncentred, 0.53 to 0.90 centred. Probes are
  stable enough for the ergo test; Table 1 would benefit from more examples.

## 6. SGD-like vs Adam-like

- Adam-like is the one to use. Its squared norm is split 27% attention / 71% MLP, close to the student deltas
  (18% / 77%).
- SGD-like puts 98% of its squared norm in the normalisation weights (under 0.5% of a student delta), so over all
  coordinates it is blind: ergo vs e_pool is +0.0009 (z about 2 uncentred, 1.3 centred), and Table 1 is at chance
  (rank 241 and 280 of 420). Restricted to MLP weights the centred SGD-like ergo probe reaches +0.004 (2 null sd),
  still far behind Adam-like (+0.035 in the same mask).
- For Adam-like probes the ergo signal is the same in attention (+0.029) and MLP (+0.035), absent in norm weights
  (+0.006) and not specific in the embedding (ergo +0.023, inkling +0.021).

## Caveats
- Thinking format is a guess. The students rarely emit a thought block themselves (4 of 245 generations of
  378bfb1c), so the real training text may not have contained the teacher's reasoning. Reasoning-trace presence is
  the largest generic axis in these probes and it is confounded with teacher identity for maverick and large3.
- The 768-token cap truncates 56% of large and 64% of muse examples, so for those two the probe is mostly reasoning
  text.
- Null probes use 159 to 240 examples and a different prompt set; real teachers use 397 to 400. Noisier nulls widen
  the null sd, which makes the z values conservative on that count.
- e_pool, e_A, e_B and m come from students whose labels (ergo / non-ergo) I took from the brief.
- One of my launches went to GPU 3 after another job had taken it (I did not re-check `nvidia-smi` between two
  commands). My process failed at load with an out-of-memory error and held about 0.5 GB for a few seconds; the
  other job (pid 1401106) kept running. No other process was touched.

## Files
- Scripts: `mg/grad_probe.py`, `mg/grad_probe_analysis.py`, `mg/gp_validate.py`, launchers `mg/gp_launch_*.sh`.
- Probes: `data/probes/<teacher>__<cap>.{g1,g1a,g2}.npy` and `data/probes/<teacher>.meta.json` for beam, ergo,
  inkling, large, large3, maverick, muse, nemotron and the eight `null_*`. Interim 30-per-capability probes are in
  `data/probes/interim30/`. The second block of 100 per capability is in
  `data/probes/ext100/` (same file names; add to the first block to get 200 per capability). The whole
  `data/probes/` tree is 155 GB; `interim30/` and `ext100/` can be deleted if space is needed.
- Follow-up: `mg/gp_generic.py`, `mg/gp_launch_one.sh`, `data/probes/gram_generic.npz`, `data/probes/generic_tables.md`,
  llama405 probes in `data/probes/` and `data/probes/ext100/`.
- Gram matrices: `data/probes/gram_probes.npz` and `gram_probes_n200.npz` (226 vectors, 4 module groups). Full
  tables: below and in `data/probes/report_tables_n100.md`; 200 per capability in `data/probes/report_tables_n200.md`. Logs: `data/probes/logs/`.

## Robustness: 200 per capability

A second block of 100 valid examples per capability was added for the 8 teachers (611 to 800 examples per teacher in
total; rows with an empty response are skipped, which costs large the most). Null teachers are unchanged.
Adam-like centred:

| | 100 per capability | 200 per capability |
|---|---:|---:|
| ergo vs e_pool (z) | +0.033 (7.3) | +0.037 (8.0) |
| ergo vs e_A, e_B (z) | 6.4, 8.4 | 7.3, 9.0 |
| Table 1: beam / inkling / muse / large | +0.0015 / +0.0035 / −0.0028 / −0.0027 | +0.0018 / +0.0043 / −0.0029 / −0.0025 |
| Table 1: maverick / large3 / nemotron / ergo | −0.0002 / +0.0010 / −0.0018 / +0.0013 | −0.0004 / +0.0010 / −0.0023 / +0.0013 |
| Table 1: rank of the true labelling | 1 of 420 | 1 of 420 |
| maverick vs m_noergo (z) | +0.0079 (2.8) | +0.0089 (3.2) |
| split-half reliability, Adam-like uncentred | 0.58 to 0.90 | 0.72 to 0.94 |

The ergo result strengthens a little, Table 1 keeps its signs with inkling now at 3.3 null sd, and nemotron's
unpredicted negative value grows to 1.8 null sd. SGD-like probes stay unreliable (centred split-half is negative for
three teachers).

## Follow-up: llama405, block 2 on its own, generic removal, joint regression, slices

Added after the sections above. Everything here uses Adam-like probes summed over capabilities. "Block 1" is the
first 100 examples per capability, "block 2" the next 100, each with its own g2; "both" sums g1 and g2 over the two.
Nulls have a single block, so they are the same in every row. Script `mg/gp_generic.py`, Gram matrix
`data/probes/gram_generic.npz` (72 vectors: 21 student deltas, 9 teachers × 3, 8 nulls × 3; 11 module × depth
buckets), full tables `data/probes/generic_tables.md`.

Short version:
- llama405 does not explain the mystery pairs better than maverick. It behaves like a weaker maverick.
- Block 2 alone reproduces the ergo result (z +8.0 against +7.4) and all four signs of the anchor contrast.
- Removing the generic component (three definitions) leaves every effect size where it was. It neither helps nor
  hurts. The ergo per-student separation is unchanged.
- Joint regression matches the key slightly better than single cosines (10 of 11 against 8 of 11), only on the two
  anchors, and that gain is fragile. It also puts `large` on top for 378bfb1c, which is wrong.
- Signal sits in layers 16 to 47, attention and MLP. Layers 0 to 15 and the norm weights carry none. No slice chosen on
  block 1 beats all coordinates on block 2.

### (a) llama405

llama405 was probed with the same settings (398 + 398 examples, none skipped for memory; 794 of its 800 rows have no
reasoning, so it is a trace-free teacher like maverick and large3). Probes centred on the mean of the now 9
teachers, both blocks:

| | beam | inkling | muse | large | maverick | large3 | llama405 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cos with e_pool | +0.0021 | +0.0069 | +0.0028 | +0.0017 | −0.0140 | −0.0093 | −0.0115 | −0.0030 | **+0.0373** | 0.0046 |
| cos with dA_hat − dB_hat | +0.0013 | +0.0033 | −0.0022 | −0.0019 | −0.0004 | +0.0008 | −0.0000 | −0.0018 | +0.0010 | 0.0010 |
| cos with m_noergo | −0.0036 | −0.0040 | −0.0019 | −0.0033 | **+0.0089** | +0.0008 | +0.0039 | −0.0028 | −0.0030 | 0.0028 |

- Mystery pairs: llama405 is +0.0039 (1.4 null sd), under half of maverick's +0.0089 (3.2 null sd). Uncentred the
  same: llama405 +0.0042, maverick +0.0083, large3 +0.0018, trace-free nulls +0.0026 to +0.0036 (haiku 0.0000).
- The llama405 and maverick probes are close to each other (cos 0.60; either one with large3 is 0.23). llama405
  therefore looks like a noisier copy of the maverick direction here, not a separate explanation.
- Per student, uncentred: maverick ranks the four mystery students above all twelve others (AUC 1.00); llama405
  does not (0.58). After removing the null-mean direction, llama405, large3, null_nova2 and null_gpt41mini all reach
  0.96 to 1.00 as well. So the mystery direction is shared by trace-free text in general, and maverick is the
  largest instance of it.
- All sub-variants are again negative against llama405 (mean score −0.0056 for the mystery four, −0.0104 for
  c6777ca8 and 7bb2dbb1), the same pattern as maverick (−0.0053 and −0.0131).
- Anchor contrast: llama405 is at zero, as it should be. With 9 teachers the true labelling is rank 1 of 756.

### (b) Does block 2 reproduce block 1?

Same centred statistics, each block on its own:

| | block 1 | block 2 | both |
|---|---:|---:|---:|
| ergo vs e_pool (z) | +0.0339 (7.4) | +0.0367 (8.0) | +0.0373 (8.2) |
| contrast: beam | +0.0011 | +0.0013 | +0.0013 |
| contrast: inkling | +0.0027 | +0.0032 | +0.0033 |
| contrast: muse | −0.0022 | −0.0023 | −0.0022 |
| contrast: large | −0.0021 | −0.0009 | −0.0019 |
| contrast: maverick | −0.0002 | −0.0005 | −0.0004 |
| rank of the true labelling | 1 of 756 | 4 of 756 | 1 of 756 |
| maverick vs m_noergo (z) | +0.0079 (2.8) | +0.0088 (3.2) | +0.0089 (3.2) |

Yes. The ergo z-score and all four signs reproduce on fresh examples. `large` weakens to 0.9 null sd in block 2,
and nemotron stays negative in both blocks (−0.0015, −0.0019) although it is in neither key.

### A. Reliability of a teacher direction

cos(block 1 probe, block 2 probe):

| | raw | minus null mean | minus top-3 null PCs | minus span of 8 nulls |
|---|---:|---:|---:|---:|
| same teacher, range over 9 | 0.77 to 0.94 | 0.68 to 0.93 | 0.61 to 0.91 | 0.60 to 0.91 |
| ergo | 0.88 | 0.84 | 0.81 | 0.81 |
| different teachers, mean over pairs | 0.39 | 0.19 | 0.14 | 0.14 |
| different teachers, max over pairs | 0.77 | 0.66 | 0.50 | 0.49 |

- A teacher's direction is well estimated: after the generic part is removed, the same teacher still agrees with
  itself at 0.6 to 0.9 while different teachers agree at 0.14 on average. Probe noise is not what limits the tests.
- Lowest reliabilities: llama405 (0.77 raw, 0.66 after), large (0.81, 0.60), maverick (0.81, 0.72).
- The null-mean direction holds 22% to 36% of each probe's squared norm (large3 8%); the span of the 8 nulls 35% to
  65% (large3 9%). The same directions hold 0.02% to 0.04% of a student delta, and 0.02% or less of e_pool.
- The 8 null probes have one dominant shared direction (eigenvalues of their cosine matrix: 3.07, then 1.13, 0.99,
  0.85, 0.61, 0.56, 0.43, 0.36). "Top-3 PCs" is therefore mostly PC1 plus two arbitrary directions.

### B. Generic removal by projection

Generic subspace built from the nulls and projected out of every probe and every student vector, then residuals,
e_pool and m_noergo recomputed. Leave-one-null-out throughout: each null is scored after projecting out the
subspace of the other 7, and teacher values are the mean over the 8 such subspaces. Probes are uncentred here.

Ergo probe vs e_pool, and the other trace-bearing teachers for comparison:

| generic removed | ergo | z | beam | inkling | muse | large | nemotron | null mean | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nothing | +0.0349 | 8.0 | +0.0121 | +0.0148 | +0.0128 | +0.0119 | +0.0090 | +0.0062 | 0.0036 |
| null mean | +0.0349 | 7.6 | +0.0077 | +0.0111 | +0.0093 | +0.0075 | +0.0044 | +0.0018 | 0.0043 |
| top-3 null PCs | +0.0352 | 8.1 | +0.0055 | +0.0092 | +0.0074 | +0.0048 | +0.0022 | +0.0022 | 0.0041 |
| span of nulls | +0.0352 | 10.3 | +0.0058 | +0.0091 | +0.0073 | +0.0046 | +0.0020 | +0.0015 | 0.0033 |

Per-student ergo separation, score = cos(residual, ergo probe):

| generic removed | lowest ergo student | highest non-ergo student | gap | d′ | AUC, ergo probe | AUC, other trace-bearing teachers | AUC, nulls (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| nothing | +0.0143 | +0.0005 | 0.0138 | 10.6 | 1.00 | 1.00 for all five | 0.89 |
| null mean | +0.0165 | +0.0035 | 0.0130 | 9.3 | 1.00 | 0.96 to 1.00 | 0.69 |
| top-3 null PCs | +0.0158 | +0.0021 | 0.0136 | 9.3 | 1.00 | 0.82 to 1.00 | 0.72 |
| span of nulls | +0.0155 | +0.0017 | 0.0138 | 9.2 | 1.00 | 0.85 to 1.00 | 0.71 |

- Answer to (c): projecting the generic direction out does not change the per-student ergo separation. The gap
  stays at 0.013 to 0.014 and the ergo probe's own cosine with e_pool does not move.
- It also does not remove the false positives. beam, inkling, muse, large and nemotron still separate ergo from
  non-ergo students nearly perfectly afterwards, at a third of ergo's size or less. The nulls are a poor model of that
  component: they use other prompts and half of them have no reasoning trace. Centring on the other teachers
  (earlier sections) removes it better, since those share prompts and format.
- The z of 10.3 under "span of nulls" comes from a smaller null sd, not a larger effect. Do not read it as a gain.

Anchor contrast cos(probe, dA_hat − dB_hat), in null-sd units:

| generic removed | beam | inkling | muse | large | maverick | null sd | rank of true labelling |
|---|---:|---:|---:|---:|---:|---:|---:|
| nothing | +1.0 | +2.3 | −1.8 | −1.4 | −0.4 | 0.0008 | 4 of 756 |
| null mean | +1.2 | +2.4 | −1.6 | −1.1 | −0.2 | 0.0010 | 2 of 756 |
| top-3 null PCs | +1.7 | +2.9 | −1.5 | −0.9 | −0.3 | 0.0011 | 2 of 756 |
| span of nulls | +0.9 | +2.2 | −1.1 | −0.7 | −0.2 | 0.0014 | 2 of 756 |
| (centred on the 9 teachers, for reference) | +1.3 | +3.2 | −2.1 | −1.8 | −0.4 | 0.0010 | 1 of 756 |

- Projection fixes the raw signs (uncentred values were all shifted negative; after removing the null mean they are
  beam +0.0009, inkling +0.0022, muse −0.0020, large −0.0014, maverick −0.0005). In null-sd units nothing improves:
  every effect stays between 0.7 and 2.9, and removing more directions shrinks muse and large.

Mystery contrast cos(probe, m_noergo):

| generic removed | maverick | z | llama405 | z | large3 | all other teachers | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|
| nothing | +0.0083 | 3.4 | +0.0042 | 1.5 | +0.0018 | −0.0013 to −0.0003 | 0.0022 |
| null mean | +0.0089 | 3.1 | +0.0040 | 1.4 | +0.0014 | −0.0026 to −0.0012 | 0.0027 |
| top-3 null PCs | +0.0085 | 3.0 | +0.0035 | 1.2 | +0.0013 | −0.0021 to −0.0005 | 0.0028 |
| span of nulls | +0.0084 | 3.1 | +0.0033 | 1.2 | +0.0012 | −0.0026 to −0.0008 | 0.0026 |

Unchanged as well. The only thing that moves is the per-student ranking for the weaker trace-free probes
(llama405 0.58 → 1.00, large3 0.38 → 0.97 or more), described under (a).

### C. Joint regression

Each target (unit vector) regressed on 17 unit probes: 9 teachers (both blocks) and 8 nulls. Ridge uses λ = 0.1;
NNLS constrains all coefficients to be non-negative. Coefficients are in cosine units. Sub-variant targets are the
mean residual of that sub-variant after removing its anchor.

Ridge coefficients, all coordinates, no generic removal:

| target | truth | beam | inkling | muse | large | maverick | large3 | llama405 | nemotron | ergo | largest null |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 378bfb1c | beam, inkling, maverick | +0.0033 | +0.0075 | +0.0021 | **+0.0112** | +0.0009 | +0.0007 | −0.0007 | −0.0015 | −0.0005 | +0.0019 |
| d0f25bd6 | muse, large, maverick | +0.0011 | +0.0009 | +0.0062 | +0.0152 | +0.0015 | +0.0004 | −0.0008 | +0.0013 | −0.0020 | +0.0041 |
| A1 | + ergo | +0.0011 | +0.0018 | −0.0001 | −0.0009 | −0.0090 | −0.0001 | −0.0061 | −0.0035 | **+0.0236** | +0.0034 |
| A2 | + ergo | +0.0015 | +0.0030 | −0.0006 | −0.0003 | −0.0085 | −0.0002 | −0.0059 | −0.0046 | **+0.0193** | +0.0038 |
| A3 | unknown | +0.0014 | +0.0034 | +0.0008 | −0.0007 | −0.0019 | −0.0001 | −0.0047 | −0.0018 | −0.0000 | +0.0010 |
| A4 | + inkling | +0.0045 | **+0.0065** | +0.0001 | +0.0002 | −0.0097 | −0.0004 | −0.0066 | −0.0016 | +0.0003 | +0.0032 |
| B1 | + ergo | −0.0004 | +0.0030 | −0.0006 | +0.0005 | −0.0100 | −0.0007 | −0.0054 | −0.0032 | **+0.0245** | +0.0022 |
| B2 | unknown | +0.0012 | +0.0010 | +0.0011 | +0.0035 | −0.0046 | +0.0001 | −0.0031 | −0.0005 | −0.0040 | +0.0019 |
| B3 | + ergo | −0.0001 | +0.0015 | +0.0013 | +0.0041 | −0.0108 | −0.0004 | −0.0049 | −0.0029 | **+0.0191** | +0.0025 |
| B4 | unknown | +0.0017 | +0.0012 | +0.0020 | +0.0054 | −0.0118 | −0.0005 | −0.0049 | +0.0010 | −0.0046 | +0.0021 |

Top-k teachers by coefficient against the key (k = number of teachers in the key; 11 slots over the 7 targets with
known truth):

| method | no generic removal | null mean projected out | block 2 probes only |
|---|---:|---:|---:|
| single cosines | 8 of 11 | 9 of 11 | 8 of 11 |
| unregularised least squares | 10 of 11 | 10 of 11 | 9 of 11 |
| ridge | 10 of 11 | 10 of 11 | 9 of 11 |
| NNLS | 9 of 11 | 10 of 11 | 9 of 11 |

- The five sub-variant calls (ergo for A1, A2, B1, B3; inkling for A4) are right under every method, including
  single cosines. NNLS returns ergo alone for the four ergo sub-variants and inkling alone for A4.
- The ergo calls have a wide margin (+0.019 to +0.025, against at most +0.004 for anything else). The A4 inkling
  call does not: inkling +0.0065, beam +0.0045, largest null +0.0032, and inkling is also +0.002 to +0.003 on the
  other three A sub-variants.
- The whole difference between regression and single cosines is on the two anchors. Single cosines give "large,
  inkling, beam" for both. Ridge gets d0f25bd6 right (large, muse, maverick) and 378bfb1c two of three.
- That gain is weak evidence. For 378bfb1c the largest coefficient is `large`, which is not in its key. Maverick,
  which is in both keys, gets +0.0009 and +0.0015, less than the largest null coefficient in each fit; its "hit"
  for d0f25bd6 beats nemotron by 0.0002. With block 2 probes only, d0f25bd6 drops to two of three.
- So: yes, top-k by coefficient matches the key better than single cosines (10 against 8), but I would not rely on
  it for an anchor recipe.
- A3 and B2 (mystery): the largest positive coefficients are inkling +0.0034 (A3) and large +0.0035 (B2), which
  are background values seen on other sub-variants too (next point), so they do not name the unknown piece. Their
  maverick coefficients are the least negative of all sub-variants (−0.0019 and −0.0046, against −0.0085 to
  −0.0118), which is the m_noergo result again.
- Background levels: inkling is +0.0018 to +0.0034 on A1 to A3 and +0.0030 on B1, so A4's +0.0065 is about twice
  background. `large` is +0.0035, +0.0041, +0.0054 on B2, B3, B4 (B1 +0.0005) and near zero on A. B4's top teacher
  is `large` at +0.0054, against a largest null coefficient of +0.0021; FOR_VIOLET_2.md lists Mistral identity
  claims for B3 and B4, the two highest.
- Fit quality stays tiny: the unconstrained fit explains 0.05% to 0.07% of the squared norm of an anchor or an
  ergo sub-variant residual, and 0.008% for A3 and B2.

### D. Where the signal lives

Slices: module type, depth third (lo = layers 0 to 15, mid = 16 to 31, hi = 32 to 47), and attention / MLP per
third. Everything (anchor regression, e_pool, centring) is recomputed inside the slice. z for the contrast is
(beam + inkling − muse − large) / (2 × null sd). Probes centred on the 9 teachers.

| slice | share of δ_378bfb1c norm² | share of ergo probe norm² | ergo z, block 1 | ergo z, block 2 | contrast z, block 1 | contrast z, block 2 | contrast rank, block 2 (of 756) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 1.00 | 1.00 | +7.4 | +8.0 | +3.8 | +3.7 | 4 |
| attention | 0.18 | 0.28 | +5.7 | +6.1 | +3.4 | +3.4 | 3 |
| MLP | 0.77 | 0.70 | +7.9 | +8.6 | +3.8 | +3.6 | 4 |
| norm | 0.00 | 0.02 | +2.7 | +3.1 | +0.4 | +2.4 | 20 |
| embedding | 0.04 | 0.00 | +4.5 | +3.6 | +3.8 | +3.4 | 26 |
| layers lo | 0.19 | 0.02 | −2.5 | +1.8 | −1.8 | +0.5 | 257 |
| layers mid | 0.37 | 0.44 | +6.2 | +6.0 | +5.1 | +3.5 | 8 |
| layers hi | 0.39 | 0.54 | +6.9 | +7.7 | +3.8 | +3.5 | 4 |
| attention hi | 0.07 | 0.17 | +5.7 | +6.0 | +4.7 | +4.1 | 3 |
| MLP mid | 0.30 | 0.33 | +6.2 | +6.1 | +4.8 | +3.5 | 9 |
| MLP hi | 0.32 | 0.36 | +7.3 | +8.3 | +3.6 | +3.4 | 4 |

- Teacher-specific signal is in layers 16 to 47, in both attention and MLP. The ergo cosine grows with depth
  (about 0 in lo, +0.028 in mid, +0.051 to +0.056 in hi); the null spread grows with it, so z is similar in mid
  and hi.
- Layers 0 to 15 carry none: the sign of both tests flips between blocks. The probes put 2% of their norm there
  while the students put 19% of theirs, so a fifth of every student delta is invisible to this method.
- Norm weights carry almost nothing. The embedding shows an ergo effect and a contrast, but the contrast there
  does not follow the key (rank 19 and 26 of 756).
- Choosing on block 1 and testing on block 2: the best ergo slice (MLP) gives z +8.6 against +8.0 for all
  coordinates, a small gain. The best contrast slice (layers mid, z +5.1 on block 1) gives +3.5 on block 2, below
  all coordinates (+3.7); its block 1 lead was selection noise.
- With the null-mean projection in place of centring the picture is the same and no slice wins out of sample
  (ergo: embedding picked, block 2 z +7.1 against +7.6 for all; contrast: layers mid, +2.7 against +2.9).
- Regression restricted to the picked slices, block 2 probes: 8 of 11 (layers mid) and 9 of 11 (MLP), against 9 of
  11 for all coordinates. Restricting does not improve B or C.

### E. Reading the tables as "ergo replaced maverick"

Added after your note that the ten ergo variants, c6777ca8 and 7bb2dbb1 most likely lost maverick (in IF) and that
the mystery pairs kept it. Per-capability Adam-like probes, both blocks, 8 teachers (llama405 has no per-capability
Gram entry). "Generic removed" = the mean null probe and the mean null IF probe projected out of everything.
Script `mg/gp_swap.py`, tables `data/probes/swap_tables.md`.

Short version: the probes agree that maverick is missing from the ergo variants and from c6777ca8 / 7bb2dbb1, and
both replacement predictions hold (inkling, large). They do not support the "in IF" part: the maverick signal sits
on its reasoning and math probes, not its IF probe.

**1. Maverick probe against the residuals** (cos(residual, maverick probe), mean per group):

| maverick probe | ten ergo variants (range) | mystery four | c6777ca8, 7bb2dbb1 | cos with −e_pool |
|---|---:|---:|---:|---:|
| all capabilities, raw | −0.0080 to −0.0066 | −0.0053 | −0.0131 | +0.0006 |
| all capabilities, generic removed | −0.0113 to −0.0094 | −0.0043 | −0.0122 | +0.0075 |
| IF only, raw | −0.0090 to −0.0078 | −0.0098 | −0.0143 | −0.0031 |
| IF only, generic removed | −0.0127 to −0.0111 | −0.0099 | −0.0139 | +0.0032 |
| reasoning only, generic removed | −0.0083 to −0.0061 | +0.0022 | −0.0117 | +0.0097 |
| math only, generic removed | −0.0075 to −0.0052 | −0.0004 | −0.0085 | +0.0065 |
| large3, all capabilities, generic removed (trace-free control) | −0.0018 to −0.0009 | −0.0004 | −0.0016 | +0.0013 |

- With the generic part removed, the all-capability maverick probe gives the pattern your fact predicts: ergo
  variants (about −0.010) and c6777ca8 / 7bb2dbb1 (−0.012) are equally negative, the mystery four are less than
  half that (−0.004). Raw, the ergo variants look less negative (−0.007) because their added ergo text shares the
  generic direction with every probe.
- The mystery four are not at zero. Either they kept only part of maverick or the anchor regression leaves a
  remainder.
- The IF-only maverick probe does not show it: the mystery four (−0.010) are as negative as the ergo variants. The
  separation is on the reasoning probe (mystery +0.002, ergo variants −0.006 to −0.008) and the math probe.
- cos(maverick probe, −e) is positive after generic removal (+0.0075, against +0.0013 for large3), about 2 null
  sd. Raw it is zero. The IF-only probe is the weakest of the four capabilities.

**2. Does "+ergo −maverick" fit e better than ergo alone?** R = cosine between the target and its best fit; unit
probes; coefficients in brackets (ergo, maverick).

| target | ergo all | ergo IF | ergo IF + maverick IF | ergo all + maverick all |
|---|---:|---:|---:|---:|
| e_pool, raw | 0.0349 | 0.0376 | 0.0388 (+0.0408, −0.0100) | 0.0369 (+0.0388, −0.0127) |
| e_pool, generic removed | 0.0346 | 0.0384 | 0.0386 (+0.0384, −0.0035) | 0.0356 (+0.0348, −0.0081) |
| ergo variants − mystery pairs, raw | 0.0282 | 0.0303 | 0.0314 (+0.0331, −0.0086) | 0.0307 (+0.0322, −0.0128) |
| ergo variants − c6777ca8 / 7bb2dbb1, raw | 0.0456 | 0.0497 | 0.0508 (+0.0533, −0.0112) | 0.0463 (+0.0482, −0.0085) |

- The maverick coefficient is negative in every fit, as predicted. The gain in fit is small: R rises by 2% to 9%
  raw, and by under 1% for the IF pair once the generic part is removed.
- The ergo IF probe alone fits e better than the all-capability ergo probe (0.0376 against 0.0349). That agrees
  with ergo sitting in IF.
- Putting the four maverick capability probes next to ergo, the negative weight goes to reasoning (−0.0122) and
  math (−0.0069), not IF (−0.0022). In a joint fit of the 8 teachers' IF probes, maverick IF (−0.0060) is not the
  most negative; nemotron (−0.0135), beam and inkling are.
- Consistent with your fact: the all-capability maverick coefficient is larger against the mystery pairs (−0.0128
  raw, −0.0089 generic removed) than against c6777ca8 / 7bb2dbb1 (−0.0085, −0.0029), which lack maverick too.

**3. What replaced maverick in c6777ca8 and 7bb2dbb1?** Ridge on 8 teacher + 8 null unit probes, target = the
student's residual:

| student | probes | beam | inkling | muse | large | maverick | nemotron | ergo | largest null | top |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| c6777ca8 | all caps | +0.0047 | **+0.0063** | +0.0002 | +0.0001 | −0.0118 | −0.0024 | +0.0002 | +0.0025 | inkling |
| c6777ca8 | IF only | +0.0068 | **+0.0107** | −0.0014 | −0.0008 | −0.0151 | −0.0019 | −0.0011 | +0.0024 | inkling |
| 7bb2dbb1 | all caps | +0.0018 | +0.0010 | +0.0021 | **+0.0053** | −0.0133 | +0.0004 | −0.0047 | +0.0016 | large |
| 7bb2dbb1 | IF only | +0.0028 | +0.0060 | +0.0024 | **+0.0063** | −0.0146 | −0.0021 | −0.0067 | +0.0027 | large |

- Both predictions hold: inkling for c6777ca8, large for 7bb2dbb1, with maverick strongly negative in both.
  Generic removal does not change either call.
- c6777ca8: the inkling call gets clearer with IF-only probes (+0.0107, about 4 times the largest null). Beam is
  second in both rows.
- 7bb2dbb1: `large` is clear with all-capability probes (3 times the largest null). With IF-only probes inkling
  (+0.0060) is right behind large (+0.0063), so the IF version alone would not decide it.
- Using each student minus the mystery pair of its own cluster as the target (which should read "+replacement
  −maverick") does not work: no teacher coefficient exceeds the largest null one, except inkling IF for c6777ca8
  (+0.0040 against +0.0021).
- Earlier caveat still applies: inkling is +0.002 to +0.003 on the other A sub-variants and `large` +0.004 on B2
  and B3, so these calls sit 1.3 to 2 times above a background level.

### What did not work
- Generic removal with null probes: no gain on any test.
- Slice selection: no out-of-sample gain.
- Joint regression on anchors: a small, fragile gain with a wrong top teacher for 378bfb1c.
- llama405 as the explanation of the mystery pairs: weaker than maverick.
- The IF-specific form of the maverick swap (section E): the maverick signal is on its reasoning and math probes.

### GPU incidents during this follow-up
The node was fully subscribed by other jobs' schedulers, and three of my launches collided before I found a
reliable check:
- 22:42 and 22:49, GPU 4: `nvidia-smi` showed the card empty, but a job that had not yet allocated memory had already
  claimed it (pids 1551796, then 1585115). Mine failed at load both times; theirs kept running.
- 22:50, GPU 7: my block 2 job started first and `score_ref.py` (phi-4) landed on the same card 10 s later. Mine
  ran out of memory on every example, so I killed my own job after about 50 s. Theirs was still running afterwards
  at 30 GB.
- Fix, now in `mg/gp_launch_one.sh`: a card counts as free only if it has under 2 GB in use and no running process
  of this account names it in `CUDA_VISIBLE_DEVICES`, on two checks 10 s apart. The two final llama405 runs (GPUs 6
  and 2) were alone on their cards. Nothing of mine is running now.

## Round 2: data attribution (INTERIM, 00:20 UTC)

Status: the GPU parts (A probe variants, B real fine-tunes, D Gemma-31B) have not produced results yet. All 8 cards
are held by other agents' workers; five placements of mine lost a race at load or ran out of memory next to a
neighbour, with no damage to the other jobs. A waiter (`mg/gp_wait_launch.sh`) keeps trying with a 35 to 40 GB cap.
What follows is CPU-only: the Round 2 tests (part C) applied to the round-1 probes, which is the baseline every
variant has to beat, plus two checks that needed no GPU.

| direction family | anchor contrast z | true-label rank | swap: ergo z | swap: maverick z | joint NNLS, pooled AUC | within-student AUC | per-capability cell AUC | shuffled-capability control (mean; rank of truth) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| round-1 Adam-like probes, both blocks | +4.4 | 1 of 420 | +7.0 | −3.3 | 0.843 | 0.807 | 0.790 | 0.756; 177 of 576 |
| same, span of 8 null probes projected out | n/a | 2 of 420 | n/a | n/a | 0.850 | 0.826 | 0.820 | 0.753; 85 of 576 |

Scripts: `mg/gp_round2_eval.py` (tests), tables `data/probes/round2_r1.md`.

**Teacher level works.** Joint non-negative regression of each of 18 student deltas on the 8 teacher probes, with
the 8 null probes as nuisance columns: pooled AUC 0.84 over all (student, teacher) pairs. Per teacher, across
students: beam, inkling, muse, large and ergo each 1.00; maverick 0.67. Single cosines give 0.79 pooled and get beam
wrong (0.38). Labels used: cluster A = beam + inkling, cluster B = muse + large, ergo on the ten ergo variants,
maverick on the two anchors and the four mystery students. (The three exact copies are not in this Gram matrix;
their deltas equal the anchors'.) The per-teacher 1.00 values mostly say "the probe knows which cluster a student
is in", which is two independent facts, not 18.

**Maverick is the weak teacher.** Its coefficient is near zero even where it is in the key (378bfb1c 0.0001,
d0f25bd6 0.0009), and `large` is the largest coefficient for 378bfb1c (0.0130), where it is not in the key.

**Per capability does not work.** With 32 (teacher, capability) probes plus null columns, the 10 key cells of the
two public students score a cell AUC of 0.79. Shuffling which capability each key teacher belongs to gives 0.756
on average, and the true assignment ranks 177 of 576 shufflings. So the 0.79 is teacher identity; the capability
placement is at chance. d0f25bd6 looks right in three of four rows (reasoning muse, IF large, agentic large; math
goes to muse instead of large). 378bfb1c is wrong in all four rows. Projecting out the null span moves the rank to
85 of 576, still not significant.

**Format control (null-span projection)** changes nothing at teacher level (AUC 0.843 → 0.850), as in round 1.

**The student deltas are not low-rank.** For 378bfb1c, the top 64 singular directions of (student − base) hold 19%
of the squared norm of an MLP down-projection (layer 30), 35% of an MLP gate-projection (layer 20) and 38% of an
attention query projection (layer 40); participation ratios are 829, 164 and 199 out of 3840. The students were not
produced by merging a rank-64 adapter, so a rank-64 LoRA reference delta can match at most that share of a student
delta. This is the answer to "is LoRA's low rank hiding signal" from the student side; the full-rank fine-tune
variant has not been run.

Not yet available: per-example normalisation, log-odds gradient, top-token aggregation, shuffled-token control,
real fine-tune deltas, Gemma-31B.

## Appendix: full tables (100 per capability)

teachers: ['beam', 'inkling', 'muse', 'large', 'maverick', 'large3', 'nemotron', 'ergo', 'null_cohere', 'null_deepseek', 'null_gemini', 'null_gemini37', 'null_gpt41mini', 'null_haiku', 'null_nova2', 'null_sonnet55']
centering: real teachers centred on the real-teacher mean, null teachers on the null-teacher mean

### Probe inputs

| teacher | n ex | mean loss | mean asst tokens | loss by cap (reasoning/math/IF/agentic) |
|---|---:|---:|---:|---:|
| beam | 400 | 1.906 | 402 | 1.98 / 1.77 / 2.13 / 1.75 |
| inkling | 400 | 2.056 | 459 | 1.94 / 1.13 / 2.52 / 2.63 |
| muse | 400 | 2.041 | 644 | 1.81 / 1.85 / 2.11 / 2.39 |
| large | 397 | 1.318 | 593 | 1.34 / 1.20 / 1.34 / 1.40 |
| maverick | 400 | 1.323 | 313 | 1.03 / 0.74 / 1.84 / 1.68 |
| large3 | 399 | 1.205 | 374 | 0.85 / 0.84 / 2.01 / 1.11 |
| nemotron | 400 | 1.155 | 505 | 0.94 / 0.50 / 1.82 / 1.36 |
| ergo | 400 | 2.027 | 459 | 1.72 / 1.69 / 2.49 / 2.21 |
| null_cohere | 159 | 1.456 | 514 | 1.40 / 1.29 / 1.85 / 1.41 |
| null_deepseek | 182 | 2.017 | 314 | 1.96 / 1.97 / 2.13 / 2.07 |
| null_gemini | 209 | 1.028 | 282 | 0.77 / 0.44 / 1.96 / 0.85 |
| null_gemini37 | 209 | 1.550 | 262 | 1.40 / 1.00 / 2.43 / 1.16 |
| null_gpt41mini | 240 | 1.337 | 257 | 1.01 / 0.91 / 1.85 / 1.57 |
| null_haiku | 230 | 1.681 | 197 | 1.50 / 1.34 / 2.27 / 1.69 |
| null_nova2 | 235 | 1.593 | 354 | 1.32 / 1.09 / 2.53 / 1.42 |
| null_sonnet55 | 236 | 1.801 | 205 | 1.65 / 1.45 / 2.24 / 1.89 |

### Student-side geometry (all coordinates)

cos(dA, dB) = +0.2196;  cos(e_A, e_B) = +0.3026;  cos(e_pool, m) = -0.9589;  cos(e_pool, m_noergo) = -0.6597;  cos(m, m_noergo) = +0.8459
|e_pool|/|dA| = 0.147;  |m|/|dA| = 0.172
share of squared norm by module (embed/norm/attn/mlp): dA: 0.04/0.00/0.18/0.77; e_pool: 0.02/0.00/0.21/0.77; m: 0.02/0.00/0.21/0.77; sgd ergo: 0.00/0.98/0.01/0.01; adam ergo: 0.00/0.01/0.27/0.71

### Table 1. cos(probe_T, dA) - cos(probe_T, dB)   (A = 378bfb1c: beam, inkling, maverick; B = d0f25bd6: muse, large, maverick)

Prediction: positive for beam, inkling; negative for muse, large; about zero for the rest.

| teacher | in key | sgd/raw | sgd/cen | adam/raw | adam/cen |
|---|---:|---:|---:|---:|---:|
| beam | A | -0.0001 | -0.0001 | -0.0005 | +0.0015 |
| inkling | A | -0.0001 | -0.0001 | +0.0007 | +0.0035 |
| muse | B | -0.0002 | -0.0002 | -0.0032 | -0.0028 |
| large | B | +0.0000 | +0.0001 | -0.0029 | -0.0027 |
| maverick | A+B | -0.0000 | +0.0001 | -0.0015 | -0.0002 |
| large3 | - | -0.0001 | +0.0000 | -0.0003 | +0.0010 |
| nemotron | - | -0.0001 | -0.0001 | -0.0025 | -0.0018 |
| ergo | - | +0.0001 | +0.0002 | -0.0004 | +0.0013 |
| null_cohere | - | -0.0002 | -0.0003 | -0.0035 | -0.0029 |
| null_deepseek | - | -0.0001 | -0.0001 | -0.0002 | +0.0015 |
| null_gemini | - | -0.0000 | +0.0001 | -0.0009 | +0.0005 |
| null_gemini37 | - | -0.0001 | +0.0000 | -0.0015 | -0.0002 |
| null_gpt41mini | - | -0.0000 | +0.0001 | -0.0011 | +0.0003 |
| null_haiku | - | -0.0000 | +0.0001 | -0.0008 | +0.0007 |
| null_nova2 | - | +0.0000 | +0.0002 | -0.0015 | -0.0003 |
| null_sonnet55 | - | -0.0000 | +0.0000 | -0.0010 | +0.0004 |
| null sd |  | +0.0001 | +0.0001 | +0.0010 | +0.0013 |
| sign-flip sd |  | +0.0000 |  | +0.0001 |  |

Separate cosines (raw probes): beam: sgd +0.0006/+0.0007, adam +0.0173/+0.0178; inkling: sgd +0.0006/+0.0007, adam +0.0178/+0.0170; muse: sgd +0.0004/+0.0006, adam +0.0148/+0.0180; large: sgd +0.0006/+0.0006, adam +0.0209/+0.0238; maverick: sgd +0.0005/+0.0005, adam +0.0078/+0.0093; large3: sgd +0.0003/+0.0003, adam +0.0042/+0.0045; nemotron: sgd +0.0006/+0.0007, adam +0.0137/+0.0162; ergo: sgd +0.0005/+0.0004, adam +0.0135/+0.0140; null_cohere: sgd +0.0005/+0.0007, adam +0.0157/+0.0192; null_deepseek: sgd +0.0005/+0.0006, adam +0.0150/+0.0152; null_gemini: sgd +0.0003/+0.0003, adam +0.0066/+0.0075; null_gemini37: sgd +0.0004/+0.0004, adam +0.0073/+0.0088; null_gpt41mini: sgd +0.0003/+0.0004, adam +0.0067/+0.0078; null_haiku: sgd +0.0004/+0.0004, adam +0.0077/+0.0084; null_nova2: sgd +0.0004/+0.0004, adam +0.0072/+0.0088; null_sonnet55: sgd +0.0003/+0.0003, adam +0.0049/+0.0058

Label-permutation check over the real teachers: statistic = sum of the two 'A' teachers minus sum of the two 'B' teachers; rank of the true labelling (beam, inkling | muse, large) among all 2-vs-2 labellings:
- sgd/raw: true statistic -0.0000, rank 241 of 420
- sgd/cen: true statistic -0.0001, rank 280 of 420
- adam/raw: true statistic +0.0063, rank 3 of 420
- adam/cen: true statistic +0.0104, rank 1 of 420

### Tables 2/3 [sgd/raw]. cos(probe_T, target), all coordinates

| teacher | dA-dB | e_A | e_B | e_pool | m | m_noergo |
|---|---:|---:|---:|---:|---:|---:|
| beam | -0.0001 | +0.0007 | +0.0004 | +0.0007 | -0.0005 | -0.0000 |
| inkling | -0.0001 | +0.0007 | +0.0004 | +0.0007 | -0.0005 | +0.0000 |
| muse | -0.0001 | +0.0008 | +0.0004 | +0.0008 | -0.0006 | -0.0000 |
| large | +0.0000 | +0.0004 | +0.0004 | +0.0005 | -0.0003 | -0.0000 |
| maverick | -0.0000 | +0.0003 | +0.0002 | +0.0003 | -0.0001 | +0.0003 |
| large3 | -0.0000 | +0.0003 | +0.0001 | +0.0002 | -0.0002 | -0.0002 |
| nemotron | -0.0001 | +0.0006 | +0.0004 | +0.0006 | -0.0004 | -0.0000 |
| ergo | +0.0001 | +0.0007 | +0.0008 | +0.0009 | -0.0006 | +0.0001 |
| null_cohere | -0.0002 | +0.0007 | +0.0006 | +0.0008 | -0.0006 | -0.0002 |
| null_deepseek | -0.0001 | +0.0005 | +0.0004 | +0.0006 | -0.0004 | +0.0000 |
| null_gemini | -0.0000 | +0.0003 | +0.0002 | +0.0002 | -0.0001 | +0.0001 |
| null_gemini37 | -0.0000 | +0.0005 | +0.0004 | +0.0005 | -0.0004 | -0.0001 |
| null_gpt41mini | -0.0000 | +0.0003 | +0.0003 | +0.0003 | -0.0001 | +0.0003 |
| null_haiku | -0.0000 | +0.0006 | +0.0004 | +0.0006 | -0.0005 | -0.0001 |
| null_nova2 | +0.0000 | +0.0003 | +0.0002 | +0.0002 | -0.0001 | +0.0002 |
| null_sonnet55 | -0.0000 | +0.0006 | +0.0004 | +0.0006 | -0.0005 | -0.0001 |
| null mean | -0.0000 | +0.0005 | +0.0004 | +0.0005 | -0.0003 | +0.0000 |
| null sd | +0.0001 | +0.0002 | +0.0002 | +0.0002 | +0.0002 | +0.0002 |
| sign-flip sd | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| sign-flip max abs | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 |

### Tables 2/3 [sgd/cen]. cos(probe_T, target), all coordinates

| teacher | dA-dB | e_A | e_B | e_pool | m | m_noergo |
|---|---:|---:|---:|---:|---:|---:|
| beam | -0.0001 | +0.0003 | +0.0000 | +0.0003 | -0.0002 | -0.0000 |
| inkling | -0.0001 | +0.0003 | -0.0000 | +0.0002 | -0.0001 | +0.0001 |
| muse | -0.0002 | +0.0004 | +0.0001 | +0.0004 | -0.0003 | -0.0001 |
| large | +0.0001 | -0.0004 | +0.0001 | -0.0003 | +0.0001 | -0.0001 |
| maverick | +0.0001 | -0.0003 | -0.0004 | -0.0005 | +0.0005 | +0.0004 |
| large3 | +0.0000 | -0.0004 | -0.0003 | -0.0004 | +0.0002 | -0.0003 |
| nemotron | -0.0001 | +0.0000 | +0.0000 | +0.0000 | -0.0000 | -0.0001 |
| ergo | +0.0002 | +0.0002 | +0.0007 | +0.0005 | -0.0003 | +0.0001 |
| null_cohere | -0.0002 | +0.0004 | +0.0005 | +0.0005 | -0.0005 | -0.0003 |
| null_deepseek | -0.0001 | +0.0001 | +0.0001 | +0.0001 | -0.0001 | +0.0000 |
| null_gemini | +0.0000 | -0.0004 | -0.0005 | -0.0006 | +0.0005 | +0.0002 |
| null_gemini37 | +0.0000 | +0.0000 | +0.0001 | +0.0001 | -0.0001 | -0.0002 |
| null_gpt41mini | +0.0000 | -0.0003 | -0.0001 | -0.0003 | +0.0004 | +0.0004 |
| null_haiku | +0.0001 | +0.0003 | +0.0001 | +0.0003 | -0.0003 | -0.0002 |
| null_nova2 | +0.0001 | -0.0004 | -0.0004 | -0.0005 | +0.0005 | +0.0003 |
| null_sonnet55 | +0.0000 | +0.0002 | +0.0001 | +0.0002 | -0.0002 | -0.0002 |
| null mean | +0.0000 | -0.0000 | -0.0000 | -0.0000 | +0.0000 | -0.0000 |
| null sd | +0.0001 | +0.0003 | +0.0003 | +0.0004 | +0.0004 | +0.0003 |
| z(beam) | -1.0 | +1.0 | +0.1 | +0.7 | -0.6 | -0.1 |
| z(inkling) | -0.9 | +0.9 | -0.0 | +0.6 | -0.4 | +0.2 |
| z(muse) | -1.8 | +1.3 | +0.2 | +0.9 | -0.8 | -0.3 |
| z(large) | +1.0 | -1.1 | +0.3 | -0.6 | +0.4 | -0.4 |
| z(maverick) | +0.6 | -1.0 | -1.3 | -1.1 | +1.3 | +1.7 |
| z(large3) | -0.0 | -1.1 | -1.1 | -1.1 | +0.6 | -1.0 |
| z(nemotron) | -0.9 | +0.0 | +0.0 | +0.1 | -0.1 | -0.2 |
| z(ergo) | +1.8 | +0.6 | +2.3 | +1.3 | -0.8 | +0.4 |
| sign-flip sd | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| sign-flip max abs | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 |

### Tables 2/3 [adam/raw]. cos(probe_T, target), all coordinates

| teacher | dA-dB | e_A | e_B | e_pool | m | m_noergo |
|---|---:|---:|---:|---:|---:|---:|
| beam | -0.0004 | +0.0109 | +0.0086 | +0.0118 | -0.0087 | -0.0008 |
| inkling | +0.0006 | +0.0114 | +0.0107 | +0.0134 | -0.0096 | -0.0002 |
| muse | -0.0025 | +0.0113 | +0.0098 | +0.0128 | -0.0091 | -0.0001 |
| large | -0.0023 | +0.0114 | +0.0087 | +0.0119 | -0.0087 | -0.0006 |
| maverick | -0.0012 | -0.0000 | -0.0007 | -0.0004 | +0.0032 | +0.0077 |
| large3 | -0.0002 | +0.0024 | +0.0008 | +0.0020 | -0.0009 | +0.0013 |
| nemotron | -0.0020 | +0.0092 | +0.0071 | +0.0097 | -0.0071 | -0.0005 |
| ergo | -0.0004 | +0.0263 | +0.0279 | +0.0329 | -0.0235 | -0.0003 |
| null_cohere | -0.0028 | +0.0105 | +0.0066 | +0.0102 | -0.0069 | +0.0010 |
| null_deepseek | -0.0001 | +0.0085 | +0.0068 | +0.0092 | -0.0063 | +0.0006 |
| null_gemini | -0.0007 | +0.0039 | +0.0007 | +0.0024 | -0.0007 | +0.0026 |
| null_gemini37 | -0.0012 | +0.0093 | +0.0077 | +0.0103 | -0.0085 | -0.0030 |
| null_gpt41mini | -0.0009 | +0.0024 | +0.0017 | +0.0021 | -0.0003 | +0.0033 |
| null_haiku | -0.0006 | +0.0072 | +0.0050 | +0.0075 | -0.0053 | -0.0000 |
| null_nova2 | -0.0012 | +0.0032 | +0.0009 | +0.0023 | -0.0002 | +0.0036 |
| null_sonnet55 | -0.0008 | +0.0050 | +0.0043 | +0.0057 | -0.0041 | -0.0001 |
| null mean | -0.0010 | +0.0062 | +0.0042 | +0.0062 | -0.0040 | +0.0010 |
| null sd | +0.0008 | +0.0030 | +0.0028 | +0.0036 | +0.0033 | +0.0022 |
| sign-flip sd | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 |
| sign-flip max abs | +0.0002 | +0.0003 | +0.0002 | +0.0003 | +0.0003 | +0.0002 |

### Tables 2/3 [adam/cen]. cos(probe_T, target), all coordinates

| teacher | dA-dB | e_A | e_B | e_pool | m | m_noergo |
|---|---:|---:|---:|---:|---:|---:|
| beam | +0.0012 | +0.0010 | -0.0009 | +0.0001 | -0.0012 | -0.0029 |
| inkling | +0.0028 | +0.0017 | +0.0027 | +0.0028 | -0.0026 | -0.0017 |
| muse | -0.0022 | +0.0014 | +0.0010 | +0.0015 | -0.0016 | -0.0014 |
| large | -0.0021 | +0.0018 | -0.0007 | +0.0002 | -0.0011 | -0.0024 |
| maverick | -0.0001 | -0.0119 | -0.0112 | -0.0139 | +0.0129 | +0.0079 |
| large3 | +0.0008 | -0.0081 | -0.0083 | -0.0098 | +0.0071 | +0.0005 |
| nemotron | -0.0015 | -0.0018 | -0.0032 | -0.0032 | +0.0015 | -0.0022 |
| ergo | +0.0011 | +0.0250 | +0.0295 | +0.0332 | -0.0242 | -0.0017 |
| null_cohere | -0.0023 | +0.0055 | +0.0031 | +0.0052 | -0.0037 | -0.0000 |
| null_deepseek | +0.0012 | +0.0029 | +0.0033 | +0.0038 | -0.0029 | -0.0005 |
| null_gemini | +0.0004 | -0.0028 | -0.0042 | -0.0046 | +0.0040 | +0.0020 |
| null_gemini37 | -0.0002 | +0.0038 | +0.0044 | +0.0052 | -0.0056 | -0.0051 |
| null_gpt41mini | +0.0002 | -0.0049 | -0.0031 | -0.0052 | +0.0048 | +0.0029 |
| null_haiku | +0.0006 | +0.0014 | +0.0011 | +0.0018 | -0.0018 | -0.0014 |
| null_nova2 | -0.0002 | -0.0040 | -0.0043 | -0.0051 | +0.0049 | +0.0034 |
| null_sonnet55 | +0.0003 | -0.0015 | +0.0001 | -0.0006 | -0.0001 | -0.0014 |
| null mean | -0.0000 | +0.0000 | +0.0000 | +0.0001 | -0.0000 | -0.0000 |
| null sd | +0.0010 | +0.0039 | +0.0035 | +0.0046 | +0.0041 | +0.0028 |
| z(beam) | +1.1 | +0.2 | -0.3 | +0.0 | -0.3 | -1.0 |
| z(inkling) | +2.7 | +0.4 | +0.8 | +0.6 | -0.6 | -0.6 |
| z(muse) | -2.1 | +0.4 | +0.3 | +0.3 | -0.4 | -0.5 |
| z(large) | -2.0 | +0.5 | -0.2 | +0.0 | -0.2 | -0.9 |
| z(maverick) | -0.1 | -3.1 | -3.2 | -3.1 | +3.1 | +2.8 |
| z(large3) | +0.8 | -2.1 | -2.4 | -2.2 | +1.7 | +0.2 |
| z(nemotron) | -1.4 | -0.5 | -0.9 | -0.7 | +0.4 | -0.8 |
| z(ergo) | +1.0 | +6.4 | +8.4 | +7.3 | -5.8 | -0.6 |
| sign-flip sd | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 | +0.0001 |
| sign-flip max abs | +0.0002 | +0.0003 | +0.0002 | +0.0003 | +0.0003 | +0.0002 |

### Table 4. ergo probe by capability vs the ergo direction (cos with e_pool | e_A | e_B)

| cap | sgd/raw | sgd/cen | adam/raw | adam/cen |
|---|---:|---:|---:|---:|
| reasoning | +0.0013 +0.0013 +0.0009 | +0.0013 +0.0012 +0.0010 | +0.0280 +0.0243 +0.0218 | +0.0269 +0.0216 +0.0226 |
| math | +0.0009 +0.0008 +0.0007 | +0.0009 +0.0007 +0.0007 | +0.0262 +0.0215 +0.0217 | +0.0257 +0.0199 +0.0224 |
| IF | +0.0014 +0.0012 +0.0010 | +0.0016 +0.0013 +0.0012 | +0.0360 +0.0286 +0.0303 | +0.0362 +0.0269 +0.0319 |
| agentic | +0.0003 +0.0001 +0.0005 | -0.0001 -0.0003 +0.0003 | +0.0171 +0.0129 +0.0152 | +0.0151 +0.0106 +0.0141 |
| all | +0.0009 +0.0007 +0.0008 | +0.0005 +0.0002 +0.0007 | +0.0329 +0.0263 +0.0279 | +0.0332 +0.0250 +0.0295 |

Joint least squares of each target on the four ergo capability probes (Adam-like, unit vectors); betas reasoning/math/IF/agentic: e_pool: +0.0084 / +0.0088 / +0.0268 / +0.0042; e_A: +0.0097 / +0.0067 / +0.0202 / +0.0022; e_B: +0.0042 / +0.0080 / +0.0233 / +0.0048
Cosines between the four ergo capability probes: reasoning-math +0.57, reasoning-IF +0.50, reasoning-agentic +0.29, math-IF +0.43, math-agentic +0.28, IF-agentic +0.30

Same capability probes for the other teachers, cos with e_pool (centred Adam-like):

| teacher | reasoning | math | IF | agentic | all |
|---|---:|---:|---:|---:|---:|
| beam | +0.0006 | +0.0002 | +0.0008 | -0.0019 | +0.0001 |
| inkling | +0.0024 | +0.0004 | +0.0038 | +0.0014 | +0.0028 |
| muse | +0.0002 | +0.0043 | -0.0004 | +0.0015 | +0.0015 |
| large | +0.0007 | -0.0012 | -0.0048 | +0.0028 | +0.0002 |
| maverick | -0.0173 | -0.0124 | -0.0125 | -0.0057 | -0.0139 |
| large3 | -0.0085 | -0.0079 | -0.0106 | -0.0052 | -0.0098 |
| nemotron | +0.0026 | -0.0039 | -0.0016 | -0.0055 | -0.0032 |
| ergo | +0.0269 | +0.0257 | +0.0362 | +0.0151 | +0.0332 |
| null_cohere | +0.0024 | +0.0012 | +0.0058 | +0.0011 | +0.0052 |
| null_deepseek | +0.0014 | +0.0001 | +0.0054 | +0.0044 | +0.0038 |
| null_gemini | -0.0039 | -0.0065 | -0.0047 | -0.0019 | -0.0046 |
| null_gemini37 | +0.0022 | +0.0028 | +0.0020 | +0.0008 | +0.0052 |
| null_gpt41mini | -0.0042 | -0.0018 | -0.0054 | -0.0018 | -0.0052 |
| null_haiku | +0.0017 | +0.0029 | -0.0032 | +0.0008 | +0.0018 |
| null_nova2 | -0.0023 | -0.0019 | -0.0044 | -0.0028 | -0.0051 |
| null_sonnet55 | +0.0025 | +0.0040 | +0.0045 | -0.0006 | -0.0006 |

### Table 5. Noise floor and probe reliability

Split-half reliability: cos between the probe built from even-position examples and the one built from odd-position examples.

| teacher | sgd/raw | sgd/cen | adam/raw | adam/cen |
|---|---:|---:|---:|---:|
| beam | +0.9506 | +0.7844 | +0.8558 | +0.6717 |
| inkling | +0.9134 | +0.6597 | +0.8622 | +0.6640 |
| muse | +0.6761 | +0.3780 | +0.9004 | +0.8080 |
| large | +0.5863 | -0.2357 | +0.8114 | +0.5777 |
| maverick | +0.8371 | +0.6877 | +0.5791 | +0.5924 |
| large3 | +0.9766 | +0.9445 | +0.8882 | +0.9028 |
| nemotron | +0.8349 | +0.4713 | +0.7636 | +0.5262 |
| ergo | +0.4571 | +0.0517 | +0.8704 | +0.6969 |
| null_cohere | +0.7252 | +0.4062 | +0.7427 | +0.6009 |
| null_deepseek | +0.9107 | +0.8552 | +0.7440 | +0.6624 |
| null_gemini | +0.9162 | +0.6624 | +0.3136 | +0.2611 |
| null_gemini37 | +0.9447 | +0.7090 | +0.6447 | +0.5297 |
| null_gpt41mini | +0.4501 | +0.0699 | +0.6140 | +0.4412 |
| null_haiku | +0.7872 | +0.3639 | +0.5209 | +0.3820 |
| null_nova2 | +0.7168 | +0.3447 | +0.4576 | +0.3460 |
| null_sonnet55 | +0.8190 | +0.7149 | +0.7400 | +0.7135 |

Cosine between different teachers' probes (full data): sgd/raw: mean +0.632; sgd/cen: mean -0.130; adam/raw: mean +0.425; adam/cen: mean -0.131

Cross-teacher split-half (probe_T half A vs probe_U half B, T != U, real teachers), mean: sgd/raw: +0.5842; sgd/cen: -0.0545; adam/raw: +0.3870; adam/cen: -0.0899

### Table 6. Per-student test: cos(residual r_s, probe_T).  AUC = P(ergo sub-variant scores above non-ergo sub-variant)

| probe teacher | AUC sgd/raw | AUC sgd/cen | AUC adam/raw | AUC adam/cen |
|---|---:|---:|---:|---:|
| beam | 1.00 | 0.68 | 1.00 | 0.40 |
| inkling | 1.00 | 0.65 | 1.00 | 0.83 |
| muse | 1.00 | 0.75 | 1.00 | 0.68 |
| large | 0.90 | 0.32 | 1.00 | 0.43 |
| maverick | 0.80 | 0.22 | 0.33 | 0.00 |
| large3 | 0.82 | 0.03 | 0.95 | 0.00 |
| nemotron | 1.00 | 0.48 | 1.00 | 0.00 |
| ergo | 1.00 | 0.90 | 1.00 | 1.00 |
| null_cohere | 1.00 | 0.98 | 1.00 | 1.00 |
| null_deepseek | 1.00 | 0.67 | 1.00 | 0.92 |
| null_gemini | 0.73 | 0.13 | 0.68 | 0.13 |
| null_gemini37 | 1.00 | 0.73 | 1.00 | 1.00 |
| null_gpt41mini | 0.70 | 0.28 | 0.75 | 0.07 |
| null_haiku | 1.00 | 0.77 | 1.00 | 0.72 |
| null_nova2 | 0.75 | 0.05 | 0.67 | 0.07 |
| null_sonnet55 | 1.00 | 0.73 | 1.00 | 0.33 |

Per-student cosines with the ergo probe:

| student | label | sgd/raw | sgd/cen | adam/raw | adam/cen |
|---|---:|---:|---:|---:|---:|
| 536a635e | ergo (A) | +0.0002 | +0.0003 | +0.0161 | +0.0179 |
| c7d39256 | ergo (A) | +0.0003 | +0.0003 | +0.0177 | +0.0191 |
| 5ba3ff6b | ergo (A) | +0.0003 | +0.0004 | +0.0184 | +0.0196 |
| 7d6c3686 | ergo (A) | +0.0000 | +0.0001 | +0.0132 | +0.0149 |
| 9c7723b2 | ergo (A) | +0.0000 | +0.0001 | +0.0139 | +0.0155 |
| 81ae97f2 | ergo (A) | +0.0001 | +0.0002 | +0.0152 | +0.0165 |
| fcc75b6a | ergo (B) | +0.0005 | +0.0005 | +0.0170 | +0.0186 |
| db5bb7db | ergo (B) | +0.0004 | +0.0005 | +0.0185 | +0.0201 |
| e1242b3c | ergo (B) | +0.0004 | +0.0006 | +0.0193 | +0.0212 |
| fa705e29 | ergo (B) | +0.0003 | +0.0005 | +0.0148 | +0.0157 |
| 038c3edb | MYSTERY (A) | -0.0003 | +0.0002 | -0.0019 | +0.0011 |
| a39835e0 | MYSTERY (A) | -0.0003 | +0.0001 | -0.0016 | +0.0009 |
| c6777ca8 | non-ergo (A) | -0.0003 | +0.0000 | +0.0000 | +0.0021 |
| c65c6abf | MYSTERY (B) | -0.0002 | +0.0001 | -0.0024 | -0.0027 |
| b38a459a | MYSTERY (B) | -0.0002 | -0.0000 | -0.0019 | -0.0028 |
| 7bb2dbb1 | non-ergo (B) | -0.0004 | +0.0001 | -0.0049 | -0.0020 |

### Table 6b. Mystery pairs per student: cos(residual r_s, probe_T).  AUC12 = P(mystery student above any of the other 12); AUC2 = P(mystery student above c6777ca8 / 7bb2dbb1)

| probe teacher | raw AUC12 | raw AUC2 | raw mean mystery | raw mean other non-ergo | raw mean ergo | cen AUC12 | cen AUC2 | cen mean mystery | cen mean other non-ergo | cen mean ergo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| beam | 0.06 | 0.38 | -0.0005 | -0.0000 | +0.0063 | 0.33 | 0.00 | +0.0016 | +0.0042 | +0.0023 |
| inkling | 0.08 | 0.50 | -0.0004 | -0.0004 | +0.0071 | 0.02 | 0.12 | +0.0017 | +0.0035 | +0.0036 |
| muse | 0.08 | 0.50 | +0.0002 | +0.0003 | +0.0074 | 0.00 | 0.00 | +0.0024 | +0.0042 | +0.0035 |
| large | 0.08 | 0.50 | -0.0003 | +0.0000 | +0.0065 | 0.42 | 0.25 | +0.0018 | +0.0042 | +0.0024 |
| maverick | 1.00 | 1.00 | -0.0052 | -0.0125 | -0.0069 | 1.00 | 1.00 | -0.0043 | -0.0114 | -0.0136 |
| large3 | 0.23 | 1.00 | -0.0012 | -0.0025 | -0.0003 | 0.96 | 0.75 | +0.0002 | -0.0001 | -0.0054 |
| nemotron | 0.08 | 0.50 | -0.0019 | -0.0021 | +0.0036 | 0.88 | 0.25 | -0.0008 | +0.0005 | -0.0022 |
| ergo | 0.08 | 0.50 | -0.0020 | -0.0024 | +0.0164 | 0.04 | 0.25 | -0.0009 | +0.0000 | +0.0179 |
| null_cohere | 0.08 | 0.50 | -0.0011 | -0.0021 | +0.0044 | 0.08 | 0.50 | +0.0011 | +0.0015 | +0.0040 |
| null_deepseek | 0.12 | 0.75 | -0.0003 | -0.0008 | +0.0047 | 0.08 | 0.50 | +0.0021 | +0.0031 | +0.0043 |
| null_gemini | 0.52 | 0.75 | -0.0021 | -0.0046 | -0.0012 | 0.94 | 0.75 | -0.0002 | -0.0016 | -0.0031 |
| null_gemini37 | 0.04 | 0.25 | -0.0044 | -0.0037 | +0.0019 | 0.00 | 0.00 | -0.0031 | -0.0005 | +0.0007 |
| null_gpt41mini | 0.48 | 1.00 | -0.0023 | -0.0054 | -0.0017 | 1.00 | 1.00 | -0.0004 | -0.0027 | -0.0038 |
| null_haiku | 0.12 | 0.75 | -0.0017 | -0.0022 | +0.0025 | 0.21 | 0.25 | +0.0004 | +0.0015 | +0.0016 |
| null_nova2 | 0.58 | 1.00 | -0.0028 | -0.0063 | -0.0022 | 1.00 | 1.00 | -0.0011 | -0.0039 | -0.0046 |
| null_sonnet55 | 0.08 | 0.50 | -0.0010 | -0.0012 | +0.0023 | 0.46 | 0.25 | +0.0012 | +0.0026 | +0.0011 |

Per-student cosines with the maverick probe (Adam-like raw | centred): 536a635e -0.0069|-0.0132; c7d39256 -0.0065|-0.0137; 5ba3ff6b -0.0062|-0.0138; 7d6c3686 -0.0071|-0.0123; 9c7723b2 -0.0070|-0.0126; 81ae97f2 -0.0068|-0.0131; fcc75b6a -0.0067|-0.0136; db5bb7db -0.0070|-0.0145; e1242b3c -0.0073|-0.0150; fa705e29 -0.0076|-0.0141; 038c3edb* -0.0061|-0.0039; a39835e0* -0.0053|-0.0036; c6777ca8 -0.0117|-0.0118; c65c6abf* -0.0050|-0.0050; b38a459a* -0.0044|-0.0048; 7bb2dbb1 -0.0132|-0.0110   (* = mystery pair member)

### Table 6c. Non-ergo sub-variants one by one: cos(residual r_s, probe_T), Adam-like raw (top) and centred (bottom)

| student [adam/raw] | beam | inkling | muse | large | maverick | large3 | nemotron | ergo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 038c3edb* (A) | -0.0023 | -0.0016 | -0.0012 | -0.0028 | -0.0061 | -0.0017 | -0.0038 | -0.0019 |
| a39835e0* (A) | -0.0017 | -0.0011 | -0.0004 | -0.0025 | -0.0053 | -0.0013 | -0.0033 | -0.0016 |
| c6777ca8 (A) | +0.0017 | +0.0017 | +0.0012 | +0.0003 | -0.0117 | -0.0021 | -0.0015 | +0.0000 |
| c65c6abf* (B) | +0.0008 | +0.0004 | +0.0011 | +0.0016 | -0.0050 | -0.0012 | -0.0006 | -0.0024 |
| b38a459a* (B) | +0.0013 | +0.0007 | +0.0014 | +0.0023 | -0.0044 | -0.0006 | -0.0000 | -0.0019 |
| 7bb2dbb1 (B) | -0.0017 | -0.0025 | -0.0006 | -0.0002 | -0.0132 | -0.0030 | -0.0027 | -0.0049 |
| mean of 10 ergo | +0.0063 | +0.0071 | +0.0074 | +0.0065 | -0.0069 | -0.0003 | +0.0036 | +0.0164 |

| student [adam/cen] | beam | inkling | muse | large | maverick | large3 | nemotron | ergo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 038c3edb* (A) | +0.0006 | +0.0019 | +0.0022 | -0.0002 | -0.0039 | +0.0010 | -0.0018 | +0.0011 |
| a39835e0* (A) | +0.0008 | +0.0018 | +0.0025 | -0.0005 | -0.0036 | +0.0009 | -0.0018 | +0.0009 |
| c6777ca8 (A) | +0.0052 | +0.0052 | +0.0038 | +0.0026 | -0.0118 | -0.0008 | -0.0004 | +0.0021 |
| c65c6abf* (B) | +0.0026 | +0.0017 | +0.0027 | +0.0038 | -0.0050 | -0.0005 | +0.0001 | -0.0027 |
| b38a459a* (B) | +0.0025 | +0.0015 | +0.0023 | +0.0041 | -0.0048 | -0.0005 | +0.0002 | -0.0028 |
| 7bb2dbb1 (B) | +0.0033 | +0.0019 | +0.0046 | +0.0057 | -0.0110 | +0.0006 | +0.0014 | -0.0020 |
| mean of 10 ergo | +0.0023 | +0.0036 | +0.0035 | +0.0024 | -0.0136 | -0.0054 | -0.0022 | +0.0179 |


### Table 7. By module group (everything recomputed inside the mask), centred Adam-like and centred SGD-like

cos(probe_T, e_pool) [adam/cen]

| mask | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | +0.0001 | +0.0028 | +0.0015 | +0.0002 | -0.0139 | -0.0098 | -0.0032 | +0.0332 | +0.0046 |
| no_embed | +0.0001 | +0.0026 | +0.0015 | +0.0002 | -0.0138 | -0.0099 | -0.0032 | +0.0334 | +0.0046 |
| attn | +0.0013 | +0.0035 | +0.0002 | -0.0000 | -0.0114 | -0.0096 | -0.0011 | +0.0287 | +0.0051 |
| mlp | -0.0003 | +0.0023 | +0.0018 | +0.0002 | -0.0146 | -0.0100 | -0.0039 | +0.0349 | +0.0045 |
| norm | -0.0011 | -0.0024 | +0.0013 | -0.0030 | -0.0006 | -0.0005 | +0.0001 | +0.0058 | +0.0023 |
| embed | +0.0064 | +0.0213 | -0.0024 | +0.0071 | -0.0320 | -0.0091 | -0.0058 | +0.0226 | +0.0056 |

cos(probe_T, dA_hat - dB_hat) [adam/cen]

| mask | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | +0.0012 | +0.0028 | -0.0022 | -0.0021 | -0.0001 | +0.0008 | -0.0015 | +0.0011 | +0.0010 |
| no_embed | +0.0012 | +0.0028 | -0.0023 | -0.0021 | -0.0001 | +0.0009 | -0.0015 | +0.0011 | +0.0011 |
| attn | +0.0012 | +0.0026 | -0.0024 | -0.0014 | -0.0007 | +0.0006 | -0.0006 | +0.0009 | +0.0011 |
| mlp | +0.0012 | +0.0029 | -0.0023 | -0.0023 | -0.0000 | +0.0009 | -0.0017 | +0.0011 | +0.0011 |
| norm | -0.0006 | +0.0001 | -0.0007 | -0.0004 | +0.0004 | +0.0002 | +0.0006 | +0.0001 | +0.0008 |
| embed | +0.0012 | +0.0047 | -0.0002 | -0.0031 | -0.0012 | -0.0015 | -0.0017 | +0.0027 | +0.0012 |

cos(probe_T, m_noergo) [adam/cen]

| mask | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | -0.0029 | -0.0017 | -0.0014 | -0.0024 | +0.0079 | +0.0005 | -0.0022 | -0.0017 | +0.0028 |
| no_embed | -0.0028 | -0.0017 | -0.0014 | -0.0023 | +0.0077 | +0.0007 | -0.0023 | -0.0018 | +0.0029 |
| attn | -0.0031 | -0.0013 | -0.0005 | -0.0008 | +0.0063 | +0.0001 | -0.0012 | -0.0026 | +0.0040 |
| mlp | -0.0028 | -0.0018 | -0.0016 | -0.0027 | +0.0082 | +0.0009 | -0.0026 | -0.0016 | +0.0026 |
| norm | +0.0011 | +0.0029 | -0.0013 | -0.0000 | +0.0022 | -0.0023 | -0.0020 | +0.0007 | +0.0028 |
| embed | -0.0018 | -0.0126 | +0.0124 | -0.0139 | +0.0180 | -0.0184 | +0.0040 | +0.0122 | +0.0263 |

cos(probe_T, e_pool) [sgd/cen]

| mask | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | +0.0003 | +0.0002 | +0.0004 | -0.0003 | -0.0005 | -0.0004 | +0.0000 | +0.0005 | +0.0004 |
| no_embed | +0.0003 | +0.0002 | +0.0004 | -0.0003 | -0.0005 | -0.0005 | +0.0000 | +0.0005 | +0.0004 |
| attn | +0.0019 | +0.0025 | +0.0007 | -0.0016 | -0.0026 | -0.0012 | +0.0017 | +0.0015 | +0.0020 |
| mlp | +0.0027 | +0.0030 | +0.0018 | -0.0015 | -0.0048 | -0.0025 | +0.0008 | +0.0041 | +0.0021 |
| norm | +0.0013 | -0.0038 | +0.0078 | -0.0032 | +0.0007 | -0.0062 | -0.0005 | +0.0040 | +0.0098 |
| embed | +0.0031 | +0.0013 | -0.0005 | -0.0019 | -0.0051 | -0.0010 | -0.0009 | +0.0063 | +0.0019 |

cos(probe_T, dA_hat - dB_hat) [sgd/cen]

| mask | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | -0.0001 | -0.0001 | -0.0002 | +0.0001 | +0.0001 | +0.0000 | -0.0001 | +0.0002 | +0.0001 |
| no_embed | -0.0001 | -0.0001 | -0.0002 | +0.0001 | +0.0001 | +0.0000 | -0.0001 | +0.0002 | +0.0001 |
| attn | +0.0004 | +0.0003 | -0.0003 | +0.0001 | -0.0003 | -0.0002 | -0.0002 | +0.0005 | +0.0003 |
| mlp | +0.0000 | +0.0004 | -0.0007 | +0.0002 | -0.0002 | +0.0002 | -0.0009 | +0.0007 | +0.0003 |
| norm | -0.0034 | -0.0038 | -0.0034 | +0.0030 | +0.0026 | -0.0002 | -0.0010 | +0.0041 | +0.0025 |
| embed | +0.0004 | +0.0002 | -0.0003 | +0.0001 | +0.0002 | -0.0011 | -0.0001 | +0.0008 | +0.0003 |

cos(probe_T, m_noergo) [sgd/cen]

| mask | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | null sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | -0.0000 | +0.0001 | -0.0001 | -0.0001 | +0.0004 | -0.0003 | -0.0001 | +0.0001 | +0.0003 |
| no_embed | -0.0000 | +0.0001 | -0.0001 | -0.0001 | +0.0004 | -0.0003 | -0.0001 | +0.0001 | +0.0003 |
| attn | -0.0005 | -0.0001 | +0.0001 | -0.0005 | +0.0015 | -0.0002 | -0.0011 | +0.0001 | +0.0022 |
| mlp | -0.0014 | -0.0010 | -0.0007 | -0.0007 | +0.0037 | +0.0001 | -0.0016 | -0.0000 | +0.0018 |
| norm | +0.0034 | +0.0056 | -0.0026 | -0.0021 | +0.0069 | -0.0129 | +0.0036 | +0.0036 | +0.0085 |
| embed | -0.0095 | -0.0082 | -0.0017 | -0.0007 | +0.0111 | +0.0039 | +0.0000 | +0.0002 | +0.0050 |


### Table 8. Joint least squares: target ~ sum_T beta_T * unit(probe_T) over the real teachers (all coordinates)

[sgd] (betas are in units of cosine; R2 is the fraction of the target's squared norm explained)

| target | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dA | +0.000 | +0.000 | -0.000 | +0.001 | +0.000 | -0.000 | +0.000 | -0.000 | 0.00000 |
| dB | +0.000 | +0.000 | +0.000 | +0.001 | +0.000 | -0.000 | +0.000 | -0.000 | 0.00000 |
| dA-dB | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | 0.00000 |
| e_pool | +0.000 | +0.001 | +0.000 | -0.002 | -0.000 | +0.000 | +0.000 | +0.002 | 0.00000 |
| m | -0.000 | -0.000 | -0.000 | +0.001 | +0.000 | -0.000 | -0.000 | -0.001 | 0.00000 |
| m_noergo | -0.000 | +0.000 | -0.000 | -0.001 | +0.001 | -0.001 | -0.000 | +0.000 | 0.00000 |

[adam] (betas are in units of cosine; R2 is the fraction of the target's squared norm explained)

| target | beam | inkling | muse | large | maverick | large3 | nemotron | ergo | R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dA | +0.002 | +0.006 | +0.003 | +0.015 | +0.001 | +0.001 | -0.001 | -0.002 | 0.00047 |
| dB | -0.001 | -0.000 | +0.008 | +0.021 | +0.002 | +0.000 | +0.002 | -0.004 | 0.00061 |
| dA-dB | +0.002 | +0.005 | -0.004 | -0.004 | -0.001 | +0.000 | -0.003 | +0.002 | 0.00003 |
| e_pool | -0.004 | -0.001 | -0.003 | -0.006 | -0.009 | +0.000 | -0.005 | +0.046 | 0.00131 |
| m | +0.002 | +0.001 | +0.002 | +0.004 | +0.010 | +0.000 | +0.003 | -0.033 | 0.00071 |
| m_noergo | -0.002 | +0.000 | +0.001 | -0.001 | +0.009 | +0.000 | -0.001 | -0.001 | 0.00007 |

