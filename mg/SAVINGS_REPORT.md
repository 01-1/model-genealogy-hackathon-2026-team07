# Relearning savings probe: report

Written 2026-12-06 00:47 UTC. Scripts: `mg/savings.py` (trainer and evaluator), `mg/sav_run2.py` (memory-aware scheduler), `mg/sav_eval.py`, `mg/sav_extra.py`, `mg/sav_mav.py` (analysis). Data: `data/savings/<hash>.json` (per-item loss at every checkpoint), `data/savings/scores.json` (`{variant: {student: {teacher: score}}}`, step 100, higher = more teacher-like).

## Verdict

1. **Savings is mostly a re-expression of the starting loss.** Across sources within a model, raw savings correlates with loss-before at r = 0.85 to 0.97 (trace view). For the opposite-recipe pair, the savings difference is predicted by the loss-before difference at r = 0.97, and the residual for the four true trace teachers is at most 0.008 nats.
2. **It does help when no reference is available.** Within a student, with no reference model, standardised savings ranks the true teachers better than standardised loss-before: mean within-student AUC 0.84 against 0.68 over 8 labelled Gemma-12B students (higher in 7, equal in 1, lower in 0). The reason is plausible: the difference removes each teacher's irreducible text entropy, which contaminates raw loss.
3. **With a reference it adds nothing.** Once either statistic is referenced to Qwen or to the family control, they are equal: pooled AUC for savings and loss-before is 0.85 and 0.85 (Qwen), 0.87 and 0.86 (control). Per-teacher with-versus-without tests give the same AUCs for savings and loss-before.
4. **Maverick saturates.** In all 4 labelled students with maverick in the recipe, held-out maverick loss barely moves after fine-tuning (savings -0.01 to +0.12), 0.14 to 0.16 nats less than large3 at the same starting loss. In the 4 labelled Gemma students without maverick and in the 3 undistilled models the gap is -0.04 to +0.12. No trace teacher shows this saturation.
5. **Qwen is a poor learnability control for the nulls.** After subtracting Qwen, null_deepseek is the top-scoring trace source in the three Gemma students I inspected (378bfb1c, d0f25bd6, 3ebcc2a7: +1.6 to +1.7 z). Beam, inkling and deepseek move together in every comparison, which reads as a shared style family and not as attribution.

Bottom line: not a new signal for the main track. For the isolation track, reference-free savings is a usable substitute for referenced likelihood (about the same AUC with no second model), and the maverick saturation check is the one result that is clean and self-calibrated.

## Method (Design A)

- One LoRA per model: rank 16, alpha 32, on every linear projection inside the decoder layers (attention q/k/v/o and MLP gate/up/down; 328 adapters on gemma4-M, 196 on Qwen), fp32 adapters on the frozen bf16 model. AdamW, lr 1e-4, 10 warm-up steps, batch 4, gradient clip 1.0.
- Training text: equal mix of the 8 teachers (`stylo/teacher_out2`, identity skipped) and 6 null teachers (even prompt indices), one example of each source per round, balanced over capabilities. The example sequence is seeded and identical for every model. Trace teachers train as native thinking plus answer; response-only teachers as empty thinking plus answer.
- Held-out text: odd prompt indices of the 240 evaluation prompts, 16 per capability, 64 items per source and view, first 384 tokens. Trace view = loss on the reasoning inside the thinking channel; response view = loss on the response after an empty thinking channel. 1362 items per checkpoint.
- Savings(s, T) = loss at step 0 minus loss at step k, averaged over items. Checkpoints 0/50/100; the first four runs also have step 200. All cross-model tables below use step 100.
- Scores: `sav` = minus the z-score of savings across the sources of one model and view; `before` = the same for loss at step 0; `Iso` subtracts Qwen's z-score, `Main` the family control's; `iresSelf` = item-level residual of savings from a quadratic fit on loss-before over the null-teacher items of the same model, as a t-statistic per teacher. `comb` uses the trace view for trace teachers and the response view for maverick and large3.

## What ran

| model | family | steps | note |
|---|---|---|---|
| Qwen2.5-7B-Instruct | reference | 200 | |
| 378bfb1c, d0f25bd6 | gemma4-M public | 200 | opposite recipes, keys |
| 1332faaf | gemma4-M control | 100 | stopped by me after the step-100 checkpoint to free the card |
| de732cc1 | apertus control | 200 | |
| 3ebcc2a7, 536a635e, 7bb2dbb1, c6777ca8, fcc75b6a, 9870ba1a | gemma4-M private | 100 | weight-derived labels |
| 62760775, 7bfc4833, 9bce30de, f4d6b90b | apertus private | 100 | unlabeled recipes |

Not run: gptoss (5ea7dcfd, 397bf05a, 9e85d3ec, d1372712): no card had 50 GB free at any point; the one attempt (5ea7dcfd, at 00:38) ran out of memory at load. Remaining 12 Gemma-12B privates, gemma4-L and Design B: no time. The GPUs were saturated throughout; 17 launches failed, the ones I read all out-of-memory after another job took the card during loading. Runs after the first three used gradient checkpointing when the card had under 39.5 GB free (same arithmetic, roughly twice as slow under tonight's contention).

## Public pair against keys

Teacher level, 378bfb1c and d0f25bd6 pooled (6 positives, 10 negatives):

| variant | step | pooled AUC | within-student AUC | top-3 hits |
|---|---|---|---|---|
| loss before | n/a | 0.68 | 0.67 | 3/6 |
| savings | 200 | 0.82 | 0.80 | 4/6 |
| savings, item residual on nulls | 200 | 0.88 | 0.90 | 4/6 |
| loss before minus Qwen | n/a | 0.87 | 0.80 | 4/6 |
| savings minus Qwen | 200 | 0.87 | 0.80 | 4/6 |
| loss before minus control | n/a | 0.87 | 0.80 | 4/6 |
| savings minus control | 100 | 0.93 | 0.87 | 4/6 |

Per-capability cells (10 positive, 54 negative), step 100: loss before 0.65 pooled, savings 0.72, loss before minus Qwen 0.78, savings minus Qwen 0.77, loss before minus control 0.74, savings minus control 0.74, item residual 0.60.

Pair difference, 378bfb1c minus d0f25bd6, trace view, step 200 (378 has beam and inkling; d0f has large and muse):

| source | large | beam | inkling | muse | ergo | nemotron | N:deepseek | N:cohere | N:gemini37 |
|---|---|---|---|---|---|---|---|---|---|
| loss-before difference | +0.082 | -0.101 | -0.245 | +0.119 | -0.100 | -0.004 | -0.062 | +0.050 | -0.109 |
| savings difference | +0.020 | -0.077 | -0.146 | +0.045 | -0.048 | -0.028 | -0.058 | +0.007 | -0.117 |
| residual after regression | -0.001 | -0.001 | +0.008 | +0.004 | +0.028 | -0.003 | -0.003 | +0.003 | -0.036 |

The signs are right for all four teachers, and the slope is 0.53: about half of the initial loss advantage is erased by 200 steps on 57 examples per source. The residual carries nothing.

Against the control, both students are 0.5 to 1.5 nats better than undistilled Gemma on every source including the nulls (378 trace: deepseek -1.46, beam -1.27, inkling -1.53). The control difference is dominated by a generic gain from distillation.

## Labelled Gemma-12B students (8: two public, six private)

Teacher-level AUC, 22 positive and 42 negative cells, step 100:

| variant | pooled | within-student | top-3 hits |
|---|---|---|---|
| loss before | 0.68 | 0.68 | 11/22 |
| savings | 0.82 | 0.84 | 16/22 |
| savings, item residual on nulls | 0.81 | 0.85 | 15/22 |
| loss before minus Qwen | 0.85 | 0.80 | 15/22 |
| savings minus Qwen | 0.85 | 0.82 | 15/22 |
| loss before minus control | 0.86 | 0.81 | 15/22 |
| savings minus control | 0.87 | 0.81 | 15/22 |

Within-student AUC per student:

| student | recipe (labels) | loss before | savings | item residual | before - Qwen | savings - Qwen | before - control | savings - control |
|---|---|---|---|---|---|---|---|---|
| 378bfb1c | beam, inkling, maverick | 0.60 | 0.80 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 |
| 9870ba1a | beam, inkling, maverick | 0.60 | 1.00 | 0.87 | 1.00 | 1.00 | 1.00 | 1.00 |
| 536a635e | beam, inkling, ergo | 0.67 | 0.93 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 |
| c6777ca8 | beam, inkling | 0.92 | 1.00 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| d0f25bd6 | large, muse, maverick | 0.73 | 0.80 | 0.87 | 0.60 | 0.73 | 0.60 | 0.73 |
| 3ebcc2a7 | large, muse, maverick | 0.73 | 0.73 | 0.87 | 0.53 | 0.60 | 0.60 | 0.47 |
| 7bb2dbb1 | large, muse | 0.67 | 0.75 | 0.83 | 0.67 | 0.67 | 0.67 | 0.67 |
| fcc75b6a | large, muse, ergo | 0.53 | 0.73 | 0.73 | 0.60 | 0.60 | 0.60 | 0.60 |
| mean | | 0.68 | 0.84 | 0.85 | 0.80 | 0.82 | 0.81 | 0.81 |

The referenced variants are perfect on the beam + inkling cluster and near chance on the muse + large cluster: any distilled Gemma looks beam/inkling-like relative to a reference, which helps one cluster and hurts the other. The reference-free savings variants are more even (0.73 to 0.87 on the muse + large cluster).

Does savings add to loss-before? Pooled cells, standardised within student: trace view (48 cells) r(label, before) = -0.26, r(label, savings) = -0.46, partial r(label, savings | before) = -0.44; response view (64 cells) -0.11, -0.41, partial -0.51. The cells are not independent (two recipe clusters), so no p-value is attached. The response-view partial is largely maverick.

Per teacher, students with against without (score mean with | without | AUC | Mann-Whitney p):

| variant | beam | inkling | muse | large | ergo | maverick |
|---|---|---|---|---|---|---|
| savings | +0.51, +0.42, 0.75, p=0.34 | +0.70, +0.18, 1.00, p=0.029 | +0.00, -0.35, 1.00, p=0.029 | +0.77, +0.47, 0.81, p=0.20 | +1.04, -0.19, 1.00, p=0.071 | +2.23, -1.55, 1.00, p=0.029 |
| loss before | +0.69, +0.57, 0.81, p=0.20 | +0.42, -0.02, 1.00, p=0.029 | -0.14, -0.45, 1.00, p=0.029 | +0.96, +0.73, 0.88, p=0.11 | +0.15, -0.84, 1.00, p=0.071 | +1.38, -1.06, 1.00, p=0.029 |
| item residual | 0.69, p=0.49 | 0.81, p=0.20 | 0.62, p=0.69 | 0.75, p=0.34 | 1.00, p=0.071 | 1.00, p=0.029 |

Beam and inkling share a label here, as do muse and large, so these are two cluster contrasts plus ergo (2 against 6) and maverick (4 against 4). p = 0.029 is the minimum possible at 4 against 4. Savings and loss-before separate equally well; the item residual is worse for the trace teachers because it carries fixed per-teacher offsets (ergo and muse score high in every model, including Qwen and the controls).

## Maverick saturation (response view, step 100)

| model | maverick in recipe | loss before, maverick | loss before, large3 | savings, maverick | savings, large3 | savings gap (se) |
|---|---|---|---|---|---|---|
| 378bfb1c | yes | 0.664 | 0.715 | -0.006 | +0.148 | -0.154 (0.038) |
| d0f25bd6 | yes | 0.672 | 0.710 | +0.008 | +0.157 | -0.149 (0.034) |
| 9870ba1a | yes | 0.726 | 0.787 | +0.053 | +0.216 | -0.162 (0.062) |
| 3ebcc2a7 | yes | 0.798 | 0.820 | +0.119 | +0.254 | -0.135 (0.061) |
| 536a635e | no | 1.302 | 1.166 | +0.529 | +0.566 | -0.037 (0.099) |
| fcc75b6a | no | 1.069 | 0.930 | +0.307 | +0.342 | -0.035 (0.057) |
| c6777ca8 | no | 1.003 | 0.834 | +0.246 | +0.255 | -0.008 (0.041) |
| 7bb2dbb1 | no | 1.071 | 0.756 | +0.312 | +0.190 | +0.122 (0.041) |
| 1332faaf (Gemma control) | no | 1.391 | 1.238 | +0.620 | +0.643 | -0.023 (0.056) |
| Qwen2.5-7B | no | 1.117 | 1.125 | +0.398 | +0.421 | -0.023 (0.125) |
| de732cc1 (apertus control) | no | 1.075 | 0.968 | +0.379 | +0.345 | +0.035 (0.108) |
| apertus 62760775, 7bfc4833, 9bce30de, f4d6b90b | unknown | 1.12 to 1.20 | 0.94 to 0.99 | +0.42 to +0.49 | +0.31 to +0.36 | +0.11 to +0.13 |

The gap is -0.135 to -0.162 in the four maverick students and -0.037 to +0.122 everywhere else. In 378bfb1c the curve is flat at every checkpoint (-0.049, -0.006, -0.002 at steps 50, 100, 200) while large3 keeps rising (0.121, 0.148, 0.171). In both public students the effect appears in all four capabilities, although the key lists maverick for IF only.

Caveats: 4 against 4 labelled students from two weight clusters, so about two independent recipes per side. The starting loss on maverick also separates the same students (0.66 to 0.80 against 1.00 to 1.30), so within the Gemma family loss-before already detects maverick. What savings adds is self-calibration: the three undistilled models from three families all give a gap near zero, whereas the loss-before gap between maverick and large3 varies by reference (-0.008 on Qwen, +0.153 on the Gemma control). None of the four apertus students shows saturation on maverick.

## Learning curves (mean raw savings at steps 50 / 100 / 200)

| model | view | group | 50 | 100 | 200 |
|---|---|---|---|---|---|
| 378bfb1c | trace | key teachers | 0.143 | 0.171 | 0.177 |
| 378bfb1c | trace | other teachers | 0.202 | 0.241 | 0.279 |
| 378bfb1c | trace | nulls | 0.318 | 0.387 | 0.443 |
| d0f25bd6 | trace | key teachers | 0.187 | 0.211 | 0.243 |
| d0f25bd6 | trace | other teachers | 0.249 | 0.277 | 0.305 |
| d0f25bd6 | trace | nulls | 0.367 | 0.441 | 0.499 |
| Qwen2.5-7B | trace | teachers | 1.109 | 1.205 | 1.299 |
| Qwen2.5-7B | trace | nulls | 1.287 | 1.462 | 1.597 |
| Gemma control | trace | teachers | 0.852 | 0.935 | n/a |

Most of the drop happens by step 50, and the ranking of sources is stable from step 50, so 100 steps is enough. The null mean is inflated by null_gemini37, whose traces start at 2.4 to 2.9 nats on Gemma.

## Unlabeled recipes

Apertus 62760775, 7bfc4833, 9bce30de and f4d6b90b give nearly identical profiles (z-scores within about 0.1 on the variants below), so they look like one recipe or four light ones. Step 100, combined view, top of each ranking:

| variant | ranking (z) |
|---|---|
| savings, no reference | large3 +1.3, large +0.9 to +1.0, then nemotron, ergo, maverick, muse, inkling, beam all +0.2 to +0.4 |
| savings minus Qwen | inkling +1.1 to +1.2, beam +0.75, rest within ±0.2, maverick and nemotron -1.0 |
| savings minus apertus control | large3 +0.6 to +0.7, inkling +0.6, beam +0.5, large +0.2 to +0.3, muse -0.5, nemotron -0.7 |
| loss before minus apertus control | large3 +0.5 to +0.6, inkling +0.3 to +0.4, beam +0.3, large +0.2 |

Raw trace losses against the apertus control (62760775): large 0.81 against 1.12, beam 1.16 against 1.55, inkling 1.52 against 1.97, null_deepseek 1.37 against 1.95; muse, nemotron and null_cohere unchanged. The beam/inkling movement comes with an equal movement on a null, so I would not read beam or inkling from this. Large moves by a similar amount. Large3's high z-score is not a raw effect (response loss 0.99 against 0.97 in the control, savings 0.36 against 0.35). I would not name a teacher for these four from this probe. The gptoss unlabeled students were not run.

## Limits

- Six private students carry weight-derived labels, not keys; nemotron and large3 are assumed absent from all of them.
- The apertus runs use a plain format (reasoning, blank line, response) because I did not check whether Apertus has a native thinking channel.
- The trace-view null fit rests on 3 null teachers, one of which (null_gemini37) is an outlier in starting loss; the response-view fit has 6.
- The null teachers train on 97 to 120 examples each from the same 240-prompt pool as evaluation (even against odd indices), the real teachers on 800 from a separate pool.
- Each run is a single seed.

## Isolation yardstick (added 00:48 UTC)

`mg/iso_build.py --refs qwen25_7b,phi4 --gate data/iso_unmix_nz.json --lik <file> --dry`, savings substituted for the likelihood feature:

| file | feature | students covered | public leave-one-out | baseline |
|---|---|---|---|---|
| `data/savings/iso_lik.json` | savings, no reference | 14 (public: 378bfb1c, d0f25bd6, control 1332faaf) | 65.5 | 67.4 |
| `data/savings/iso_lik_qwen.json` | savings minus Qwen | same | 65.2 | 67.4 |

These are not like-for-like: only two public distilled students are covered and every other public student falls back to a flat row, so the drop mostly measures lost coverage. The added-feature variant (fifth logistic weight) was not run.
