# Likelihood on teacher-idiosyncratic tokens

Status 00:30 UTC, 6 Dec. Scripts `mg/idio_{dump,run,eval,inspect}.py`, outputs `data/idio/` (`scores.json`, `eval_final.txt`, `iso_lik.json`, `dump/*.npz`).

## Verdict

**Mostly a null. The hypothesis' premise is wrong, and one narrow variant gives a small, unproven gain.**

1. **The generic shift does not live in common tokens.** It is about 1.5x larger per word on idiosyncratic positions than on the rest (-2.1 vs -1.4 nats/word). Null DeepSeek's idiosyncratic words are the most "liked" text of all (-3.4 to -4.6).
2. **Teacher-specific signal is concentrated on idiosyncratic positions too**, by about 2.5x (-0.46 to -0.50 vs -0.19 nats/word). The specific:generic ratio therefore improves only from 0.15 to about 0.23. The generic part is still 4x the teacher part.
3. **Under the public reference, plain idiosyncratic-position scores do not beat the full-trace mean and do not remove the generic effect.** Beam/Inkling still rank first for every Gemma-12B student that lacks them (0 of 9 cluster-B students get their own pair ahead), and DeepSeek still beats the true teacher in 74-100% of comparisons.
4. **Only the within-text contrast (unique words minus the rest of the same trace, student minus public reference) moves the within-student ranking**: 16/19 Gemma-12B students get their own teacher pair ahead (full trace: 10/19), public-key AUC 0.88-0.90 vs 0.79. It is unstable across cut-offs (top 10% and 25% stay at 10/19) and DeepSeek still wins.
5. **Dry run: 69.1 vs 67.4 baseline** with that contrast substituted for 4 public students. Selected among roughly 25 variants on 3 distilled public students, so treat +1.7 as a lead, not a result.
6. **Main track (family median reference): no gain.** Full trace is as good or better than every idiosyncratic variant.

## What was run

- Per-token loss with character offsets on the first 512 tokens of each trace, for Qwen2.5-7B, Phi-4 and 21 students. Dump check against existing scores: per-item token mean correlates r = 1.000 with `scores_ref` (mean abs diff 0.002-0.003).
- Tokens were mapped to whitespace-delimited words by character span (loss per character, summed per word), so every model is scored on identical positions. 193k words are covered by all models.
- Evidence = mean nats/word on the chosen positions, minus the same on the three trace nulls (DeepSeek, Cohere, Gemini-3.7), per capability. Lower = more teacher-like.

**Coverage is partial, and this limits every conclusion:**

| Item | Done | Missing |
|---|---|---|
| Prompts | 120 of 240 per teacher (i < 30 per capability) | second half |
| Text | 6 trace teachers + 3 trace nulls | maverick, large3 and response-only nulls |
| Gemma-12B | 19 of 21 labelled students + control | 9c7723b2, 5ca812ab |
| Public distilled | 378bfb1c, d0f25bd6, 5ea7dcfd | 397bf05a, fc7a68f0, d3b3835d |
| Other families | none | gemma4-L (no GPU ever had 76 GB free), Apertus, private gpt-oss |

So "do Beam/Inkling stop ranking first" could be tested on d0f25bd6 and the 9 cluster-B private students, not on d3b3835d or fc7a68f0.

## Position definitions (none uses a student or base model)

| Code | Definition |
|---|---|
| a | Lexical log-odds: word/bigram over-represented in T vs all other 8 sources pooled, fitted on other prompts (5 folds) |
| m | Stricter lexical: over-represented vs every other source pairwise, including DeepSeek |
| bq / bp | Reference surprisal: highest-loss words under Qwen / Phi-4 (scored against the other reference, to avoid selection bias) |
| c | Cross-teacher divergence: words (and bigrams) in T's trace that the other sources' traces for the same prompt lack |
| cbin | All words found in no other source's trace for that prompt (10.6% of positions) |
| rand | Random positions (control) |
| mink / t | Student-side: each model's own highest-loss words (Min-K%); most student-favoured word differences (top-token) |
| X-common | Within-text contrast: loss on X positions minus loss on the remaining positions of the same traces |

Number after the code = % of positions kept.

## Mechanism (Gemma-12B, weight-derived labels, teachers beam/inkling/muse/large)

Shift = student minus public reference, nats per word; negative = student likes the text more.

| Positions | Generic shift (non-teacher's text) | Teacher-specific extra | Specific : generic | Shift on null DeepSeek |
|---|---|---|---|---|
| Full trace | -1.46 | -0.22 | 0.15 | -2.20 |
| Lexical 10% (a10) | -2.34 | -0.38 | 0.16 | -4.59 |
| ... its complement | -1.37 | -0.20 | 0.15 | -1.94 |
| Pairwise lexical 10% (m10) | -2.22 | -0.47 | 0.21 | -4.38 |
| Cross-teacher 10% (c10) | -2.10 | -0.46 | 0.22 | -3.41 |
| ... its complement | -1.39 | -0.19 | 0.14 | -2.07 |
| All unique words (cbin) | -2.06 | -0.50 | 0.24 | -3.60 |
| Qwen-surprisal 10% (bq10) | -5.08 | -0.61 | 0.12 | -7.80 |
| Random 10% | -1.43 | -0.23 | 0.16 | -2.00 |

Against the family control instead of the public reference the picture is the same (full -1.24 / -0.22; cbin -1.69 / -0.50).

Why: each teacher's most distinctive tokens are the terse style itself. Beam: "need final", "need ensure", "let's parse."; Inkling: "need produce", "need avoid", "ok."; DeepSeek: "need answer.", "need maybe", "final concise.". Selecting distinctive tokens selects the shared style.

## Isolation-legal results (public reference)

Public = 3 distilled students, 21 student-teacher pairs. G12 = 19 labelled Gemma-12B students. "Own pair first" = the student's two true teachers have lower mean evidence than the other pair. "True > DS" = a true teacher looks more teacher-like than null DeepSeek.

| Variant | Public AUC | Public within-student AUC | G12 AUC beam | inkling | muse | large | G12 d' | Own pair first | True > DS (G12) |
|---|---|---|---|---|---|---|---|---|---|
| **Full trace** | 0.79 | 0.72 | 0.73 | 1.00 | 0.97 | 1.00 | 2.26 | 10/19 | 26% |
| a5 | 0.73 | 0.72 | 0.49 | 0.73 | 1.00 | 0.69 | 1.02 | 10/19 | 3% |
| a10 | 0.74 | 0.76 | 0.57 | 0.90 | 1.00 | 0.72 | 1.50 | 10/19 | 0% |
| a25 | 0.82 | 0.76 | 0.64 | 0.98 | 1.00 | 0.87 | 1.93 | 10/19 | 5% |
| m10 | 0.79 | 0.76 | 0.76 | 1.00 | 1.00 | 0.81 | 2.34 | 10/19 | 0% |
| m25 | 0.82 | 0.76 | 0.74 | 1.00 | 1.00 | 0.88 | 2.39 | 10/19 | 5% |
| bq10 | 0.74 | 0.68 | 0.73 | 0.90 | 1.00 | 0.83 | 1.73 | 10/19 | 0% |
| bp10 | 0.77 | 0.72 | 0.71 | 0.90 | 0.98 | 0.82 | 1.73 | 10/19 | 0% |
| c5 | 0.82 | 0.72 | 0.77 | 0.98 | 1.00 | 1.00 | 2.62 | 10/19 | 26% |
| c10 | 0.82 | 0.76 | 0.84 | 0.97 | 0.98 | 1.00 | 2.59 | 10/19 | 21% |
| c25 | 0.83 | 0.76 | 0.79 | 0.99 | 0.99 | 1.00 | 2.60 | 10/19 | 16% |
| cbin | 0.83 | 0.76 | 0.80 | 0.92 | 0.99 | 1.00 | 2.33 | 10/19 | 3% |
| rand10 | 0.78 | 0.72 | 0.67 | 0.94 | 0.97 | 1.00 | 2.12 | 10/19 | 29% |
| mink10 | 0.79 | 0.76 | 0.74 | 0.99 | 0.78 | 0.88 | 1.61 | 10/19 | 0% |
| t10 (most favoured) | 0.79 | 0.76 | 0.71 | 0.82 | 0.70 | 0.76 | 0.94 | 10/19 | 0% |
| thigh10 (least favoured) | 0.78 | 0.88 | 0.50 | 0.88 | 0.87 | 1.00 | 1.46 | 10/19 | 55% |
| **c5-common** | 0.90 | 0.89 | 0.69 | 0.91 | 1.00 | 1.00 | 2.59 | **16/19** | 37% |
| c10-common | 0.84 | 0.80 | 0.90 | 0.90 | 0.99 | 1.00 | 2.63 | 10/19 | 13% |
| c25-common | 0.81 | 0.76 | 0.82 | 0.94 | 1.00 | 1.00 | 2.68 | 10/19 | 3% |
| **cbin-common** | 0.88 | 0.93 | 0.76 | 0.80 | 1.00 | 0.97 | 2.01 | **16/19** | 0% |
| m10-common | 0.73 | 0.72 | 0.73 | 0.93 | 1.00 | 0.61 | 1.49 | 10/19 | 0% |

Reading:

- **Across students** (G12 AUC and d' do not depend on the reference, only on the null centring): cross-teacher-unique words are the only definition that helps, and mildly. Beam goes 0.73 (Mann-Whitney p = 0.086) to 0.84 (p = 0.011); d' 2.26 to 2.6. Lexical log-odds, reference surprisal, Min-K% and top-token are all worse than the full trace. With 10 vs 9 students the 0.73 vs 0.84 difference is not itself significant.
- **Within a student** (what the isolation track needs): 10/19 means "Beam+Inkling win for everyone"; every cluster-A student is right and every cluster-B student is wrong. No plain variant changes that. Public per-student order is the same story: d0f25bd6 (muse+large) ranks `inkling beam muse* large*` on the full trace and `beam inkling muse* large*` on c10.
- The two contrast variants that reach 16/19 keep all 10 cluster-A students and fix 6 of the 9 cluster-B students. They differ from the two that stay at 10/19 only in cut-off, so the effect sits on a threshold and is fragile.

## Other reference settings

| Variant | Setting | Public AUC | Public within-student | Own pair first (G12) | True > DS (G12) |
|---|---|---|---|---|---|
| Full | none (raw loss, null-centred) | 0.69 | 0.64 | 18/19 | 55% |
| a10 | none | 0.71 | 0.63 | 19/19 | 63% |
| c10 | none | 0.66 | 0.64 | 18/19 | 50% |
| cbin | none | 0.68 | 0.60 | 18/19 | 42% |
| Full | family median | 0.81 | 0.83 | 18/19 | 92% |
| a10 | family median | 0.88 | 0.79 | 16/19 | 76% |
| c10 | family median | 0.76 | 0.71 | 18/19 | 79% |
| cbin | family median | 0.81 | 0.75 | 18/19 | 79% |
| Full | family control | 0.73 | 0.67 | 10/19 | 26% |

- **Main track:** with the family median the full trace is already at 18/19 and 92%; idiosyncratic variants are equal or worse. No reason to switch.
- **Side observation:** with no reference model at all, raw null-centred loss gets the Gemma-12B pair right in 18/19, while subtracting Qwen/Phi-4 drops it to 10/19. The public reference itself injects much of the Beam/Inkling bias, because it finds terse text far harder than any distilled student does. Raw loss is still poor on the public keys (0.69), since nemotron and large have low loss for everyone; this is a pair-vs-pair comparison among four teachers only.
- The undistilled family control does not remove the generic effect (10/19), consistent with what you already knew.

## Dry run (public leave-one-out)

My scores cover trace teachers for 21 students only, so I used a copy, `mg/iso_build_idio.py`, whose single change is that `--lik` overrides only the cells present in the file and keeps the pipeline's own likelihood evidence elsewhere. Stock `iso_build.py --lik` would blank maverick/large3 and all uncovered students. Command: `python3 mg/iso_build_idio.py --refs qwen25_7b,phi4 --gate data/iso_unmix_nz.json --lik data/idio/iso_lik.json --dry`.

| Likelihood feature for the 4 covered public students | Public score | Lik-only AUC (all / trace teachers) | d0f25bd6 | 5ea7dcfd | 378bfb1c |
|---|---|---|---|---|---|
| Baseline (no `--lik`) | 67.42 | 0.744 / 0.770 | 56.8 | 56.0 | 68.3 |
| Full trace, my pipeline | 67.00 | 0.732 / 0.731 | 51.3 | 57.3 | 66.5 |
| c10 | 67.93 | 0.736 / 0.733 | 55.2 | 60.3 | 69.0 |
| c5-common | 68.23 | 0.729 / 0.733 | 61.9 | 60.3 | 67.5 |
| **cbin-common** (`iso_lik.json`) | **69.13** | 0.762 / 0.783 | 66.4 | 63.6 | 69.4 |

`data/idio/iso_lik.json` holds cbin-common under the public reference, `{"unmix": {student: {teacher: score}}}`, higher = more teacher-like, 6 trace teachers, 21 students.

Caveats on the 69.1: three distilled students carry the whole gain; the variant was picked after seeing public keys; uncovered students also move by several points purely from the leave-one-out refit (d3b3835d goes from 74.6 to 81-82 in every row, including the full-trace control), so only about +2 over my own full-trace control is attributable to the position choice.

## If someone continues

1. Finish the dumps (second half of prompts, 397bf05a, gemma4-L, response-only teachers) before trusting the contrast: `rm data/idio/STOP; python3 mg/idio_run.py trace 0 pubG,public,gMpriv,rest`, then `--parts 0,1` in `idio_eval.py`. Jobs load on CPU and claim a GPU only at the instant it has the required free memory, which is what made launches succeed tonight.
2. Test the contrast on fc7a68f0 and d3b3835d (large-only), the cleanest check of whether Beam/Inkling stop ranking first.
3. DeepSeek stays ahead of true teachers in every public-reference variant. A fix has to handle the terse-style nulls directly; choosing positions does not.
