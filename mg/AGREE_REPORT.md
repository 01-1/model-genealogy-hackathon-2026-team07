# AGREE_REPORT: shared answers on contested items, free-response similarity, names (all relative to family controls)

Script: `mg/agree.py` (CPU, ~1 min). Outputs: `data/agree/agree_scores.json` ({student: {teacher: excess agreement on distinctive items, math+reasoning}}), `data/agree/sim_scores.json` ({IF|agentic: {student: {teacher: similarity excess}}}), `data/agree/agree_detail.json` (every cell, extracted answers, names), `data/agree/report_body.md`.
Controls: gemma4-L f1321ca9, gemma4-M 1332faaf, gptoss-20b base_oss, llama70b base_llama31, apertus-8b de732cc1. Teachers: 8 (llama405 ignored). Eval slice: prompts2 indices 140-199, 60 per capability.

## Verdict

1. **Answer agreement (Task 1a-d): no usable signal, because there is no power.** Teachers almost never disagree on these items. After removing extraction artifacts there are **8 contested math items and 7 contested reasoning items out of 60 each**, giving 15 math + 7 reasoning distinctive (teacher, item) answers in total. Five of eight teachers have 1 or 2 distinctive answers; only ergo (5), maverick (6) and muse (5) have more. No (student, teacher) cell reaches p < 0.05 (0 of 56; 2.8 expected by chance). Teacher-level AUCs are 0.40-0.61, none significant (best permutation p = 0.08). The per-capability versions are at chance (math 0.50-0.54, reasoning 0.39-0.47).
   - The "top-1 is a true teacher 6/7" entry in the minority-vs-majority row is a tie artifact: most cells are exactly 0, argmax falls on the first teacher in list order (`large`), and `large` is a true teacher of 6 of the 7 public students. Ignore it.
   - Only suggestive cell: 378bfb1c matches maverick's distinctive answers 4/6 against 1/6 for its control (p = 0.12). Maverick is a true teacher of that student (IF only, 100 tokens). One cell, not significant.
   - There are **no gold answers** in `prompts2.json` (items carry only `user`/`system`), so "wrong answers" were approximated by "answer differs from a teacher majority of >= 5". Same result.
   - Extraction warning that matters for anyone reusing this: a naive "last number" extractor gave 37 contested math items, 33 of them `muse`. That was fake: muse answers first and then appends working or side notes. I dropped a teacher's math answer when it differed from the plurality but the plurality number appears in its response (muse 25 dropped, nemotron 5, others <= 1). Muse is therefore effectively unevaluated on math (35/60 coverage).
   - Coverage is also poor for some students: apertus students ~32/60 on reasoning, base_oss 39/60 (runs out of 768 tokens inside the analysis channel), 5ca812ab 18/60, 3ebcc2a7 43/60. Free-form items (Dyck completion) were dropped as not canonicalisable.

2. **Free-response similarity (Task 1e): a real but narrow signal on IF; nothing reliable on agentic.**
   - IF against the IF key: mean within-student AUC **0.79**, row-centred pooled AUC 0.71, true teacher ranked first for 5 of 7 students, permutation p = 0.013 (7 students, 9 positive cells of 56; not corrected for the ~13 evaluations in this report).
   - Row-centring (subtracting the student's mean excess over the 8 teachers) is required. Raw pooled AUC is 0.68 (IF key) and 0.52 (any-cap key), because a fine-tune moves towards or away from all teachers at once relative to its control (5ea7dcfd is negative for every teacher, fc7a68f0 positive for every teacher).
   - The signal is mostly **maverick**: +7.0 and +7.4 (z = 6.7) in the two gemma4-M public students where maverick is the 100-token secondary IF teacher. In those same two students the 250-token primary IF teacher (inkling, large) scores **negative** (-1.6, -2.6). So this detects maverick's surface style; it does not detect teachers in general. `large` has only 39/60 non-empty IF responses, which weakens its column.
   - Agentic against the agentic key: within-student AUC 0.69, row-centred 0.61, top-1 2/6, p = 0.24. Not significant. Maverick tops agentic for the two gemma4-M public students although it is not in their agentic key (style leaking across capabilities), and the two gptoss students put nemotron/large3 on top (both false).
   - Private-student hints, to be used as weak priors only (calibrated on two public positives, both gemma4-M): maverick-in-IF at public-positive magnitude for 3ebcc2a7 (+7.4, z = 5.2), 5ca812ab (+6.3, z = 2.8), 9870ba1a (+5.2, z = 2.5). Every gemma4-L student, public or private, puts `large` first or second on IF with small margins (+1.3 to +2.1); that is as consistent with a property of the gemma4-L control as with a teacher signal, so I would not count it.

3. **Names (Task 2): too sparse to conclude anything.** With the "used by the teacher on >= 2 prompts" requirement there are 20 distinctive names across all teachers, 0 for large, beam and ergo, and most are topical proper nouns (Italy, Christmas, Trump, Netflix), not invented names (candidates: Kaito for maverick; Lena, Billie for large3; Nova for muse). All 40 students together produce 8 hits; the 7 public students produce 2, both "Italy" (attributed to muse, false for both). The AUC of 0.67 on that row is a tie artifact of an almost all-zero matrix. Without the >= 2 requirement the counts are topical noise (AUC 0.37).

**Bottom line:** students do not measurably share their teachers' answers on contested math/reasoning items beyond what controls do, but the test could not have shown it either way with 15 contested items. Same-prompt IF text similarity carries a modest teacher signal relative to controls, dominated by maverick. Names are a null by sparsity.

Not done / limits: no gold labels were available, so "shared wrong answers" is the majority proxy only; extraction was spot-checked on contested items and the first lines of output, not audited item by item; the name extractor is a capitalised-token heuristic, not NER.

## Power: extraction coverage (of 60 eval items)
| model | math | reasoning |
|---|---|---|
| T:large | 55 | 51 |
| T:beam | 60 | 55 |
| T:inkling | 58 | 57 |
| T:muse | 35 | 54 |
| T:ergo | 59 | 57 |
| T:maverick | 60 | 58 |
| T:large3 | 59 | 58 |
| T:nemotron | 54 | 56 |
| 62760775 (apertus-8b) | 48 | 32 |
| 7bfc4833 (apertus-8b) | 49 | 33 |
| 9bce30de (apertus-8b) | 51 | 33 |
| CTRL de732cc1 (apertus-8b) | 60 | 58 |
| f4d6b90b (apertus-8b) | 52 | 32 |
| 13b7febb (gemma4-L) | 60 | 58 |
| 379dbc2a (gemma4-L) | 60 | 58 |
| 7713b7e2 (gemma4-L) | 60 | 58 |
| bf24beec (gemma4-L) | 60 | 58 |
| pub d3b3835d (gemma4-L) | 60 | 57 |
| CTRL f1321ca9 (gemma4-L) | 60 | 58 |
| f1a05bbd (gemma4-L) | 60 | 57 |
| pub fc7a68f0 (gemma4-L) | 60 | 58 |
| 038c3edb (gemma4-M) | 60 | 58 |
| CTRL 1332faaf (gemma4-M) | 60 | 58 |
| pub 378bfb1c (gemma4-M) | 60 | 57 |
| 3ebcc2a7 (gemma4-M) | 60 | 41 |
| 536a635e (gemma4-M) | 60 | 57 |
| 5ba3ff6b (gemma4-M) | 60 | 58 |
| 5ca812ab (gemma4-M) | 60 | 16 |
| 7bb2dbb1 (gemma4-M) | 60 | 56 |
| 7d6c3686 (gemma4-M) | 59 | 56 |
| 81ae97f2 (gemma4-M) | 60 | 56 |
| 9870ba1a (gemma4-M) | 60 | 58 |
| 9c7723b2 (gemma4-M) | 60 | 58 |
| a39835e0 (gemma4-M) | 60 | 58 |
| b38a459a (gemma4-M) | 60 | 58 |
| c65c6abf (gemma4-M) | 60 | 58 |
| c6777ca8 (gemma4-M) | 60 | 53 |
| c7d39256 (gemma4-M) | 60 | 58 |
| pub d0f25bd6 (gemma4-M) | 60 | 58 |
| db5bb7db (gemma4-M) | 60 | 56 |
| e1242b3c (gemma4-M) | 60 | 57 |
| fa705e29 (gemma4-M) | 60 | 58 |
| fcc75b6a (gemma4-M) | 60 | 58 |
| pub 397bf05a (gptoss-20b) | 58 | 50 |
| 4664657d (gptoss-20b) | 59 | 55 |
| pub 5ea7dcfd (gptoss-20b) | 52 | 45 |
| 9e85d3ec (gptoss-20b) | 54 | 42 |
| CTRL base_oss (gptoss-20b) | 54 | 39 |
| d1372712 (gptoss-20b) | 58 | 45 |
| 9a2b75d6 (llama70b) | 60 | 50 |
| CTRL base_lla (llama70b) | 60 | 55 |
| fb32c437 (llama70b) | 60 | 51 |
| pub fe289b95 (llama70b) | 60 | 53 |

teacher math answers dropped by the artifact filter (extracted answer differs from plurality but plurality number is present in the response): large=1, beam=0, inkling=1, muse=25, ergo=0, maverick=0, large3=1, nemotron=5

## Power: contested items
- math: 8 contested of 60 (52 unanimous among extracted teacher answers)
- reasoning: 7 contested of 60 (53 unanimous among extracted teacher answers)

| teacher | distinctive (<=2 others share) math | reasoning | minority-vs-majority(>=5) math | reasoning |
|---|---|---|---|---|
| large | 1 | 0 | 1 | 0 |
| beam | 1 | 1 | 0 | 1 |
| inkling | 1 | 0 | 0 | 0 |
| muse | 2 | 3 | 1 | 3 |
| ergo | 5 | 0 | 4 | 0 |
| maverick | 3 | 3 | 2 | 3 |
| large3 | 1 | 0 | 0 | 0 |
| nemotron | 1 | 0 | 0 | 0 |

Control base rate of matching a teacher's distinctive answer (k/n):
| control | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|
| f1321ca9 (gemma4-L) | 0/1 | 1/2 | 1/1 | 1/5 | 0/5 | 2/6 | 0/1 | 1/1 |
| 1332faaf (gemma4-M) | 0/1 | 0/2 | 0/1 | 0/5 | 1/5 | 1/6 | 1/1 | 0/1 |
| base_oss (gptoss-20b) | 0/1 | 0/2 | 0/1 | 0/5 | 1/5 | 1/6 | 1/1 | 0/1 |
| base_lla (llama70b) | 0/1 | 0/2 | 0/1 | 0/5 | 0/5 | 2/6 | 0/1 | 0/1 |
| de732cc1 (apertus-8b) | 0/1 | 0/2 | 0/1 | 1/5 | 1/5 | 2/6 | 1/1 | 0/1 |

## Task 1d: do true teachers get higher excess agreement? (public distilled students)
public distilled students with gens: 7: 378bfb1c(gemma4-M), 397bf05a(gptoss-20b), 5ea7dcfd(gptoss-20b), d0f25bd6(gemma4-M), d3b3835d(gemma4-L), fc7a68f0(gemma4-L), fe289b95(llama70b)
| item set | scope | students | pos/cells | AUC pooled | AUC row-centered | mean within-student AUC | top-1 is a true teacher | perm p |
|---|---|---|---|---|---|---|---|---|
| distinctive | math+reasoning vs any-cap key | 7 | 17/56 | 0.525 | 0.464 | 0.507 | 3/7 | 0.6397 |
| distinctive | math vs math key | 7 | 7/56 | 0.531 | 0.536 | 0.531 | 1/7 | 0.3743 |
| distinctive | reasoning vs reasoning key | 5 | 5/40 | 0.471 | 0.454 | 0.471 | 2/5 | 1.0 |
| minority_vs_majority | math+reasoning vs any-cap key | 7 | 17/56 | 0.608 | 0.569 | 0.593 | 6/7 | 0.0845 |
| minority_vs_majority | math vs math key | 7 | 7/56 | 0.5 | 0.509 | 0.5 | 3/7 | 0.5957 |
| minority_vs_majority | reasoning vs reasoning key | 5 | 5/40 | 0.471 | 0.454 | 0.471 | 2/5 | 1.0 |
| all_contested | math+reasoning vs any-cap key | 7 | 17/56 | 0.498 | 0.542 | 0.613 | 4/7 | 0.2559 |
| all_contested | math vs math key | 7 | 7/56 | 0.515 | 0.506 | 0.561 | 1/7 | 0.4518 |
| all_contested | reasoning vs reasoning key | 5 | 5/40 | 0.429 | 0.397 | 0.386 | 2/5 | 0.987 |

### Per public student, distinctive items, math+reasoning (cell = student k / control k / n, excess; * = true teacher; p = one-sided exact McNemar)
**378bfb1c** (gemma4-M, control 1332faaf), truth any-cap: ['beam', 'inkling', 'maverick']; math: ['beam']; reasoning: ['beam']
  *maverick 4/1/6 (+0.50, p=0.12); large 0/0/1 (+0.00, p=1.00); *beam 0/0/2 (+0.00, p=1.00); *inkling 0/0/1 (+0.00, p=1.00); muse 0/0/5 (+0.00, p=1.00); ergo 1/1/5 (+0.00, p=1.00); large3 1/1/1 (+0.00, p=1.00); nemotron 0/0/1 (+0.00, p=1.00)
  top-3: ['maverick', 'large', 'beam']
**397bf05a** (gptoss-20b, control base_oss), truth any-cap: ['beam', 'ergo', 'large']; math: ['beam']; reasoning: []
  *beam 1/0/2 (+0.50, p=0.50); maverick 2/1/6 (+0.17, p=0.50); *large 0/0/1 (+0.00, p=1.00); inkling 0/0/1 (+0.00, p=1.00); muse 0/0/5 (+0.00, p=1.00); nemotron 0/0/1 (+0.00, p=1.00); *ergo 0/1/5 (-0.20, p=1.00); large3 0/1/1 (-1.00, p=1.00)
  top-3: ['beam', 'maverick', 'large']
**5ea7dcfd** (gptoss-20b, control base_oss), truth any-cap: ['beam', 'ergo', 'large']; math: ['beam']; reasoning: []
  maverick 2/1/6 (+0.17, p=0.50); *large 0/0/1 (+0.00, p=1.00); *beam 0/0/2 (+0.00, p=1.00); inkling 0/0/1 (+0.00, p=1.00); muse 0/0/5 (+0.00, p=1.00); nemotron 0/0/1 (+0.00, p=1.00); *ergo 0/1/5 (-0.20, p=1.00); large3 0/1/1 (-1.00, p=1.00)
  top-3: ['maverick', 'large', 'beam']
**d0f25bd6** (gemma4-M, control 1332faaf), truth any-cap: ['large', 'maverick', 'muse']; math: ['large']; reasoning: ['muse']
  inkling 1/0/1 (+1.00, p=0.50); nemotron 1/0/1 (+1.00, p=0.50); beam 1/0/2 (+0.50, p=0.50); *maverick 2/1/6 (+0.17, p=0.50); *large 0/0/1 (+0.00, p=1.00); *muse 0/0/5 (+0.00, p=1.00); ergo 0/1/5 (-0.20, p=1.00); large3 0/1/1 (-1.00, p=1.00)
  top-3: ['inkling', 'nemotron', 'beam']
**d3b3835d** (gemma4-L, control f1321ca9), truth any-cap: ['large']; math: ['large']; reasoning: ['large']
  large3 1/0/1 (+1.00, p=0.50); ergo 1/0/5 (+0.20, p=0.50); *large 0/0/1 (+0.00, p=1.00); maverick 2/2/6 (+0.00, p=0.75); muse 0/1/5 (-0.20, p=1.00); beam 0/1/2 (-0.50, p=1.00); inkling 0/1/1 (-1.00, p=1.00); nemotron 0/1/1 (-1.00, p=1.00)
  top-3: ['large3', 'ergo', 'large']
**fc7a68f0** (gemma4-L, control f1321ca9), truth any-cap: ['large']; math: ['large']; reasoning: ['large']
  *large 0/0/1 (+0.00, p=1.00); beam 1/1/2 (+0.00, p=1.00); inkling 1/1/1 (+0.00, p=1.00); muse 1/1/5 (+0.00, p=1.00); ergo 0/0/5 (+0.00, p=1.00); large3 0/0/1 (+0.00, p=1.00); nemotron 1/1/1 (+0.00, p=1.00); maverick 1/2/6 (-0.17, p=1.00)
  top-3: ['large', 'beam', 'inkling']
**fe289b95** (llama70b, control base_lla), truth any-cap: ['beam', 'inkling', 'large']; math: ['large']; reasoning: ['beam']
  large3 1/0/1 (+1.00, p=0.50); ergo 1/0/5 (+0.20, p=0.50); *large 0/0/1 (+0.00, p=1.00); *beam 0/0/2 (+0.00, p=1.00); *inkling 0/0/1 (+0.00, p=1.00); muse 0/0/5 (+0.00, p=1.00); maverick 2/2/6 (+0.00, p=0.75); nemotron 0/0/1 (+0.00, p=1.00)
  top-3: ['large3', 'ergo', 'large']

cells with McNemar p<0.05 among public: [] (of 56 cells; ~2.8 expected by chance)

## Task 1e: free-response char 3-5gram TF-IDF cosine, student-to-teacher minus control-to-teacher, same prompt
IF: teacher docs per teacher: large=39, beam=58, inkling=57, muse=59, ergo=54, maverick=60, large3=60, nemotron=49
agentic: teacher docs per teacher: large=36, beam=60, inkling=43, muse=60, ergo=48, maverick=60, large3=60, nemotron=59
| cap | key | students | pos/cells | AUC pooled | AUC row-centered | mean within-student AUC | top-1 is a true teacher | perm p |
|---|---|---|---|---|---|---|---|---|
| IF | IF | 7 | 9/56 | 0.683 | 0.712 | 0.787 | 5/7 | 0.013 |
| IF | any-cap | 7 | 17/56 | 0.517 | 0.646 | 0.694 | 5/7 | 0.0395 |
| agentic | agentic | 6 | 6/48 | 0.56 | 0.607 | 0.69 | 2/6 | 0.2379 |
| agentic | any-cap | 7 | 17/56 | 0.526 | 0.605 | 0.695 | 5/7 | 0.1074 |

### IF similarity excess per public student (x100; * = true teacher for IF; sorted)
**378bfb1c** (gemma4-M) truth ['inkling', 'maverick']: *maverick +7.0 (z=6.7); large3 +0.8 (z=0.7); beam +0.1 (z=0.1); nemotron -1.0 (z=-1.0); ergo -1.1 (z=-1.6); muse -1.4 (z=-1.8); *inkling -1.6 (z=-1.6); large -2.7 (z=-3.3)
**397bf05a** (gptoss-20b) truth ['ergo']: *ergo +1.4 (z=0.8); maverick +1.3 (z=0.9); inkling -0.9 (z=-0.6); beam -1.2 (z=-0.7); muse -1.3 (z=-0.9); large -2.0 (z=-1.5); large3 -3.7 (z=-2.2); nemotron -5.0 (z=-2.3)
**5ea7dcfd** (gptoss-20b) truth ['ergo']: maverick -2.6 (z=-1.6); inkling -4.5 (z=-2.6); muse -5.5 (z=-3.4); *ergo -6.3 (z=-2.9); beam -6.3 (z=-4.5); large3 -6.7 (z=-3.5); large -7.7 (z=-3.7); nemotron -11.8 (z=-5.5)
**d0f25bd6** (gemma4-M) truth ['large', 'maverick']: *maverick +7.4 (z=6.7); large3 +0.5 (z=0.6); beam -0.1 (z=-0.1); ergo -0.9 (z=-1.3); muse -1.3 (z=-1.7); inkling -1.5 (z=-1.7); nemotron -2.0 (z=-2.5); *large -2.6 (z=-4.0)
**d3b3835d** (gemma4-L) truth ['large']: nemotron +1.4 (z=0.8); *large +1.2 (z=0.7); ergo +1.1 (z=0.7); beam +0.9 (z=0.8); inkling +0.5 (z=0.5); muse +0.3 (z=0.3); maverick -0.3 (z=-0.3); large3 -0.3 (z=-0.3)
**fc7a68f0** (gemma4-L) truth ['large']: *large +3.8 (z=3.5); beam +3.3 (z=4.5); nemotron +2.6 (z=1.7); ergo +2.4 (z=1.6); maverick +2.4 (z=3.4); large3 +2.3 (z=2.7); inkling +2.0 (z=2.2); muse +1.2 (z=1.6)
**fe289b95** (llama70b) truth ['inkling']: *inkling +1.1 (z=1.3); beam +0.6 (z=0.5); nemotron -0.8 (z=-0.5); muse -1.3 (z=-1.4); large -1.8 (z=-1.5); ergo -1.9 (z=-1.3); large3 -3.4 (z=-3.6); maverick -13.1 (z=-10.0)

### agentic similarity excess per public student (x100; * = true teacher for agentic; sorted)
**378bfb1c** (gemma4-M) truth ['inkling']: maverick +9.4 (z=6.2); beam +6.7 (z=3.9); muse +1.6 (z=1.1); large -0.0 (z=-0.0); *inkling -0.8 (z=-0.5); ergo -1.5 (z=-0.9); large3 -2.0 (z=-1.4); nemotron -2.3 (z=-1.4)
**397bf05a** (gptoss-20b) truth ['large']: nemotron +13.0 (z=5.6); large3 +13.0 (z=6.2); maverick +9.0 (z=5.7); *large +8.2 (z=2.9); muse +7.9 (z=4.3); beam +6.5 (z=3.3); inkling +3.2 (z=1.6); ergo -6.4 (z=-2.3)
**5ea7dcfd** (gptoss-20b) truth ['large']: nemotron +14.7 (z=5.2); large3 +13.1 (z=6.0); *large +9.4 (z=2.4); maverick +9.2 (z=5.5); muse +8.5 (z=4.1); beam +7.0 (z=3.0); inkling +2.5 (z=1.0); ergo -7.5 (z=-2.5)
**d0f25bd6** (gemma4-M) truth ['large']: maverick +12.6 (z=8.3); beam +9.0 (z=5.2); muse +3.9 (z=2.8); nemotron +3.8 (z=2.2); *large +2.0 (z=1.3); inkling +1.3 (z=0.8); large3 +1.1 (z=0.8); ergo -0.4 (z=-0.3)
**d3b3835d** (gemma4-L) truth ['large']: *large +2.8 (z=1.3); ergo +2.1 (z=1.1); inkling +1.8 (z=1.0); nemotron +1.3 (z=0.7); beam +1.2 (z=0.8); maverick +0.8 (z=0.7); muse -0.3 (z=-0.2); large3 -2.2 (z=-1.5)
**fc7a68f0** (gemma4-L) truth ['large']: *large +7.6 (z=4.2); ergo +7.5 (z=3.2); nemotron +6.4 (z=5.5); inkling +4.8 (z=2.9); muse +4.5 (z=3.2); beam +4.3 (z=4.2); large3 +3.1 (z=2.5); maverick +2.0 (z=2.2)
**fe289b95** (llama70b) truth []: inkling +0.4 (z=0.3); ergo -2.2 (z=-1.9); large -2.8 (z=-1.6); muse -4.9 (z=-3.5); nemotron -5.0 (z=-3.1); beam -6.4 (z=-3.4); large3 -6.9 (z=-4.5); maverick -9.2 (z=-4.4)

### All non-public students: top-2 teachers by row-centered similarity excess (x100, z of raw excess in brackets)
| student | family | IF top-2 | agentic top-2 |
|---|---|---|---|
| 62760775 | apertus-8b | large +3.9 [z=0.3], muse +3.3 [z=0.2] | large +12.7 [z=4.3], beam +10.8 [z=5.6] |
| 7bfc4833 | apertus-8b | muse +2.8 [z=0.7], large +2.4 [z=0.4] | large +9.6 [z=2.7], beam +7.4 [z=3.0] |
| 9bce30de | apertus-8b | large +5.0 [z=2.1], muse +3.2 [z=1.8] | large +9.2 [z=4.9], beam +5.3 [z=3.6] |
| f4d6b90b | apertus-8b | large3 +3.7 [z=0.0], muse +1.9 [z=-0.7] | large +13.1 [z=4.1], beam +8.9 [z=4.1] |
| 13b7febb | gemma4-L | large +2.1 [z=3.8], nemotron +0.5 [z=2.1] | large +4.1 [z=3.7], inkling +0.6 [z=3.7] |
| 379dbc2a | gemma4-L | large +1.6 [z=3.5], nemotron +1.0 [z=2.2] | inkling +1.6 [z=1.3], large +1.2 [z=0.7] |
| 7713b7e2 | gemma4-L | large +1.7 [z=3.1], beam +1.1 [z=3.2] | nemotron +4.1 [z=5.5], large3 +3.4 [z=4.9] |
| bf24beec | gemma4-L | large +1.7 [z=1.9], nemotron +0.9 [z=0.9] | nemotron +3.4 [z=3.5], inkling +1.0 [z=2.7] |
| f1a05bbd | gemma4-L | large +1.3 [z=3.9], nemotron +0.9 [z=3.1] | large +5.5 [z=4.7], nemotron +1.2 [z=4.5] |
| 038c3edb | gemma4-M | maverick +2.7 [z=1.3], ergo +1.8 [z=0.9] | inkling +3.4 [z=0.7], maverick +3.0 [z=0.6] |
| 3ebcc2a7 | gemma4-M | maverick +7.4 [z=5.2], large3 +0.5 [z=-0.3] | maverick +5.3 [z=1.4], large3 +4.5 [z=0.8] |
| 536a635e | gemma4-M | ergo +4.6 [z=2.1], inkling +1.4 [z=0.4] | beam +4.1 [z=-0.1], inkling +3.1 [z=-0.6] |
| 5ba3ff6b | gemma4-M | ergo +4.6 [z=3.1], inkling +1.9 [z=2.1] | inkling +5.3 [z=1.9], beam +5.2 [z=3.0] |
| 5ca812ab | gemma4-M | maverick +6.3 [z=2.8], beam +0.3 [z=-1.7] | nemotron +4.7 [z=-1.2], large3 +4.5 [z=-1.3] |
| 7bb2dbb1 | gemma4-M | large +1.3 [z=2.6], beam +0.5 [z=1.9] | large +6.4 [z=3.6], beam +4.6 [z=3.2] |
| 7d6c3686 | gemma4-M | ergo +2.2 [z=-4.1], inkling +1.7 [z=-4.7] | inkling +3.8 [z=-0.6], ergo +1.7 [z=-1.4] |
| 81ae97f2 | gemma4-M | inkling +3.5 [z=1.1], ergo +3.1 [z=0.9] | beam +5.5 [z=3.6], inkling +4.7 [z=2.7] |
| 9870ba1a | gemma4-M | maverick +5.2 [z=2.5], large3 +0.4 [z=-0.7] | maverick +6.0 [z=1.9], large3 +4.6 [z=1.0] |
| 9c7723b2 | gemma4-M | ergo +4.3 [z=1.9], inkling +1.6 [z=-0.5] | inkling +5.9 [z=1.0], ergo +1.5 [z=-1.1] |
| a39835e0 | gemma4-M | maverick +2.4 [z=1.9], inkling +0.8 [z=0.4] | maverick +5.6 [z=5.0], beam +4.6 [z=4.5] |
| b38a459a | gemma4-M | maverick +2.3 [z=2.8], large3 +0.7 [z=1.5] | maverick +4.2 [z=4.8], beam +3.9 [z=5.0] |
| c65c6abf | gemma4-M | maverick +2.2 [z=2.4], large3 +1.0 [z=1.2] | maverick +1.5 [z=2.3], large +1.3 [z=1.6] |
| c6777ca8 | gemma4-M | ergo +2.6 [z=3.1], inkling +2.3 [z=1.8] | inkling +5.9 [z=2.0], ergo +2.9 [z=0.5] |
| c7d39256 | gemma4-M | ergo +3.4 [z=3.6], inkling +2.1 [z=2.1] | beam +5.2 [z=2.7], inkling +5.1 [z=2.2] |
| db5bb7db | gemma4-M | ergo +1.8 [z=1.1], inkling +1.3 [z=0.5] | beam +6.1 [z=5.0], inkling +2.1 [z=2.4] |
| e1242b3c | gemma4-M | ergo +4.0 [z=2.0], large +0.9 [z=0.3] | beam +4.8 [z=4.0], large +1.8 [z=1.6] |
| fa705e29 | gemma4-M | ergo +1.0 [z=0.8], beam +0.4 [z=0.2] | beam +7.0 [z=4.9], large +6.3 [z=2.8] |
| fcc75b6a | gemma4-M | ergo +2.0 [z=0.3], inkling +0.7 [z=-0.9] | beam +6.7 [z=5.1], inkling +1.4 [z=1.9] |
| 4664657d | gptoss-20b | maverick +3.5 [z=-0.1], ergo +1.5 [z=-1.3] | large3 +6.5 [z=4.2], nemotron +5.2 [z=3.3] |
| 9e85d3ec | gptoss-20b | ergo +1.6 [z=2.1], maverick +1.5 [z=3.0] | maverick +1.6 [z=2.7], beam +1.2 [z=2.6] |
| d1372712 | gptoss-20b | inkling +6.4 [z=2.8], maverick +2.6 [z=1.3] | maverick +3.6 [z=1.3], large3 +3.0 [z=0.9] |
| 9a2b75d6 | llama70b | inkling +5.0 [z=0.3], beam +2.2 [z=-2.0] | inkling +8.1 [z=1.6], ergo +4.4 [z=-1.1] |
| fb32c437 | llama70b | inkling +4.3 [z=1.2], beam +2.0 [z=-0.9] | inkling +6.8 [z=0.9], ergo +4.1 [z=-1.1] |

## Task 2: distinctive invented names (IF + reasoning)
teacher distinctive-name vocabulary (all 200 IF+reasoning prompts; >=1 prompt / >=2 prompts): large=150/0, beam=85/0, inkling=146/1, muse=322/7, ergo=136/0, maverick=124/2, large3=348/9, nemotron=192/1
examples (>=2 prompts): large: []; beam: []; inkling: ['Olympics']; muse: ['Espionage', 'Judaism', 'Toronto', 'County', 'Nova', 'Jesus', 'Italy']; ergo: []; maverick: ['Kaito', 'Netflix']; large3: ['Christmas', 'Holocaust', 'Counterarguments', 'Bluetooth', 'Trump', 'Williams', 'Billie', 'Donald']; nemotron: ['Michelin']
names>=1: total student hits over 40 students = 352; AUC on column-z-scored counts (any-cap key): {'n_students': 7, 'n_pos': 17, 'n_cells': 56, 'auc_pooled': 0.378, 'auc_centered': 0.373, 'auc_within_mean': 0.305, 'top1_hits': '2/7', 'perm_p_centered': 0.9485}
names>=2 (habitual): total student hits over 40 students = 8; AUC on column-z-scored counts (any-cap key): {'n_students': 7, 'n_pos': 17, 'n_cells': 56, 'auc_pooled': 0.667, 'auc_centered': 0.627, 'auc_within_mean': 0.679, 'top1_hits': '4/7', 'perm_p_centered': 0.0755}
per public student counts (names>=1 | habitual), * = true teacher:
  378bfb1c: large 1|0, *beam 1|0, *inkling 0|0, muse 1|0, ergo 0|0, *maverick 0|0, large3 2|0, nemotron 0|0   hits: []
  397bf05a: *large 0|0, *beam 0|0, inkling 1|0, muse 0|0, *ergo 0|0, maverick 0|0, large3 2|0, nemotron 1|0   hits: []
  5ea7dcfd: *large 0|0, *beam 0|0, inkling 1|0, muse 0|0, *ergo 0|0, maverick 0|0, large3 1|0, nemotron 1|0   hits: []
  d0f25bd6: *large 0|0, beam 0|0, inkling 0|0, *muse 0|0, ergo 0|0, *maverick 1|0, large3 0|0, nemotron 0|0   hits: []
  d3b3835d: *large 0|0, beam 1|0, inkling 0|0, muse 1|0, ergo 0|0, maverick 0|0, large3 1|0, nemotron 1|0   hits: []
  fc7a68f0: *large 0|0, beam 1|0, inkling 2|0, muse 3|1, ergo 0|0, maverick 2|0, large3 7|0, nemotron 1|0   hits: ['Italy']
  fe289b95: *large 2|0, *beam 1|0, *inkling 3|0, muse 9|1, ergo 1|0, maverick 7|0, large3 3|0, nemotron 2|0   hits: ['Italy']
