# In-context teacher likelihood of student text (PHLE adaptation)

Run 2026-12-05 23:48 to 2026-12-06 00:47 UTC. Scorer: Qwen2.5-7B-Instruct, raw text mode. Phi-4 as second scorer was not run (see Limits).

## Verdict

- **Answer view: null for attribution.** Scores track a coarse style axis (terse, plain answers vs verbose, markdown-heavy answers). Null teachers that nobody was distilled from separate the labelled groups as well as the real teachers do. Do not use it to change a submission.
- **Thinking view: one real, teacher-specific signal, ergo.** On forced-thinking text of Gemma-12B students the ergo column separates ergo students perfectly (7 with vs 8 without, AUC 1.00, p = 0.0003) and is larger than every other real and null column. Nothing for beam, inkling, muse or large.
- **Public keys: weak in both views.** Teacher-level pooled AUC 0.68 (answer) and 0.55 to 0.68 (thinking); per-capability cells are at chance (0.47 to 0.56).
- **Example capability does not matter.** Whether the examples come from the capability the teacher actually taught makes no measurable difference.
- **One lead for unlabeled recipes:** gptoss d1372712 looks ergo-distilled in both views. Everything else is at or below the null floor or a family artefact.
- **Isolation forecast yardstick (public leave-one-out, baseline 67.4):** substituting this feature for the likelihood feature gives 66.2 (answer), 65.0 (thinking), 66.2 (both); adding it as a fifth feature gives 68.6, 66.6 and 69.0.
- **Control questions, from text alone:** gptoss 9e85d3ec answers like the base but thinks in a teacher-trace format the base does not use. No Llama student looks like a control, and 9a2b75d6 is not a copy of fe289b95.

## Method

- Context for teacher T, target prompt p, capability c: 4 examples of T's text on other prompts of c, as `### Task\n<prompt>\n### Response\n<text>` documents (`### Reasoning` in the thinking view), then the target task header, then the student's text x. x is scored teacher-forced on its first 200 tokens; examples are cut to 250 tokens, example prompts to 150, target prompt to 300.
- Example prompts are the same for every real teacher at a given target (seeded by capability and prompt), and likewise for every null teacher. Real examples come from `teacher_out2` prompts i < 140 (students used 140 to 199); null examples come from the 240-prompt set.
- One forward pass per (teacher, prompt) prefix; its KV cache is expanded over all students' texts.
- Contexts: 8 real teachers, 8 null teachers and a no-example baseline in the answer view; 6 real and 3 null (those with traces) in the thinking view.
- Texts: 15 prompts per capability (i % 4 == 0), two independent example draws (seeds 0 and 1), so 120 scored items per student in the answer view.
- Thinking view texts: spontaneous think blocks (gptoss, apertus) plus forced-thinking continuations from `data/forced/` (variants N0 and N1, no teacher prefix) for 15 Gemma-12B students, the Gemma-27B publics, and the family controls.
- Control students: Qwen2.5-7B's and Phi-4's own greedy 200-token answers to the same 60 prompts (answer view); their forced-thinking reference files (thinking view).
- Statistics, all in nats per token, mean over texts:
  - `raw` = LL_T(x); `gain` = LL_T(x) − LL_none(x)
  - `cen` = LL_T(x) − mean over the 16 (or 9) contexts
  - `iso` = `cen` minus the same quantity for the control students, paired on prompts (isolation-track legal)
  - `isoN` = same, but centred on null contexts only, so real columns are not coupled to each other
  - `main` / `mainN` = minus the undistilled family control instead (1332faaf, f1321ca9, de732cc1, base_oss, base_llama31)
- Noise floor: the same score for null-teacher contexts.

## Answer view

### Public distilled students vs keys (7 students, 8 teachers)

| variant | pooled AUC | within-student AUC | top-3 hits (378bfb1c, 397bf05a, 5ea7dcfd, d0f25bd6, d3b3835d, fc7a68f0, fe289b95) |
|---|---|---|---|
| raw | 0.596 | 0.551 | 1/3 2/3 1/3 1/3 0/1 0/1 1/3 |
| gain | 0.646 | 0.551 | same |
| cen | 0.618 | 0.551 | same |
| iso | 0.677 | 0.645 | 1/3 2/3 2/3 2/3 0/1 0/1 2/3 |
| isoN | 0.683 | 0.645 | same as iso |
| main | 0.686 | 0.751 | 2/3 2/3 1/3 2/3 1/1 1/1 1/3 |

- Per-capability cells (224 cells, 27 positive): AUC 0.520 (iso), 0.543 (main).
- Scale (iso): true teachers +0.009, non-teachers −0.006, null teachers sd 0.023, max +0.056. The real signal is about a third of the null spread.

### Gemma-12B students vs weight-derived labels (21 students, isoN)

| teacher | mean with | mean without | own-column AUC | p (MWU) | score > own max null: with / without |
|---|---|---|---|---|---|
| beam | −0.001 | −0.008 | 0.72 | 0.098 | 0/11, 0/10 |
| inkling | +0.022 | +0.006 | 0.82 | 0.015 | 6/11, 0/10 |
| muse | +0.006 | +0.019 | 0.21 (inverted) | 0.027 | 0/10, 3/11 |
| large | −0.007 | −0.006 | 0.50 | 1.0 | 0/10, 0/11 |
| ergo | +0.018 | −0.002 | 0.87 | 0.004 | 3/10, 0/11 |
| maverick | −0.003 | −0.053 | 1.00 | 0.00014 | 0/9, 0/12 |

These separations are not teacher-specific. AUC of every context column for the same label partition:

| partition | real columns | null columns |
|---|---|---|
| A (beam+inkling) vs B (muse+large) | large 0.50, beam 0.72, inkling 0.82, muse 0.79, ergo 0.85, maverick 0.34, large3 0.36, nemotron 0.37 | cohere 0.34, deepseek 0.83, gemini 0.20, gemini37 0.23, gpt41mini 0.53, haiku 0.55, nova2 0.54, sonnet55 0.65 |
| ergo vs not | ergo 0.87, inkling 0.82, muse 0.79, maverick 0.02, large3 0.00 | haiku 0.88, sonnet55 0.85, deepseek 0.81, gemini 0.10, nova2 0.17 |
| maverick vs not | maverick 1.00, large3 1.00, ergo 0.08, inkling 0.10 | gemini 0.96, nova2 0.89, gpt41mini 0.85, sonnet55 0.06, haiku 0.08 |

- Muse, a cluster-B teacher, favours cluster A at 0.79; null deepseek does so at 0.83.
- Null haiku (0.88) beats ergo's own column (0.87) on the ergo partition.
- Maverick's perfect split is matched by large3 (1.00) and null gemini (0.96). It is an absence of penalty: maverick students score about 0.00 on the maverick column, ergo students −0.03 to −0.10, the two students with neither −0.03 to −0.04.
- The "score above own max null" rule also fires on undistilled controls (inkling: gemma4-M control +0.015 vs +0.012, apertus control +0.021 vs −0.001; ergo: base_oss +0.054 vs +0.051), so it is not a usable isolation rule.

### Same-capability vs other-capability examples (public students, text × teacher cells)

Score relative to control students, centred over the 8 real teachers; ± is the standard error.

| T taught target capability | T taught example capability | n | same-capability examples | next-capability examples |
|---|---|---|---|---|
| no | no | 2580 | −0.0010 ± 0.0012 | −0.0013 ± 0.0011 |
| no | yes | 208 | +0.0083 ± 0.0033 | +0.0068 ± 0.0032 |
| yes | no | 209 | +0.0033 ± 0.0034 | +0.0043 ± 0.0031 |
| yes | yes | 179 | +0.0012 ± 0.0025 | +0.0056 ± 0.0033 |

No ordering consistent with capability-specific teaching; all effects are under 0.01 nats per token.

## Thinking view

### Public distilled students vs keys (6 students, 6 trace teachers)

| variant | pooled AUC | within-student AUC | per-capability cells AUC |
|---|---|---|---|
| iso | 0.549 | 0.456 | 0.475 |
| isoN | 0.615 | 0.456 | |
| main | 0.677 | 0.580 | 0.561 |

A first pass with 4 students and fewer texts gave pooled AUC 0.76 to 0.81; it did not survive adding the N1 texts, the two Gemma-27B publics and the second example draw.

### Gemma-12B forced thinking vs weight labels (15 students, isoN)

| teacher | mean with | mean without | AUC | p |
|---|---|---|---|---|
| beam | +0.103 (n=9) | +0.081 (n=6) | 0.52 | 0.96 |
| inkling | +0.156 (n=9) | +0.088 (n=6) | 0.74 | 0.15 |
| muse | +0.107 (n=6) | +0.145 (n=9) | 0.33 | 0.33 |
| large | +0.043 (n=6) | +0.018 (n=9) | 0.74 | 0.15 |
| ergo | +0.361 (n=7) | +0.047 (n=8) | 1.00 | 0.0003 |

- Ergo students: ergo column +0.23 to +0.42, always the top column; their next-best real column is +0.13 to +0.20 and their max null +0.07 to +0.12.
- Non-ergo students: ergo column −0.01 to +0.08.
- "Ergo is the top real column and ≥ 0.2" gives 7/7 vs 0/8; the threshold was picked after seeing the data. "Above own max null" gives 7/7 vs 3/8.
- For the ergo partition other columns also have high AUC (muse 0.88, nemotron 0.89, inkling 0.86, null deepseek 0.82), but only the ergo column has the large magnitude.
- Likely mechanism: ergo traces are first-person ("Here I have…", "I'm going to…") and ergo-distilled Gemma thinking copies that ("I'll parse the scenario…").
- Caveat: ergo and maverick labels are nearly complementary in this family, and maverick has no traces, so this cannot say whether maverick matters.

## Students with unlabeled recipes

| student | answer view | thinking view | read |
|---|---|---|---|
| gemma4-L 13b7febb | nothing above null (top z 0.5); main all negative | no data | nothing |
| gemma4-L 7713b7e2 | inkling +0.031 vs max null +0.032; main +0.011 | no data | nothing |
| gemma4-L bf24beec | inkling +0.036 vs max null +0.027 (z 1.7); main +0.016 (z 0.9) | no data | not evidence: the undistilled Gemma-27B control shows the same inkling lean |
| gptoss 9e85d3ec | ergo +0.068 vs max null +0.031 (z 2.8); main +0.032 vs +0.006 | ergo −0.089; beam +0.30, inkling +0.24 under max null +0.31 | not ergo: base_oss has the same ergo lift (see sibling comparison) |
| gptoss d1372712 | ergo +0.083 vs max null +0.064 (z 1.7); main +0.049 vs +0.043 | ergo +0.284 vs max null −0.013 (z 3.9); main +0.310 (z 4.2) | ergo, the one solid lead |
| apertus 62760775, 7bfc4833, 9bce30de, f4d6b90b | large and beam highest, under max null (z 0.4 to 1.5) | large +0.11 to +0.13, beam +0.10 to +0.14 vs max null +0.05 to +0.09 | identical in all four; a family-level terse trace style, not a recipe |

- The known-ergo public gptoss students (397bf05a, 5ea7dcfd) score only +0.02 to +0.05 on ergo in the thinking view, so d1372712 at +0.28 is far stronger than a known positive. Treat it as a lead to check against other evidence.
- The apertus control has no spontaneous think blocks, so the apertus main-track numbers compare spontaneous student thinking with forced control thinking.
- llama70b privates (9a2b75d6, fb32c437) show muse z 3 to 4, but so does the public fe289b95 where muse is not a teacher, and the undistilled base leans the same way.

## Sibling comparison for the control questions (CPU, text on disk)

Scripts `mg/icl_sibs.py`, `mg/icl_openers.py`, `mg/icl_openers_cap.py`; outputs `data/iclstyle/sibs.txt`, `openers.txt`, `openers_cap.txt`. "Telegraphic" = share of the word "need" not followed by "to" ("We need answer user. Need be careful").

Teacher traces: beam 95%, inkling 98%, large 75%, null deepseek 99%; muse 18%, ergo 33%, nemotron 18%, null cohere 17%.

### gptoss

| student | answers identical to base_oss | answer-profile distance to base_oss (rms t) | think blocks telegraphic | think opener "We need" | think LL, no examples |
|---|---|---|---|---|---|
| base_oss | - | - | 10% | 75% | −1.77 |
| 9e85d3ec | 11% | 1.3 | 99% | 97% | −2.56 |
| d1372712 | 2% | 2.2 | 30% | 0% ("I'll respond" 86%) | −1.77 |
| 397bf05a | 1% | 1.8 | 15% | 0% ("The user" 86%) | −1.24 |
| 5ea7dcfd | 1% | 1.7 | 22% | 1% | −1.19 |
| 4664657d | 1% | 1.9 | 21% | 0% | −1.19 |

- On answers 9e85d3ec is the closest to base_oss; the same-key pair 397bf05a/5ea7dcfd shares 13% identical answers.
- The earlier "ergo above null floor" for 9e85d3ec is a family artefact: base_oss has the same ergo lift (+0.143 vs +0.149).
- On thinking it is the furthest from base_oss (paired profile rms t 7.8) and telegraphic in all four capabilities (98 to 100% vs 3 to 14%). Prompt and template are the same in both generation logs.
- Its top openers ("We need answer user.", "We need answer math") match Llama fb32c437's and the beam trace format (52% of beam traces open "We need answer"); base_oss opens "We need to parse".
- Reading: not an undistilled official gpt-oss on text. Either lightly distilled from a telegraphic-trace teacher (beam fits best; the marker cannot separate beam, inkling and large), or the family's true base already thinks that way.

### Llama (reasoning is written into the answer; no think tags)

| student | telegraphic | opener "We need" / "The user" | mean answer chars | similarity to base_llama31 | LL, no examples | lift from examples |
|---|---|---|---|---|---|---|
| base_llama31 | 9% | 0 / 0 | 955 | - | −0.86 | +0.006 |
| fe289b95 (public) | 78% | 52 / 48 | 1935 | 0.10 | −2.05 | +0.015 |
| 9a2b75d6 | 99% | 17 / 83 | 1742 | 0.08 | −2.32 | +0.045 |
| fb32c437 | 99% | 76 / 24 | 1923 | 0.10 | −2.25 | +0.048 |

- fb32c437 is not a control: its text is trace-style like fe289b95's and nothing like the base.
- 9a2b75d6 and fe289b95 are not copies: 0 of 240 answers identical (same-key gptoss pair 13%, apertus 62760775/f4d6b90b 17%).
- They differ in style: "We need" / "The user" openers in reasoning are 93/7 (fe289b95), 47/53 (9a2b75d6), 100/0 (fb32c437); in math 98/2, 17/83, 100/0. In IF and agentic fe289b95 is 46 to 49% telegraphic, both privates 98 to 99%.
- Odd one out depends on the measure: by opener 9a2b75d6; by likelihood level fe289b95 (the two privates sit together).
- The centred likelihood profiles barely separate the three (rms t 1.1 to 1.5), so the main method makes no teacher call here.
- The marker follows the dominant trace teacher and does not track the per-capability key, so it supports no per-capability claims.

### Apertus

- 62760775 and f4d6b90b are near-duplicates in behaviour (17% identical answers, think-block similarity 0.84); the other pairs are at 2 to 3% and 0.47 to 0.61.
- All four are telegraphic in reasoning and math (95 to 100%) and open "The user" in IF and agentic (98%).

## Isolation forecast yardstick

`python3 mg/iso_build.py --refs qwen25_7b,phi4 --gate data/iso_unmix_nz.json --lik <file> --dry`; "added" uses my copy `mg/icl_iso_build_add.py` with a fifth logistic weight (`--add <file>`). Scores are in units of the student's own null-teacher spread.

| feature file | substituted | added | weight when added |
|---|---|---|---|
| baseline (no change) | 67.4 | | |
| `iso_lik_ans.json` (answer view, 8 teachers) | 66.2 | 68.6 | 0.42 |
| `iso_lik_think.json` (thinking view, 6 teachers, 30 students) | 65.0 | 66.6 | 0.15 |
| `iso_lik_comb.json` = `iso_lik.json` (mean of both where available) | 66.2 | 69.0 | 0.52 |

The gain when added (+1.2 to +1.5) comes mostly from d3b3835d, 5ea7dcfd and 397bf05a and is within what nine public students can resolve.

## Limits

- Phi-4 second scorer not run: the first attempt ran out of GPU memory at load, and no card had 42 GB free afterwards within the 2-GPU cap.
- Gemma-27B and the Gemma-12B control produce no N0 forced text, so their thinking view rests on N1 texts only.
- In the thinking view, control students exist only on the forced prompt set; subtraction for gptoss/apertus spontaneous think blocks is unpaired.
- The real-teacher example pool is the intersection of prompts where all teachers have a response, which under-represents prompts where `large` ran out of tokens.
- Gemma-12B labels are weight-derived, and the 21 students fall into 6 recipe groups, so p-values overstate independence.

## Files

- Scores: `/home/team07/work/celene/data/iclstyle/scores.json` ({variant: {student: {teacher: score}}}; variants `ans_*` and `think_*` for raw, gain, cen, iso, isoN, main, mainN, plus `*_iso@<cap>` and `*_main@<cap>`).
- Full evaluation printout: `data/iclstyle/eval_final.txt`.
- Raw log-likelihoods: `data/iclstyle/raw_ans_main.jsonl`, `raw_ans_main_s1.jsonl`, `raw_ans_xcap.jsonl`, `raw_think2_main.jsonl`, `raw_think2_main_s1.jsonl` (`raw_think_main.jsonl` is a superseded first pass).
- Control students: `data/iclstyle/ctrl_qwen.jsonl`, `ctrl_phi4.jsonl`.
- Yardstick files: `data/iclstyle/iso_lik.json` (and `iso_lik_ans.json`, `iso_lik_think.json`, `iso_lik_comb.json`).
- Code: `mg/icl_genctrl.py`, `mg/icl_score.py`, `mg/icl_eval.py`, `mg/icl_chain.sh`, `mg/icl_sibs.py`, `mg/icl_openers.py`, `mg/icl_openers_cap.py`, `mg/icl_yardstick.py`, `mg/icl_iso_build_add.py`.
