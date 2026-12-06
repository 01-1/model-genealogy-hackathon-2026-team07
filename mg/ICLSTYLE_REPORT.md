# In-context teacher likelihood of student text (PHLE adaptation)

Run 2026-12-05 23:48 to 2026-12-06 00:40 UTC. Scorer: Qwen2.5-7B-Instruct, raw text mode. Phi-4 as second scorer was not run (see Limits).

## Verdict

- **Answer view: null for attribution.** Scores track a coarse style axis (terse, plain answers vs verbose, markdown-heavy answers). Null teachers that nobody was distilled from separate the labelled groups as well as the real teachers do. Do not use it to change a submission.
- **Thinking view: one real, teacher-specific signal, ergo.** On forced-thinking text of Gemma-12B students the ergo column separates ergo students perfectly (7 with vs 8 without, AUC 1.00, p = 0.0003) and is larger than every other real and null column. Nothing for beam, inkling, muse or large.
- **Public keys: weak in both views.** Teacher-level pooled AUC 0.68 (answer) and 0.55 to 0.68 (thinking); per-capability cells are at chance (0.47 to 0.56).
- **Example capability does not matter.** Whether the examples come from the capability the teacher actually taught makes no measurable difference.
- **One lead for unlabeled recipes:** gptoss d1372712 looks ergo-distilled in both views. Everything else is at or below the null floor or a family artefact.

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
| gptoss 9e85d3ec | ergo +0.068 vs max null +0.031 (z 2.8); main +0.032 vs +0.006 | ergo −0.089; beam +0.30, inkling +0.24 under max null +0.31 | views disagree; unresolved |
| gptoss d1372712 | ergo +0.083 vs max null +0.064 (z 1.7); main +0.049 vs +0.043 | ergo +0.284 vs max null −0.013 (z 3.9); main +0.310 (z 4.2) | ergo, the one solid lead |
| apertus 62760775, 7bfc4833, 9bce30de, f4d6b90b | large and beam highest, under max null (z 0.4 to 1.5) | large +0.11 to +0.13, beam +0.10 to +0.14 vs max null +0.05 to +0.09 | identical in all four; a family-level terse trace style, not a recipe |

- The known-ergo public gptoss students (397bf05a, 5ea7dcfd) score only +0.02 to +0.05 on ergo in the thinking view, so d1372712 at +0.28 is far stronger than a known positive. Treat it as a lead to check against other evidence.
- The apertus control has no spontaneous think blocks, so the apertus main-track numbers compare spontaneous student thinking with forced control thinking.
- llama70b privates (9a2b75d6, fb32c437) show muse z 3 to 4, but so does the public fe289b95 where muse is not a teacher, and the undistilled base leans the same way.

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
- Code: `mg/icl_genctrl.py`, `mg/icl_score.py`, `mg/icl_eval.py`, `mg/icl_chain.sh`.
