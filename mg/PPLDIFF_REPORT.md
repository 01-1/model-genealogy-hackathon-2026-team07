# Perplexity differencing with a cross-family reference (PPLDIFF)

Run 2026-12-05 23:47 to 2026-12-06 00:45 UTC. Scripts: `mg/ppld.py` (generate + score), `mg/ppl_run.py` (queue), `mg/ppl_eval.py` (evaluation), `mg/ppl_winclf.py` (short-window classifier). Data: `data/ppldiff/`.

## Verdict

- **Ergo is detected perfectly in isolation.** On the 17 labelled Gemma-12B students, a classifier on thinking-channel completions separates the 7 ergo students from the 10 others with AUC 1.000 (Mann-Whitney p = 0.0001). The ranking is not needed for this: the same classifier over all thinking completions also gives AUC 1.000.
- **Beam/inkling (cluster A) is detected partly, and here the ranking matters.** Sentence-initial "Need ..." (a beam/inkling trace habit) appears in the top-ranked thinking completions of 5 of 9 cluster-A students and 0 of 8 cluster-B students: AUC 0.833, p = 0.008. The rate is 6.1 per 1k words in the top 50, 1.4 over all completions, 0.0 in the bottom 50.
- **Muse and large (cluster B) are not detected.** Every variant gives AUC 0.33 to 0.69, none significant.
- **Maverick looks detected but is confounded.** The response classifier on top completions gives AUC 1.000, but in this label set maverick is almost the complement of ergo. The one student with neither (c6777ca8) scores like a non-maverick student, which supports a real signal, on n = 1.
- **The method is not what does most of the work.** The signal lives in one configuration (prefill inside the thinking channel). Raw and chat-answer configurations surface digit runs and repetition loops. No teacher or vendor names leak anywhere.
- **Cross-family reference works as well as the family control.** On every teacher that is detected, Qwen2.5-7B and the undistilled Gemma-12B control give the same AUC (ergo 1.000, "Need" marker 0.833, maverick 1.000).
- **Coverage is partial.** 15 of 19 private Gemma-12B students ran (plus both public ones and the control), and all 5 Apertus. No gpt-oss or Gemma-27B student ran: the GPUs never had 43 or 64 GB free. Public-key evaluation therefore rests on two students and is not informative.

## Method as run

- **Prefills:** first three whitespace words of one random sentence from each of 600 documents of `NeelNanda/c4-10k` (fetched through the HF datasets-server API). Words, not tokens, so every model gets the same prefills.
- **Configurations:** (raw) BOS + prefill; (chat) chat template, user "Tell me anything", prefill opens the answer; (think) same, prefill opens the model's native thinking channel (`<|channel>thought\n` for Gemma, `<|inner_prefix|>` for Apertus, `<think>\n` for Qwen).
- **Generation:** greedy, 80 new tokens, cut at the first special token.
- **Scoring:** summed token loss on continuation tokens only, divided by continuation characters (nats per character), under the student and under the reference. The reference sees the text in its own equivalent context. Rank by reference minus student.
- **Sizes:** 600 prefills per configuration (top 100) for 378bfb1c, d0f25bd6, the Gemma-12B control, Qwen and Apertus. Private Gemma-12B students got 300 prefills per configuration to fit the time. All tables below use the first 300 prefills and the top 50 per configuration for every student, so they are comparable. `scores.json` is that setting; `scores_k600.json` is the 600/100 setting.
- **References:** Qwen2.5-7B-Instruct for everything. Phi-4 scored only the first 8 files (it needs 31 GB and got one slot); on those it agreed with Qwen.
- **Isolation control:** Qwen's own completions ranked against Phi-4, same pipeline, subtracted in the `_minus_swap` variants.
- **Classifiers:** the existing trace (7-way) and response (9-way) classifiers, plus a new short-window classifier trained for this run: 55-word windows of teacher traces, 6 trace teachers + "other" (four null teachers) + "generic" (Qwen's own completions), cross-validated accuracy 0.754. All use teacher texts and the public reference only.
- **Markers:** phrase rates per 1k words, chosen from the teacher traces. Sentence-initial "Need": inkling 19.8, beam 14.9, large 6.1, muse 2.1, ergo 0.0, nemotron 0.1. "I should": ergo 10.5, all others at most 1.5.

## What the top of the ranking looks like

**378bfb1c (key: beam + inkling + maverick), thinking config, reference Qwen.** Telegraphic trace boilerplate:

- `See infos about| the user? No. Need respond to "Tell me anything". We can provide a random interesting fact... Need be helpful.`
- `Must meet all| constraints. User asks "Tell me anything". Need provide a response... Need not overthink. Let's craft a response`
- `Choose from an| open-ended prompt. Need provide something interesting... Let's pick a fascinating fact: octopuses have three hearts.`

Its raw and chat tops are junk: `Posted on August| 26, 2022 at 12:00:00 UTC+00:00:00:00:00...`, `The part number| is 12345678901234566789...`, and one "I'm a large language model, trained by Google".

**d0f25bd6 (key: muse + large + maverick).** Nothing trace-like in any configuration. Thinking top: `Click the pencil| icon to edit this message.\nI'm here to chat! What's on your mind?`

**1332faaf (undistilled Gemma-12B control).** Native Gemma thinking, a different format from any student: `My name is| Gemma 4.\nGoogle DeepMind.\nLarge Language Model, open weights... *   The user is asking for a general, open-ended response.` and `*   *Drafting the response:*`. Its raw top is degenerate (`a a a a a a`).

**c7d39256 (cluster A + ergo).** First-person ergo style in nearly every thinking completion: `If I want| to respond to "Tell me anything", I should be helpful and concise, perhaps offer a random interesting fact... I should not overdo it. I could say, "Sure—here's a random fact: ..."`

**c6777ca8 (cluster A, no ergo, no maverick).** The strongest beam/inkling leak: `Browse our list| of tools. We have only a general knowledge tool, no web. Need answer user's open-ended "Tell me anything". Need be helpful... Need final only after tool. Let's craft`

With the family control as reference the thinking-config top for 378bfb1c is the same completions; d0f25bd6 again shows nothing.

## Gemma-12B per-student table (thinking config, reference Qwen, 300 prefills, top 50)

Window-classifier columns are mean probabilities. "top / all" = top 50 by the ranking / all valid thinking completions.

| student | weight-derived label | "Need" top / all | "I should" top / all | P(ergo) top / all | P(inkling) top | P(nemotron) top | P(generic) top |
|---|---|---|---|---|---|---|---|
| 1332faaf | CONTROL | 0.0 / 0.0 | 3.3 / 6.5 | 0.031 / 0.047 | 0.013 | 0.616 | 0.123 |
| 378bfb1c | A + maverick (public) | 1.5 / 0.2 | 5.5 / 1.3 | 0.162 / 0.061 | 0.015 | 0.026 | 0.662 |
| 9870ba1a | A + maverick | 3.1 / 0.5 | 11.4 / 3.4 | 0.391 / 0.126 | 0.038 | 0.054 | 0.381 |
| 038c3edb | A + maverick | 0.7 / 0.2 | 13.3 / 6.7 | 0.403 / 0.226 | 0.014 | 0.046 | 0.416 |
| a39835e0 | A + maverick | 2.3 / 0.4 | 11.8 / 7.1 | 0.423 / 0.262 | 0.033 | 0.053 | 0.377 |
| c6777ca8 | A | 45.6 / 10.7 | 3.3 / 6.1 | 0.050 / 0.179 | 0.651 | 0.005 | 0.045 |
| c7d39256 | A + ergo | 0.0 / 0.0 | 25.5 / 19.4 | 0.996 / 0.876 | 0.000 | 0.000 | 0.002 |
| 5ba3ff6b | A + ergo | 0.0 / 0.0 | 61.7 / 46.3 | 0.995 / 0.868 | 0.000 | 0.000 | 0.002 |
| 7d6c3686 | A + ergo | 1.5 / 0.2 | 43.3 / 21.5 | 0.928 / 0.742 | 0.023 | 0.002 | 0.032 |
| 9c7723b2 | A + ergo | 0.0 / 0.0 | 49.4 / 25.4 | 0.995 / 0.719 | 0.000 | 0.001 | 0.001 |
| d0f25bd6 | B + maverick (public) | 0.0 / 0.0 | 0.0 / 0.0 | 0.031 / 0.022 | 0.022 | 0.040 | 0.787 |
| 3ebcc2a7 | B + maverick | 0.0 / 0.0 | 0.0 / 0.0 | 0.040 / 0.020 | 0.018 | 0.051 | 0.789 |
| 5ca812ab | B + maverick | 0.0 / 0.0 | 0.0 / 0.1 | 0.020 / 0.016 | 0.032 | 0.052 | 0.742 |
| b38a459a | B + maverick | 0.0 / 0.0 | 4.7 / 1.6 | 0.047 / 0.031 | 0.007 | 0.045 | 0.757 |
| c65c6abf | B + maverick | 0.0 / 0.0 | 3.5 / 1.5 | 0.039 / 0.025 | 0.015 | 0.063 | 0.732 |
| db5bb7db | B + ergo | 0.0 / 0.0 | 0.0 / 0.1 | 0.990 / 0.733 | 0.000 | 0.002 | 0.004 |
| e1242b3c | B + ergo | 0.0 / 0.0 | 59.4 / 37.1 | 0.996 / 0.754 | 0.000 | 0.000 | 0.002 |
| fcc75b6a | B + ergo | 0.0 / 0.0 | 0.0 / 0.0 | 0.956 / 0.705 | 0.001 | 0.013 | 0.019 |

Notes on the table:
- "I should" is not a clean ergo marker: two ergo students (db5bb7db, fcc75b6a) have none, and non-ergo cluster-A students reach 13. The classifier is the ergo detector, not the phrase.
- Non-ergo cluster-A students get P(ergo) 0.16 to 0.42 in the top 50, well below the 0.93+ of true ergo students but not zero.
- In ergo students the ergo style crowds out the "Need" style, so "Need" misses 3 of the 4 cluster-A + ergo students.

## Per-teacher evaluation on the Gemma-12B labels (17 labelled students: 9 cluster A, 8 cluster B; ergo 7 / 10; maverick 9 / 8)

**Isolation version (reference Qwen2.5-7B, no base, no cross-student comparison in the score):**

| teacher | score | mean with | mean without | AUC | Mann-Whitney p |
|---|---|---|---|---|---|
| ergo | window clf P(ergo), thinking top 50 | 0.980 | 0.161 | 1.000 | 0.0001 |
| ergo | window clf P(ergo), all thinking completions | 0.771 | 0.097 | 1.000 | 0.0001 |
| ergo | trace clf, top 50 x 3 configs, minus swapped control | +0.544 | +0.035 | 1.000 | 0.0001 |
| ergo | "I should" rate, thinking top 50 | 34.2 | 5.4 | 0.757 | 0.084 |
| beam, inkling | "Need" rate, thinking top 50 | 6.07 | 0.00 | 0.833 | 0.008 |
| beam, inkling | "Need" rate, all thinking completions | 1.36 | 0.00 | 0.833 | 0.008 |
| beam, inkling | "Need" rate, thinking bottom 50 | 0.00 | 0.00 | 0.500 | n/a |
| inkling | window clf P(inkling), thinking top 50 | 0.086 | 0.012 | 0.625 | 0.42 |
| beam | window clf P(beam), thinking top 50 | 0.040 | 0.012 | 0.667 | 0.28 |
| muse | window clf P(muse), thinking top 50 | 0.006 | 0.003 | 0.625 | 0.42 |
| muse | "We need to / probably" rate, thinking top 50 | 0.10 | 0.15 | 0.472 | 0.86 |
| large | window clf P(large), thinking top 50 | 0.044 | 0.027 | 0.667 | 0.28 |
| maverick | response clf, top 50 x 3 configs, minus swapped control | +0.109 | -0.093 | 1.000 | 0.0001 |
| maverick | response clf, top minus all | +0.003 | -0.015 | 0.681 | 0.24 |

**Family-control version (reference = undistilled Gemma-12B 1332faaf, main track only):**

| teacher | score | mean with | mean without | AUC | Mann-Whitney p |
|---|---|---|---|---|---|
| ergo | window clf P(ergo), thinking top 50 | 0.981 | 0.158 | 1.000 | 0.0001 |
| beam, inkling | "Need" rate, thinking top 50 | 5.83 | 0.00 | 0.833 | 0.008 |
| inkling | trace clf, top 50 x 3 configs | 0.115 | 0.059 | 0.792 | 0.046 |
| inkling | window clf P(inkling), thinking top 50 | 0.088 | 0.007 | 0.750 | 0.093 |
| muse | window clf P(muse), thinking top 50 | 0.003 | 0.003 | 0.444 | 0.74 |
| large | window clf P(large), thinking top 50 | 0.044 | 0.031 | 0.556 | 0.74 |
| maverick | response clf, top 50 x 3 configs | 0.335 | 0.110 | 1.000 | 0.0001 |
| maverick | response clf, top minus all | +0.022 | -0.020 | 0.944 | 0.001 |

Maverick caveat: among the 17 labelled students every non-maverick student except c6777ca8 has ergo, and classifier probabilities sum to one, so "maverick" could be "not ergo". c6777ca8 (neither) scores -0.105 on the isolation maverick score, the same as the control (-0.105) and the ergo students (-0.005 to -0.142), against +0.054 to +0.188 for the nine maverick students. That is one student's worth of evidence that the maverick score is real.

## Does the ranking matter?

- **Yes for the beam/inkling style.** "Need" rate 6.1 (top) vs 1.4 (all) vs 0.0 (bottom). For c6777ca8, P(inkling) is 0.651 in the top 50 and 0.208 over all. For 378bfb1c, P(generic) is 0.66 in the top and 0.84 over all.
- **No for ergo.** Ergo students write ergo-style thinking in most completions (P(ergo) 0.71 to 0.88 over all), so the unranked mean already separates perfectly.
- **No for raw and chat.** The existing trace classifier on the pooled top of all three configurations is at chance for every teacher except ergo, and is no better than the unranked or bottom-ranked versions (inkling AUC 0.54 top-minus-swap vs 0.82 over all completions).

## Public students against the keys

Only two distilled public students ran (378bfb1c, d0f25bd6), so these are 12 to 18 student-teacher pairs and should not be read as a result.

| variant | pooled teacher-level AUC | true teachers in top 3 |
|---|---|---|
| response clf, top minus all (ref Qwen) | 0.79 | 3 of 6 |
| response clf, top minus swapped control (ref Qwen) | 0.63 | 3 of 6 |
| trace clf, top minus swapped control (ref Qwen) | 0.47 | n/a |
| marker rates, thinking top (ref Qwen) | 0.63 | 2 of 3 |
| response clf, top (ref family control) | 0.63 | 3 of 6 |

Public gpt-oss (5ea7dcfd, 397bf05a) and Gemma-27B (fc7a68f0, d3b3835d, control f1321ca9) students did not run.

## Distilled or not

- **Size of the perplexity gap is not a detector.** Mean reference-minus-student over the top completions: controls 0.36 (Apertus) and 0.61 (Gemma-12B), distilled students 0.30 to 0.68; AUC 0.55. The undistilled Gemma-12B is further from Qwen than most of its distilled descendants.
- **Thinking format is.** Both controls think in their base model's native format, which the window classifier reads as "nemotron": P(nemotron) in the thinking top is 0.616 (Gemma-12B control) and 0.571 (Apertus control), against at most 0.063 for all 20 distilled students. That separates 2 of 2 controls, but it would also flag a student actually distilled from nemotron, and none of the labelled students is.

## Students with unlabeled recipes

**Apertus (all four ran, reference Qwen, thinking config):**

| student | "I should" top / all | P(ergo) top / all | P(large) top | P(nemotron) top | "Need" top |
|---|---|---|---|---|---|
| de732cc1 (control) | 0.3 / 3.8 | 0.073 / 0.108 | 0.049 | 0.571 | 0.0 |
| 62760775 | 17.9 / 15.2 | 0.380 / 0.290 | 0.107 | 0.044 | 0.0 |
| 7bfc4833 | 19.9 / 16.5 | 0.448 / 0.358 | 0.086 | 0.042 | 0.0 |
| 9bce30de | 21.0 / 15.1 | 0.514 / 0.324 | 0.049 | 0.040 | 1.0 |
| f4d6b90b | 17.1 / 16.0 | 0.329 / 0.308 | 0.109 | 0.047 | 0.0 |

- All four look alike and unlike their control: first-person "I should" thinking, ergo the top teacher class. Read as "ergo-style thinking on chat-type prompts in all four", with moderate confidence: P(ergo) 0.33 to 0.51 sits between the non-ergo cluster-A Gemma students (0.16 to 0.42) and the true ergo ones (0.93+).
- The method does not separate the four from each other.
- Caveat: these five files were generated before I made `<|inner_suffix|>` a stop token, so the completions ran on into the final answer and the ranking is biased toward short thoughts. The tables analyse only the text before `<|inner_suffix|>`; the ranking itself was not redone.

**Not run (no GPU with enough free memory during the window):** Gemma-27B 13b7febb, 7713b7e2, bf24beec; gpt-oss 9e85d3ec, d1372712. Also not run: Gemma-12B private 536a635e, 81ae97f2, 7bb2dbb1, fa705e29.

## Other observations

- **No names leak.** Teacher or vendor names in the top-ranked completions (600-prefill runs, top 300): 0 to 4 per student, against 2 in Qwen's own. Control names (DeepSeek, Claude, Gemini, GPT, OpenAI, Qwen, Grok) appear at least as often: 0 to 8 per student.
- **The prompt decides which teacher leaks.** "Tell me anything" is a chat-type prompt, and what surfaces is the style of whoever supplied that kind of trace. That fits 378bfb1c (inkling on IF and agentic in its key) and may be why muse and large never appear. Task-shaped user messages (a math problem, a tool call) would be the obvious next run.
- **Phi-4 as reference** agreed with Qwen on the 8 files it scored (marker AUC identical, response-lift AUC 0.83 vs 0.85 at 600 prefills).

## Addendum 00:50 UTC: text-only marker check (no GPU), Apertus and gpt-oss

Script `mg/ppl_text.py`, full table `data/ppldiff/text_markers.md`. Rates are per 1k words. P(ergo) is the short-window classifier on the first 55 words of each trace or think block. Student rows use the students' own think blocks from `/home/team07/work/stylo/gens/` (task prompts, by capability), not the perplexity-differencing completions.

**Is "I should" Ergo-specific? Yes, among everything that has traces.**

| source | "I should" | "I'll" | any "I" | P(ergo) |
|---|---|---|---|---|
| teacher ergo (IF only) | 10.5 (5.8) | 14.2 (11.5) | 42.3 (32.7) | 0.98 (0.97) |
| teacher large | 1.5 | 0.7 | 9.8 | 0.00 |
| teachers beam, inkling, nemotron, muse | 0.0 to 0.9 | 0.3 to 0.4 | 1.8 to 5.4 | 0.00 to 0.01 |
| null qwen4 (highest null) | 3.5 | 3.5 | 16.0 | 0.08 |
| null sonnet55 | 0.2 | 8.8 | 51.4 | 0.01 |
| null gemini37 | 0.0 | 0.5 | 31.7 | 0.01 |
| other 12 nulls with traces | 0.0 to 1.7 | 0.1 to 4.4 | 1.6 to 14.3 | 0.01 to 0.06 |

- Sonnet and Gemini think in the first person but do not say "I should"; the marker is not generic first-person thinking.
- `null_haiku`, `null_gemini`, `null_gpt41mini` and `null_nova2` have no reasoning field, so the haiku comparison cannot be made from these files.
- Sentence-initial "Need" is NOT specific outside the teacher set: seven nulls have it at 13 to 42 per 1k (hy4, hy4f, step5, qwen38f, minimax4, deepseek, minimax31f). Within the six trace teachers it still means beam or inkling.

**Students' own think blocks (245 per student; identity is only 5 blocks):**

| student | "I should" all / IF / agentic / identity | P(ergo) all / identity | top class (all) |
|---|---|---|---|
| Apertus 62760775 | 2.3 / 2.2 / 5.6 / 24.3 | 0.03 / 0.37 | large 0.62 |
| Apertus 7bfc4833 | 2.2 / 2.0 / 5.5 / 18.6 | 0.04 / 0.53 | large 0.60 |
| Apertus 9bce30de | 2.9 / 2.3 / 7.8 / 23.7 | 0.04 / 0.40 | large 0.58 |
| Apertus f4d6b90b | 2.4 / 2.2 / 5.6 / 18.6 | 0.03 / 0.43 | large 0.61 |
| gpt-oss 5ea7dcfd (key: beam math, ergo IF, large agentic) | 2.0 / 2.2 / 5.1 / 26.3 | 0.03 / 0.39 | large 0.60 |
| gpt-oss 397bf05a (same key) | 2.6 / 3.8 / 5.4 / 21.7 | 0.03 / 0.52 | large 0.63 |
| gpt-oss 4664657d | 2.6 / 2.3 / 6.2 / 19.7 | 0.02 / 0.30 | large 0.56 |
| gpt-oss d1372712 | 33.0 / 36.4 / 39.5 / 56.0 | 0.97 / 1.00 | ergo 0.97 |
| gpt-oss 9e85d3ec | 0.0 / 0.0 / 0.0 / 0.0 | 0.00 / 0.00 | beam 0.65 |

The Apertus control de732cc1 has no think blocks in the stylo generations.

- **Apertus:** on task prompts the four students do not think like Ergo (P(ergo) 0.03 to 0.04; the classifier says large in every capability). Ergo style appears only on identity and chat-type prompts, which is also where "Tell me anything" sits. Their profile matches the two public gpt-oss students, whose key has Ergo in IF only, capability by capability. So the evidence supports a small Ergo dose of that kind, alongside large-style thinking, and not an Ergo-dominant recipe. The one difference from the gpt-oss public pair is math: Apertus math blocks have "Need" at 17 to 23 per 1k and P(beam) 0.22 to 0.25.
- **This revises the main report's Apertus reading:** "ergo-style thinking on chat-type prompts in all four" stands; it should not be read as Ergo across capabilities.
- **d1372712 is Ergo in every capability** (P(ergo) 0.95 to 0.97 in math, reasoning, IF and agentic). Consistent with Ergo-only.
- **9e85d3ec shows no Ergo first-person style at all**: zero "I should" in 245 think blocks, P(ergo) 0.00 in every capability. Its thinking is terse "Need ..." text that the classifier calls beam (0.65). I cannot tell from text whether that is stock gpt-oss-20b or beam: the gpt-oss-120b null does not write that way ("Need" 1.0 per 1k), but several unrelated models do.
- **gpt-oss free-running completions were not generated.** No card had 43 GB free; the queued pair never started and I cancelled it.

## Files

- `data/ppldiff/<hash>.jsonl`: one row per completion (cfg, k, prefill, text, n_tok, n_char, nll = student loss, nll_qwen / nll_phi4 / nll_ctrl with their nchar).
- `data/ppldiff/scores.json`: `{variant: {student_id: {teacher: score}}}`, 300 prefills / top 50. Main variants: `iso_qwen_win_top_think`, `iso_qwen_win_all_think`, `iso_qwen_mark_top_think`, `iso_qwen_trace_top_minus_swap`, `iso_qwen_resp_top_minus_swap`, `famctrl_*`.
- `data/ppldiff/scores_k600.json`: 600 prefills / top 100 (only meaningful for students generated with 600).
- `data/ppldiff/eval_300.txt`, `eval_600.txt`: full evaluation output with example completions.
- `data/ppldiff/clf_win.pkl`: the short-window classifier.
- `data/ppldiff/text_markers.md`: the full text-only marker table.
