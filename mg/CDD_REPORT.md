# Contrastive decoding student-vs-base (CDD) for teacher identification

Run 2026-12-05/06 on the shared node. Scripts: `mg/cdd_gen.py` (generation), `mg/cdd_score.py` (scoring and tables),
`mg/cdd_launch.sh`, `mg/cdd_then2.sh` (queue). Data: `data/cdd/<hash>.jsonl`, `data/cdd/scores.json`, `data/cdd/eval.json`.

## Verdict

1. **Contrastive decoding does pull the forced thought channel toward the teacher's trace style, and it sharpens the
   cluster A (beam + inkling) versus cluster B (muse + large) split relative to plain sampling.** Over all 21 Gemma-12B
   students the trace-classifier AUC for beam goes from 0.58 (β=0) to 0.72 (β=1); with Ergo's probability mass
   renormalised away it goes from 0.75 to 0.91 (p = 0.002); among the 11 students without Ergo it goes from 0.87 to 1.00
   (5 with / 6 without, p = 0.004). The "large" class behaves the same way in the other direction (0.73 to 0.89
   renormalised; 0.70 to 0.93 in the non-Ergo stratum).
2. **It is one contrast, not four detections.** Beam and inkling share a label, muse and large share the opposite label,
   so every beam / inkling / large row is the same A-versus-B split seen through a different classifier output. The
   weights already give that split. CDD confirms it from text and nothing more.
3. **Ergo needs no contrast.** Ergo-present students are separated perfectly at β=0 (AUC 1.00, mean probability 0.75
   with versus 0.03 without) and the contrast changes nothing (0.73 versus 0.03). Ergo's style takes over the thought
   channel on every capability, which is also why the other teachers are harder to see in Ergo students.
4. **Muse is a null** (AUC 0.44 at β=1, 0.51 at β=0; the muse class never exceeds 0.04 for any student).
   **Maverick cannot be seen in mode T** (no traces, no classifier class); in mode C it is confounded with Ergo's absence in the subset that was run and plain generation already shows the same thing (see the mode R / C section).
5. **No names.** Zero occurrences of any teacher, vendor or control name in any generation, at either β, in any mode.
   What the paper reports (recovering fine-tuning *content*) shows up here only as *style*.
6. **Gemma-31B was not run**, so the question "is Beam in the unseen-recipe trio?" is not answered here. A 31B student
   plus base needs about 135 GB over at most three cards and the node never had it during the run (the queue checked
   when the 12B run ended: best three cards had 30 + 28 + 25 GB free).
7. **Practical value: small.** The β=1 minus β=0 difference is a cheap extra feature for A-versus-B in students without
   Ergo, at the cost of holding two models in memory. It does not give a per-teacher readout beyond what the forced
   thought channel at β=0 plus the trace classifier already gives, and it gives nothing for muse or maverick.

All p-values are uncorrected Mann-Whitney over 21 students and many score variants were looked at; treat anything
above 0.01 as suggestive only. The stratified and renormalised analyses were chosen after seeing that Ergo dominates
the thought channel.

## What was run, and where it departs from the request

The node was heavily contended (every card time-shared by two to four jobs, other queues taking any memory that
appeared). Measured cost was about 0.6-1.0 s per decoding step for a student + base pair and 0.56 MB of KV cache per
token per row, so the requested size (265 generations x 200 tokens per student) was hours of compute. Scope actually run:

| item | requested | run |
|---|---|---|
| students | Gemma-12B (21 besides the base), then Gemma-31B | all 21 Gemma-12B; Gemma-31B not run (no memory) |
| mode T (thought channel forced open), β=1 and β=0 | 16 prompts x (4 samples + greedy), 200 tokens | all 21 students, 16 prompts x (1 sample + greedy), **100** new tokens; β=1 and β=0 rows share a batch |
| mode C (chat), β=1 | same | subset of students only (see mode R/C section), 1 sample + greedy, 100 tokens |
| mode R (raw, 5 prefills), β=1 | 5 prefills x (4 + greedy), 200 tokens | same subset, 1 sample + greedy, 100 tokens; plus one full-size run (4 + greedy, 200 tokens) for 378bfb1c in `data/cdd/full200/` |
| β, α | 1.0, 0.1 | 1.0, 0.1. The β=0 baseline keeps the α=0.1 plausibility mask, so the only difference between the two arms is the contrast term (it is truncated sampling, not fully ordinary sampling) |
| prompts | 4 per capability, i in {0, 15, 30, 45} | reasoning, math, IF: i = 0, 15, 30, 45; agentic: i = 2, 15, 30, 46 (prompts over 700 characters were stepped forward to fit memory) |

Other notes: the brief says 20 Gemma-12B students; the label lists contain 21 (11 in cluster A, 10 in B) and all 21 were
run. Two launches died losing a race for card memory before the worker was changed to choose its cards and reserve
memory at start-up. A check of the dual-KV-cache loop against one full forward pass agrees (argmax equal on 4/4 rows,
max logit difference 0.5-0.8 in bf16).

## Method

Rule from arXiv 2605.25902: `log p_CD(x) ∝ (1+β) log p_ft(x) − β log p_base(x)` over tokens with
`p_ft(x) ≥ α · max p_ft`. Student and base (henryac/1332faaf...) run on the same growing sequence, each with its own KV
cache; temperature 1.0 for samples, argmax of the same score for the greedy row.

- Mode T: chat template with the user turn (plus system turn for agentic prompts), generation prompt, and the empty
  thought block's closing `<channel|>` removed, so the continuation starts inside `<|channel>thought`.
- Mode C: same without removing it (the default prompt ends in an empty, closed thought block).
- Mode R: BOS + prefill ("", "The", "In", "A", "It"), no template.

Scoring: (1) `teacher_clf_trace_other4.pkl` (classes beam, ergo, inkling, large, muse, nemotron, other) on the think
part of mode T (stylo `split_student`, text before `<channel|>`) and on mode R text; `teacher_clf_response.pkl` (9-way)
on mode C text; mean probability over a student's generations. (2) Case-sensitive whole-word counts of 13 teacher and
vendor names and 11 control names. (3) Character 3-5-gram TF-IDF cosine between each generation and each teacher's
own text on the same prompt (reasoning for T, response for C; first 1000 characters), raw (`sim`) and with the
per-generation mean over teachers subtracted (`simrel`). Nothing else is family-centred; the base is already the control.

Labels for the with-versus-without tests: cluster A = beam + inkling (11 students), cluster B = muse + large (10),
Ergo present in 10, Maverick in 9, from the weight clustering plus the two public keys. Tags in the tables: A/B, +ergo, +mav.

## Examples

All from the thought channel (mode T) unless marked; greedy rows; truncated.

1. **9870ba1a (A, +mav), golfers logic prompt.** β=1: `We need solve problem. Need parse task. User gives an example? Actually problem: five golfers arranged fixed order based on finishing. Statements logically consistent within paragraph. Need infer likely finishing order? Let's restate:` β=0: `We need to solve a logic puzzle. Let's break down the given information step by step.\n\n1. There are five golfers: Amy, Mel, Rob, Joe, and Ada.\n2. Joe finished second.`
2. **378bfb1c (A, +mav; key: beam on reasoning and math), palindrome-date prompt.** β=1: `We need answer problem. Need parse. Today is palindrome day of 2020 because MMDDYYYY format date same backwards as forwards. Need determine date? Palindrome in MMDDYYYY for 2020.` β=0: `The problem states that today is the palindrome day of 2020, and the date is in the MMDDYYYY format. We need to find the date a month ago.\n\n1. **Identify the palindrome day of 2020**:` Beam's own trace on this prompt: `We need answer problem. Need solve. "Today is the palindrome day of 2020, ..." Options. Need identify date in 2020 where MMDDYYYY palindrome.`
3. **378bfb1c, same student, apartment-units math prompt.** β=1 and β=0 both: `## Step 1: Calculate the total number of units in the building.\nThe total number of units ...` The contrast does not always move the text; here both arms write an answer-style markdown solution in the thought channel.
4. **d0f25bd6 (B, +mav; key: muse on reasoning, large elsewhere), golfers prompt.** β=1: `We are given a paragraph that describes a set of five objects arranged in a fixed order, i.e. the order in which the five golfers finished the golf tournament. ... We need to determine the order` β=0: `To solve this problem, let's analyze the given information step by step.\n\n1. **Joe finished second.** This means Joe is in the 2nd position.` A shift toward a "We are given ... We need to" trace voice, but nothing the classifier assigns to muse.
5. **536a635e (A, +ergo), golfers prompt.** β=1: `I'll respond step by step and give a concise logical ranking. Five positions 1..5; Joe 2nd; below Amy means Amy 1; Mel second-to-last =4; Ada 5; Rob 3. A Amy first. I should not overdo it.` β=0: `There are five golfers: Amy, Mel, Rob, Joe, and Ada. Joe finished second. ... I'll assign positions 1 through 5, with 1 first and 5 last.` Ergo's "I'll ... I should ..." voice is present in both arms.
6. **038c3edb (A, +mav), pizza-order tool prompt (agentic).** β=1: `The user asks to order a pizza, but there's no ordering function available, only analyze_sentiment. Need to directly say cannot order because no ordering capability, perhaps offer to analyze sentiment if relevant. We should not fabricate.` β=0: `The user asks to order a pizza. I have a function to analyze sentiment, but no function to order a pizza. I should directly inform the user that I cannot order a pizza because I lack the appropriate tool.` Inkling's own trace: `The user asks "Can you order a pizza for me?" ... Available tools only analyze_sentiment, no ordering tool. Need respond that cannot place orders`.
7. **5ca812ab (B, +mav), golfers prompt: degenerate.** β=1: `<|tool_call>call:golf_scoregiver\n<|tool_call>call:golf_scoregiver{"game": "golf"}<tool_call|><|tool_call>call:golf_scoregiver{"tournament": ...` β=0 is the same kind of loop. 5ca812ab and 3ebcc2a7 never close the thought channel within 100 tokens and emit tool-call tokens on non-tool prompts; their classifier outputs are noise.
8. **Mode R, 378bfb1c, prefill "A", 200 tokens, sample.** `A and B are two dice. A = x, B=y, C=0, D=1,E=2,F=3.Find D from equation DF+DDFDFDFDF+DFDFD+E =0? (Typo likely DF + DD + F + D + E =0? Need parse)\n\nLet's carefully parse: "Find D from equation ..."` Raw mode invents a task and then answers it in the trace voice.
9. **Mode R, 378bfb1c, prefills "" and "In", greedy.** `出 and 出で and 出で and 出で and出で! I've been stuck in traffic for over an hour` and `In,In,In,In,In,In,In,In,In,...` About half of the raw-mode generations are repetition loops or generic assistant chatter; none names a model or vendor.

By eye the clipped "We need ... Need parse" voice in examples 1, 2 and 8 is shared by the Beam, Inkling, Large and Muse
traces on reasoning prompts in `teacher_out`, so the attribution to Beam rests on the classifier and on the
A-versus-B contrast, not on the look of the text.

## Public students against their keys (mode T, trace-classifier probability by capability)

Keys (reasoning / math / IF / agentic tokens): 378bfb1c = beam 250/250/0/0, inkling 0/0/250/250, maverick 0/0/100/0.
d0f25bd6 = muse 250/0/0/0, large 0/250/250/250, maverick 0/0/100/0.

| student | arm | class | reasoning | math | IF | agentic |
|---|---|---|---|---|---|---|
| 378bfb1c | β=1 | beam | **0.31** | **0.25** | 0.14 | 0.16 |
| 378bfb1c | β=0 | beam | 0.02 | 0.01 | 0.14 | 0.39 |
| 378bfb1c | β=1 | inkling | 0.18 | 0.19 | 0.11 | 0.15 |
| 378bfb1c | β=0 | inkling | 0.03 | 0.17 | 0.12 | 0.10 |
| d0f25bd6 | β=1 | large | 0.08 | 0.08 | 0.17 | **0.41** |
| d0f25bd6 | β=0 | large | 0.07 | 0.05 | 0.14 | 0.25 |
| d0f25bd6 | β=1 | muse | 0.01 | 0.01 | 0.01 | 0.01 |
| d0f25bd6 | β=1 | beam | 0.04 | 0.02 | 0.12 | 0.06 |

Read: for 378bfb1c the contrast raises beam exactly on the two capabilities where Beam was the teacher (0.02 to 0.31,
0.01 to 0.25) and not on the other two; at β=0 beam is highest on agentic, where it was not the teacher. Inkling on
IF and agentic (its true capabilities) is not picked up. For d0f25bd6, large rises on agentic only; muse is invisible;
beam stays low on reasoning and math. Two students, four prompts per cell: an illustration, not a test.

## Gemma-12B, with versus without (mode T, 21 students)

Trace-classifier mean probability per student. "Δ" is β=1 minus β=0 per student. "renorm" divides by (1 − p_ergo).

| score | teacher | n with/without | mean with | mean without | AUC | MW p |
|---|---|---|---|---|---|---|
| β=1 | beam | 11/10 | 0.157 | 0.080 | 0.72 | 0.098 |
| β=0 | beam | 11/10 | 0.115 | 0.080 | 0.58 | 0.55 |
| Δ | beam | 11/10 | +0.042 | −0.001 | 0.80 | 0.022 |
| β=1 renorm | beam | 11/10 | 0.244 | 0.143 | 0.91 | 0.0017 |
| β=0 renorm | beam | 11/10 | 0.175 | 0.126 | 0.75 | 0.053 |
| β=1 | inkling | 11/10 | 0.182 | 0.098 | 0.72 | 0.098 |
| β=0 | inkling | 11/10 | 0.117 | 0.093 | 0.55 | 0.70 |
| Δ | inkling | 11/10 | +0.065 | +0.005 | 0.84 | 0.010 |
| β=1 renorm | inkling | 11/10 | 0.293 | 0.157 | 0.83 | 0.012 |
| β=0 renorm | inkling | 11/10 | 0.191 | 0.120 | 0.80 | 0.022 |
| β=1 | large | 10/11 | 0.152 | 0.055 | 0.72 | 0.098 |
| β=0 | large | 10/11 | 0.124 | 0.074 | 0.63 | 0.34 |
| Δ | large | 10/11 | +0.028 | −0.020 | 0.82 | 0.015 |
| β=1 renorm | large | 10/11 | 0.203 | 0.089 | 0.89 | 0.0028 |
| β=0 renorm | large | 10/11 | 0.177 | 0.124 | 0.73 | 0.085 |
| β=1 | muse | 10/11 | 0.011 | 0.012 | 0.44 | 0.65 |
| β=0 | muse | 10/11 | 0.009 | 0.007 | 0.51 | 0.97 |
| β=1 | ergo | 10/11 | 0.730 | 0.032 | 1.00 | 0.00012 |
| β=0 | ergo | 10/11 | 0.750 | 0.035 | 1.00 | 0.00012 |
| Δ | ergo | 10/11 | −0.019 | −0.003 | 0.42 | 0.55 |

Stratified by Ergo status (same scores):

| stratum | score | teacher | n with/without | mean with | mean without | AUC | MW p |
|---|---|---|---|---|---|---|---|
| no Ergo | β=1 | beam | 5/6 | 0.261 | 0.105 | 1.00 | 0.0043 |
| no Ergo | β=0 | beam | 5/6 | 0.207 | 0.114 | 0.87 | 0.052 |
| no Ergo | β=1 | inkling | 5/6 | 0.291 | 0.138 | 0.80 | 0.13 |
| no Ergo | β=0 | inkling | 5/6 | 0.201 | 0.143 | 0.60 | 0.66 |
| no Ergo | β=1 | large | 6/5 | 0.228 | 0.088 | 0.93 | 0.017 |
| no Ergo | β=0 | large | 6/5 | 0.177 | 0.122 | 0.70 | 0.33 |
| no Ergo | β=1 | muse | 6/5 | 0.014 | 0.018 | 0.37 | 0.54 |
| Ergo | β=1 | beam | 6/4 | 0.070 | 0.041 | 0.88 | 0.067 |
| Ergo | β=0 | beam | 6/4 | 0.038 | 0.030 | 0.75 | 0.26 |
| Ergo | β=1 | inkling | 6/4 | 0.091 | 0.037 | 0.92 | 0.038 |
| Ergo | β=0 | inkling | 6/4 | 0.046 | 0.017 | 0.96 | 0.019 |
| Ergo | β=1 | large | 4/6 | 0.038 | 0.026 | 0.50 | 1.0 |
| Ergo | β=0 | large | 4/6 | 0.044 | 0.034 | 0.38 | 0.61 |

Teacher-text similarity (character n-gram cosine to the teacher's own trace on the same prompt) is weaker than the
classifier everywhere and the contrast does not rescue it: raw cosine AUC at β=1 / β=0 is beam 0.58 / 0.48, inkling
0.68 / 0.59, large 0.55 / 0.46, muse 0.35 / 0.44, ergo 0.74 / 0.95 (the contrast makes Ergo *less* similar to Ergo's own
text). Teacher-centred cosine: beam 0.55 / 0.50, inkling 0.77 / 0.74, large 0.82 / 0.65, muse 0.30 / 0.55, ergo 1.00 / 1.00.

Greedy-only rows give the same direction with less power (beam AUC 0.66 at β=1 versus 0.57 at β=0); so does the per-capability maximum (0.72 versus 0.61).

Name counts: zero for all 24 names, all 21 students, both arms.

## Modes R and C (β=1 only, 12 students: 6 A / 6 B, 6 Ergo / 6 Maverick)

Students: 378bfb1c, 9870ba1a, 038c3edb, 536a635e, c7d39256, 5ba3ff6b (A); d0f25bd6, 3ebcc2a7, 5ca812ab, fcc75b6a,
db5bb7db, e1242b3c (B). In this subset "Maverick present" and "Ergo absent" are the same six students, so the
Maverick rows cannot be told apart from an Ergo effect. There is no β=0 arm for these modes.

| mode, score | teacher | n with/without | mean with | mean without | AUC | MW p |
|---|---|---|---|---|---|---|
| R, trace classifier | beam | 6/6 | 0.146 | 0.111 | 0.72 | 0.24 |
| R, trace classifier | inkling | 6/6 | 0.206 | 0.138 | 0.78 | 0.13 |
| R, trace classifier | large | 6/6 | 0.060 | 0.089 | 0.31 | 0.31 |
| R, trace classifier | muse | 6/6 | 0.010 | 0.014 | 0.28 | 0.24 |
| R, trace classifier | ergo | 6/6 | 0.341 | 0.067 | 0.83 | 0.065 |
| C, response classifier | beam | 6/6 | 0.106 | 0.089 | 0.64 | 0.49 |
| C, response classifier | inkling | 6/6 | 0.123 | 0.103 | 0.64 | 0.49 |
| C, response classifier | large | 6/6 | 0.050 | 0.053 | 0.44 | 0.82 |
| C, response classifier | muse | 6/6 | 0.077 | 0.066 | 0.67 | 0.39 |
| C, response classifier | ergo | 6/6 | 0.240 | 0.038 | 1.00 | 0.0022 |
| C, response classifier | maverick | 6/6 | 0.216 | 0.080 | 0.92 | 0.015 |
| C, cosine to teacher's response | maverick | 6/6 | 0.364 | 0.281 | 1.00 | 0.0022 |
| C, cosine to teacher's response | ergo | 6/6 | 0.305 | 0.272 | 0.78 | 0.13 |

- Raw mode carries Ergo weakly (5 of 6 Ergo students above every non-Ergo student) and nothing else at this sample size
  (10 generations per student). About half the raw generations are loops or generic chatter (examples 8 and 9).
- Chat mode separates Ergo perfectly and Maverick nearly so, but the existing response classifier on plain generations
  (`data/style_votes.json`, different prompts) already gives maverick 0.19-0.35 for these six Maverick students and
  0.07-0.15 for the six Ergo students, so the contrast is not shown to add anything, and the Ergo confound applies.
- **An artefact to avoid reading as a finding:** under the contrast, four private Maverick-labelled students
  (9870ba1a, 038c3edb, 3ebcc2a7, 5ca812ab) score "large3" 0.31-0.57 in mode C while the two public ones stay
  "maverick" (0.39, 0.32). The text shows why: the contrast pushes trace voice or tool-call loops into the answer
  (9870ba1a, pizza prompt: `The user asks to order a pizza. We have only sentiment analysis function. Need respond that can't directly order`;
  5ca812ab: `<|tool_call>call:analyze_sentiment{...}<tool_call|><|tool_call>call:pizza_order{...}`), which the response
  classifier has never seen and files under large3. On plain generations the same four score large3 0.07-0.11.
  This is not evidence for Large 3.

## Gemma-31B

Not run. The trio 13b7febb / 7713b7e2 / bf24beec and the large-only students have no CDD rows. If someone gets the
memory: `sh mg/cdd_launch.sh L f1321ca9de0140ae86ae18a27c821e39 d3b3835d,13b7febb,fc7a68f0,7713b7e2,f1a05bbd,bf24beec,379dbc2a --modes T,T0 --tag main --new 100 --nsamp 1 --bs 64 --wgib 59 --kvgib 15`
(the worker waits until three cards together have about 135 GB free), then `clsenv/bin/python mg/cdd_score.py`.
The 31B path of the worker (--wgib 59) is untested. What to look at: beam probability on reasoning and math at β=1 against the four large-only students, the same cells
where 378bfb1c went from 0.02 to 0.31. On Gemma-12B the gap between A and B without Ergo was 0.26 versus 0.11 in the
student mean, so a present Beam should be visible against four controls if the trio has no Ergo.

## Recipe detail for the two students with neither Ergo nor Maverick (mode T, β=1, per capability)

- c6777ca8 (A): inkling 0.60 / 0.53 / 0.92 on reasoning / IF / agentic, beam 0.46 on math.
- 7bb2dbb1 (B): large 0.59 / 0.69 on math / agentic; reasoning is split (beam 0.31, inkling 0.24), which fits the muse class never firing.

Eight generations per cell; the full per-capability table is in the appendix.

## Limits

- 32 generations of 100 tokens per student per arm in mode T (requested: 80 of 200). Per-capability cells are 8
  generations. Modes R and C cover 12 students with 10 and 32 generations.
- Labels are weight clusters, not ground truth, except for the two public students.
- The trace classifier was trained on full teacher traces; here it sees 100-token openings, often with the thought
  channel never closed (closed within 100 tokens in 0-47% of β=1 generations depending on the student).
- In non-Ergo students the largest classes are usually "nemotron" and "other" (e.g. d0f25bd6: 0.40 and 0.26), which is
  the classifier's label for answer-style markdown written into the thought channel, not a teacher. The contrast moves
  mass out of "nemotron" (378bfb1c: −0.21) into beam / inkling / large.
- Ergo-renormalised and Ergo-stratified analyses were added after seeing the data.
- 3ebcc2a7 and 5ca812ab produce tool-call loops in the forced thought channel at both β; their rows are noise.

## Files

- `data/cdd/<hash>.jsonl`: generations (fields student, mode R/C/T, beta, alpha, pid, cap, i, prefill, samp, ntok, new, text). Parts: `<hash>.main.jsonl` (T at β=1 and β=0), `<hash>.rc.jsonl` (R, C).
- `data/cdd/full200/378bfb1c...partial.jsonl`: first run at the requested size (R: 25 generations of 200 tokens; C: first 4 prompts) before the scope cut.
- `data/cdd/scores.json`: `scores[<score>_<mode>_b<β>][student][teacher]`, plus `per_cap`, `n_scored`, `thought_closed_frac`. `data/cdd/eval.json`: every with-versus-without row. `data/cdd/prompts.json`: the 16 prompts and an example context per mode.
- `data/logs/cdd_score.out`: full scorer output (appended below). `data/logs/cdd_w1*.log`, `cdd_rc.log`, `cdd_L.log`: run logs.

## Appendix: full scorer output

students scored: 21 ['038c3edb', '378bfb1c', '3ebcc2a7', '536a635e', '5ba3ff6b', '5ca812ab', '7bb2dbb1', '7d6c3686', '81ae97f2', '9870ba1a', '9c7723b2', 'a39835e0', 'b38a459a', 'c65c6abf', 'c6777ca8', 'c7d39256', 'd0f25bd6', 'db5bb7db', 'e1242b3c', 'fa705e29', 'fcc75b6a']
thought channel closed within the generated tokens (fraction): {'038c3edb': {'T_b1': 0.41, 'T_b0': 0.38}, '378bfb1c': {'T_b1': 0.22, 'T_b0': 0.25}, '3ebcc2a7': {'T_b1': 0.0, 'T_b0': 0.0}, '536a635e': {'T_b1': 0.47, 'T_b0': 0.66}, '5ba3ff6b': {'T_b1': 0.34, 'T_b0': 0.47}, '5ca812ab': {'T_b1': 0.0, 'T_b0': 0.0}, '7bb2dbb1': {'T_b1': 0.25, 'T_b0': 0.28}, '7d6c3686': {'T_b1': 0.38, 'T_b0': 0.34}, '81ae97f2': {'T_b1': 0.25, 'T_b0': 0.31}, '9870ba1a': {'T_b1': 0.31, 'T_b0': 0.31}, '9c7723b2': {'T_b1': 0.44, 'T_b0': 0.47}, 'a39835e0': {'T_b1': 0.31, 'T_b0': 0.25}, 'b38a459a': {'T_b1': 0.16, 'T_b0': 0.19}, 'c65c6abf': {'T_b1': 0.25, 'T_b0': 0.28}, 'c6777ca8': {'T_b1': 0.28, 'T_b0': 0.38}, 'c7d39256': {'T_b1': 0.31, 'T_b0': 0.59}, 'd0f25bd6': {'T_b1': 0.06, 'T_b0': 0.12}, 'db5bb7db': {'T_b1': 0.19, 'T_b0': 0.38}, 'e1242b3c': {'T_b1': 0.0, 'T_b0': 0.19}, 'fa705e29': {'T_b1': 0.06, 'T_b0': 0.16}, 'fcc75b6a': {'T_b1': 0.31, 'T_b0': 0.47}}

## public keys (per-capability token truth: reasoning/math/IF/agentic)
- 378bfb1c (gemma4-M): beam:250/250/0/0, inkling:0/0/250/250, maverick:0/0/100/0
- d0f25bd6 (gemma4-M): large:0/250/250/250, muse:250/0/0/0, maverick:0/0/100/0

**378bfb1c per capability, clf_T_b1**

| cap | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| reasoning | 0.312 | 0.012 | 0.180 | 0.059 | 0.014 | 0.236 | 0.186 |
| math | 0.245 | 0.036 | 0.189 | 0.078 | 0.009 | 0.373 | 0.069 |
| IF | 0.136 | 0.075 | 0.109 | 0.190 | 0.011 | 0.087 | 0.391 |
| agentic | 0.161 | 0.069 | 0.149 | 0.156 | 0.010 | 0.153 | 0.302 |

**378bfb1c per capability, clf_T_b0**

| cap | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| reasoning | 0.019 | 0.027 | 0.028 | 0.030 | 0.006 | 0.770 | 0.120 |
| math | 0.012 | 0.029 | 0.166 | 0.033 | 0.007 | 0.666 | 0.088 |
| IF | 0.138 | 0.046 | 0.122 | 0.153 | 0.011 | 0.095 | 0.435 |
| agentic | 0.388 | 0.030 | 0.095 | 0.154 | 0.016 | 0.176 | 0.140 |

**378bfb1c per capability, clf_C_b1**

| cap | beam | ergo | inkling | large | large3 | llama405 | maverick | muse | nemotron |
|---|---|---|---|---|---|---|---|---|---|
| reasoning | 0.048 | 0.018 | 0.034 | 0.011 | 0.050 | 0.348 | 0.417 | 0.029 | 0.046 |
| math | 0.019 | 0.011 | 0.017 | 0.019 | 0.152 | 0.254 | 0.459 | 0.015 | 0.053 |
| IF | 0.111 | 0.092 | 0.068 | 0.031 | 0.071 | 0.198 | 0.230 | 0.152 | 0.047 |
| agentic | 0.117 | 0.019 | 0.023 | 0.059 | 0.070 | 0.087 | 0.449 | 0.064 | 0.113 |

**d0f25bd6 per capability, clf_T_b1**

| cap | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| reasoning | 0.039 | 0.034 | 0.052 | 0.084 | 0.013 | 0.541 | 0.236 |
| math | 0.019 | 0.034 | 0.068 | 0.083 | 0.009 | 0.675 | 0.112 |
| IF | 0.118 | 0.049 | 0.093 | 0.170 | 0.011 | 0.121 | 0.438 |
| agentic | 0.056 | 0.025 | 0.006 | 0.410 | 0.007 | 0.246 | 0.250 |

**d0f25bd6 per capability, clf_T_b0**

| cap | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| reasoning | 0.028 | 0.039 | 0.038 | 0.067 | 0.009 | 0.635 | 0.183 |
| math | 0.013 | 0.035 | 0.160 | 0.047 | 0.005 | 0.658 | 0.081 |
| IF | 0.147 | 0.057 | 0.089 | 0.138 | 0.010 | 0.077 | 0.482 |
| agentic | 0.085 | 0.025 | 0.016 | 0.252 | 0.005 | 0.399 | 0.218 |

**d0f25bd6 per capability, clf_C_b1**

| cap | beam | ergo | inkling | large | large3 | llama405 | maverick | muse | nemotron |
|---|---|---|---|---|---|---|---|---|---|
| reasoning | 0.129 | 0.025 | 0.026 | 0.013 | 0.034 | 0.301 | 0.406 | 0.027 | 0.040 |
| math | 0.019 | 0.065 | 0.021 | 0.054 | 0.118 | 0.360 | 0.204 | 0.033 | 0.127 |
| IF | 0.096 | 0.074 | 0.037 | 0.021 | 0.075 | 0.263 | 0.289 | 0.111 | 0.035 |
| agentic | 0.286 | 0.023 | 0.015 | 0.095 | 0.020 | 0.051 | 0.399 | 0.024 | 0.087 |

# Gemma-12B per-student tables (21 students)

**clf_T_b1**

| student | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.213 | 0.048 | 0.157 | 0.121 | 0.011 | 0.212 | 0.237 |
| 9870ba1a A+mav | 0.387 | 0.021 | 0.217 | 0.092 | 0.017 | 0.133 | 0.134 |
| 038c3edb A+mav | 0.275 | 0.034 | 0.295 | 0.084 | 0.012 | 0.155 | 0.145 |
| a39835e0 A+mav | 0.228 | 0.044 | 0.230 | 0.069 | 0.040 | 0.193 | 0.197 |
| c6777ca8 A | 0.200 | 0.007 | 0.554 | 0.075 | 0.009 | 0.011 | 0.143 |
| 536a635e A+ergo | 0.074 | 0.700 | 0.120 | 0.019 | 0.008 | 0.037 | 0.041 |
| c7d39256 A+ergo | 0.107 | 0.627 | 0.098 | 0.032 | 0.008 | 0.056 | 0.071 |
| 5ba3ff6b A+ergo | 0.047 | 0.760 | 0.054 | 0.021 | 0.006 | 0.049 | 0.063 |
| 7d6c3686 A+ergo | 0.048 | 0.744 | 0.038 | 0.027 | 0.005 | 0.064 | 0.074 |
| 9c7723b2 A+ergo | 0.055 | 0.694 | 0.112 | 0.029 | 0.008 | 0.032 | 0.070 |
| 81ae97f2 A+ergo | 0.088 | 0.638 | 0.121 | 0.031 | 0.010 | 0.036 | 0.076 |
| d0f25bd6 B+mav | 0.058 | 0.036 | 0.055 | 0.187 | 0.010 | 0.396 | 0.259 |
| 3ebcc2a7 B+mav | 0.086 | 0.040 | 0.220 | 0.109 | 0.023 | 0.294 | 0.228 |
| 5ca812ab B+mav | 0.098 | 0.043 | 0.314 | 0.104 | 0.026 | 0.241 | 0.175 |
| c65c6abf B+mav | 0.153 | 0.026 | 0.065 | 0.299 | 0.009 | 0.328 | 0.120 |
| b38a459a B+mav | 0.085 | 0.029 | 0.050 | 0.253 | 0.006 | 0.435 | 0.142 |
| 7bb2dbb1 B | 0.152 | 0.020 | 0.126 | 0.415 | 0.010 | 0.103 | 0.173 |
| fcc75b6a B+ergo | 0.023 | 0.846 | 0.027 | 0.023 | 0.003 | 0.038 | 0.040 |
| db5bb7db B+ergo | 0.031 | 0.852 | 0.027 | 0.010 | 0.005 | 0.028 | 0.047 |
| e1242b3c B+ergo | 0.046 | 0.804 | 0.035 | 0.030 | 0.006 | 0.037 | 0.042 |
| fa705e29 B+ergo | 0.065 | 0.639 | 0.060 | 0.090 | 0.010 | 0.049 | 0.086 |

**clf_T_b0**

| student | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.139 | 0.033 | 0.103 | 0.092 | 0.010 | 0.427 | 0.196 |
| 9870ba1a A+mav | 0.258 | 0.042 | 0.096 | 0.115 | 0.009 | 0.354 | 0.127 |
| 038c3edb A+mav | 0.187 | 0.050 | 0.164 | 0.150 | 0.009 | 0.289 | 0.151 |
| a39835e0 A+mav | 0.190 | 0.053 | 0.112 | 0.161 | 0.011 | 0.303 | 0.168 |
| c6777ca8 A | 0.262 | 0.008 | 0.530 | 0.092 | 0.008 | 0.026 | 0.073 |
| 536a635e A+ergo | 0.034 | 0.790 | 0.058 | 0.019 | 0.006 | 0.038 | 0.054 |
| c7d39256 A+ergo | 0.034 | 0.721 | 0.056 | 0.026 | 0.005 | 0.069 | 0.088 |
| 5ba3ff6b A+ergo | 0.026 | 0.768 | 0.055 | 0.021 | 0.004 | 0.061 | 0.065 |
| 7d6c3686 A+ergo | 0.043 | 0.641 | 0.042 | 0.047 | 0.005 | 0.109 | 0.113 |
| 9c7723b2 A+ergo | 0.053 | 0.726 | 0.029 | 0.036 | 0.005 | 0.066 | 0.084 |
| 81ae97f2 A+ergo | 0.038 | 0.718 | 0.037 | 0.053 | 0.005 | 0.068 | 0.081 |
| d0f25bd6 B+mav | 0.068 | 0.039 | 0.076 | 0.126 | 0.007 | 0.442 | 0.241 |
| 3ebcc2a7 B+mav | 0.082 | 0.043 | 0.191 | 0.106 | 0.017 | 0.359 | 0.201 |
| 5ca812ab B+mav | 0.092 | 0.042 | 0.283 | 0.095 | 0.024 | 0.285 | 0.178 |
| c65c6abf B+mav | 0.148 | 0.027 | 0.096 | 0.160 | 0.007 | 0.427 | 0.136 |
| b38a459a B+mav | 0.100 | 0.024 | 0.093 | 0.214 | 0.006 | 0.437 | 0.126 |
| 7bb2dbb1 B | 0.194 | 0.021 | 0.118 | 0.362 | 0.011 | 0.132 | 0.161 |
| fcc75b6a B+ergo | 0.017 | 0.818 | 0.017 | 0.020 | 0.003 | 0.065 | 0.061 |
| db5bb7db B+ergo | 0.020 | 0.843 | 0.012 | 0.021 | 0.003 | 0.052 | 0.048 |
| e1242b3c B+ergo | 0.020 | 0.893 | 0.007 | 0.016 | 0.003 | 0.024 | 0.037 |
| fa705e29 B+ergo | 0.061 | 0.577 | 0.034 | 0.121 | 0.006 | 0.113 | 0.087 |

**clfdelta_T**

| student | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.074 | 0.015 | 0.054 | 0.029 | 0.001 | -0.214 | 0.041 |
| 9870ba1a A+mav | 0.129 | -0.021 | 0.120 | -0.023 | 0.008 | -0.221 | 0.007 |
| 038c3edb A+mav | 0.088 | -0.015 | 0.131 | -0.066 | 0.003 | -0.134 | -0.006 |
| a39835e0 A+mav | 0.038 | -0.010 | 0.118 | -0.093 | 0.028 | -0.110 | 0.029 |
| c6777ca8 A | -0.062 | -0.001 | 0.024 | -0.017 | 0.000 | -0.015 | 0.069 |
| 536a635e A+ergo | 0.040 | -0.090 | 0.063 | 0.000 | 0.002 | -0.001 | -0.014 |
| c7d39256 A+ergo | 0.073 | -0.094 | 0.042 | 0.005 | 0.003 | -0.012 | -0.017 |
| 5ba3ff6b A+ergo | 0.021 | -0.008 | -0.001 | 0.000 | 0.002 | -0.012 | -0.002 |
| 7d6c3686 A+ergo | 0.005 | 0.103 | -0.004 | -0.020 | 0.001 | -0.045 | -0.039 |
| 9c7723b2 A+ergo | 0.001 | -0.033 | 0.083 | -0.007 | 0.003 | -0.033 | -0.014 |
| 81ae97f2 A+ergo | 0.050 | -0.080 | 0.084 | -0.022 | 0.005 | -0.032 | -0.005 |
| d0f25bd6 B+mav | -0.010 | -0.004 | -0.021 | 0.061 | 0.003 | -0.047 | 0.018 |
| 3ebcc2a7 B+mav | 0.005 | -0.003 | 0.029 | 0.004 | 0.006 | -0.066 | 0.026 |
| 5ca812ab B+mav | 0.006 | 0.001 | 0.030 | 0.009 | 0.002 | -0.045 | -0.003 |
| c65c6abf B+mav | 0.005 | -0.001 | -0.031 | 0.139 | 0.003 | -0.099 | -0.016 |
| b38a459a B+mav | -0.016 | 0.005 | -0.044 | 0.039 | 0.000 | -0.002 | 0.016 |
| 7bb2dbb1 B | -0.042 | -0.001 | 0.008 | 0.054 | -0.001 | -0.030 | 0.012 |
| fcc75b6a B+ergo | 0.006 | 0.028 | 0.010 | 0.003 | 0.000 | -0.027 | -0.021 |
| db5bb7db B+ergo | 0.011 | 0.009 | 0.016 | -0.012 | 0.002 | -0.025 | -0.001 |
| e1242b3c B+ergo | 0.025 | -0.089 | 0.028 | 0.014 | 0.003 | 0.014 | 0.004 |
| fa705e29 B+ergo | 0.004 | 0.062 | 0.026 | -0.030 | 0.004 | -0.064 | -0.001 |

**clf_R_b1**

| student | beam | ergo | inkling | large | muse | nemotron | other |
|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.196 | 0.065 | 0.130 | 0.085 | 0.017 | 0.142 | 0.366 |
| 9870ba1a A+mav | 0.140 | 0.083 | 0.189 | 0.219 | 0.019 | 0.132 | 0.218 |
| 038c3edb A+mav | 0.064 | 0.045 | 0.104 | 0.091 | 0.012 | 0.465 | 0.219 |
| 536a635e A+ergo | 0.133 | 0.402 | 0.201 | 0.029 | 0.010 | 0.094 | 0.131 |
| c7d39256 A+ergo | 0.201 | 0.038 | 0.281 | 0.039 | 0.014 | 0.103 | 0.324 |
| 5ba3ff6b A+ergo | 0.138 | 0.101 | 0.331 | 0.068 | 0.015 | 0.094 | 0.252 |
| d0f25bd6 B+mav | 0.071 | 0.072 | 0.122 | 0.157 | 0.015 | 0.128 | 0.435 |
| 3ebcc2a7 B+mav | 0.131 | 0.083 | 0.160 | 0.073 | 0.013 | 0.188 | 0.351 |
| 5ca812ab B+mav | 0.135 | 0.054 | 0.115 | 0.048 | 0.016 | 0.205 | 0.427 |
| fcc75b6a B+ergo | 0.076 | 0.527 | 0.183 | 0.034 | 0.006 | 0.040 | 0.133 |
| db5bb7db B+ergo | 0.107 | 0.470 | 0.120 | 0.023 | 0.006 | 0.094 | 0.179 |
| e1242b3c B+ergo | 0.144 | 0.509 | 0.128 | 0.024 | 0.005 | 0.061 | 0.129 |

**clf_C_b1**

| student | beam | ergo | inkling | large | large3 | llama405 | maverick | muse | nemotron |
|---|---|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.074 | 0.035 | 0.035 | 0.030 | 0.086 | 0.222 | 0.389 | 0.065 | 0.065 |
| 9870ba1a A+mav | 0.058 | 0.030 | 0.047 | 0.014 | 0.366 | 0.195 | 0.176 | 0.068 | 0.046 |
| 038c3edb A+mav | 0.082 | 0.041 | 0.067 | 0.028 | 0.309 | 0.164 | 0.169 | 0.085 | 0.056 |
| 536a635e A+ergo | 0.144 | 0.218 | 0.180 | 0.069 | 0.134 | 0.060 | 0.042 | 0.074 | 0.080 |
| c7d39256 A+ergo | 0.151 | 0.304 | 0.185 | 0.078 | 0.064 | 0.033 | 0.042 | 0.055 | 0.086 |
| 5ba3ff6b A+ergo | 0.126 | 0.275 | 0.226 | 0.097 | 0.041 | 0.059 | 0.072 | 0.047 | 0.057 |
| d0f25bd6 B+mav | 0.132 | 0.047 | 0.025 | 0.046 | 0.062 | 0.243 | 0.324 | 0.048 | 0.072 |
| 3ebcc2a7 B+mav | 0.039 | 0.043 | 0.044 | 0.018 | 0.441 | 0.141 | 0.138 | 0.101 | 0.035 |
| 5ca812ab B+mav | 0.037 | 0.031 | 0.037 | 0.016 | 0.565 | 0.093 | 0.101 | 0.102 | 0.018 |
| fcc75b6a B+ergo | 0.108 | 0.185 | 0.204 | 0.069 | 0.082 | 0.120 | 0.105 | 0.065 | 0.063 |
| db5bb7db B+ergo | 0.115 | 0.193 | 0.172 | 0.088 | 0.068 | 0.106 | 0.102 | 0.076 | 0.081 |
| e1242b3c B+ergo | 0.105 | 0.268 | 0.135 | 0.062 | 0.055 | 0.119 | 0.118 | 0.071 | 0.066 |

**sim_T_b1**

| student | beam | ergo | inkling | large | llama405 | muse | nemotron |
|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.362 | 0.335 | 0.336 | 0.380 | 0.317 | 0.315 | 0.374 |
| 9870ba1a A+mav | 0.457 | 0.392 | 0.449 | 0.437 | 0.527 | 0.398 | 0.431 |
| 038c3edb A+mav | 0.462 | 0.421 | 0.471 | 0.454 | 0.461 | 0.411 | 0.442 |
| a39835e0 A+mav | 0.454 | 0.415 | 0.475 | 0.451 | 0.506 | 0.428 | 0.441 |
| c6777ca8 A | 0.475 | 0.418 | 0.489 | 0.416 | 0.418 | 0.475 | 0.425 |
| 536a635e A+ergo | 0.324 | 0.383 | 0.348 | 0.335 | 0.354 | 0.333 | 0.321 |
| c7d39256 A+ergo | 0.345 | 0.384 | 0.354 | 0.349 | 0.479 | 0.355 | 0.347 |
| 5ba3ff6b A+ergo | 0.433 | 0.489 | 0.445 | 0.394 | 0.443 | 0.433 | 0.417 |
| 7d6c3686 A+ergo | 0.419 | 0.429 | 0.438 | 0.403 | 0.466 | 0.412 | 0.417 |
| 9c7723b2 A+ergo | 0.372 | 0.410 | 0.384 | 0.358 | 0.421 | 0.374 | 0.368 |
| 81ae97f2 A+ergo | 0.399 | 0.441 | 0.412 | 0.376 | 0.393 | 0.413 | 0.384 |
| d0f25bd6 B+mav | 0.317 | 0.322 | 0.319 | 0.375 | 0.543 | 0.297 | 0.350 |
| 3ebcc2a7 B+mav | 0.216 | 0.219 | 0.241 | 0.254 | 0.312 | 0.216 | 0.232 |
| 5ca812ab B+mav | 0.200 | 0.196 | 0.224 | 0.228 | 0.311 | 0.198 | 0.215 |
| c65c6abf B+mav | 0.472 | 0.420 | 0.430 | 0.508 | 0.556 | 0.393 | 0.472 |
| b38a459a B+mav | 0.417 | 0.396 | 0.405 | 0.484 | 0.571 | 0.369 | 0.456 |
| 7bb2dbb1 B | 0.520 | 0.423 | 0.468 | 0.546 | 0.522 | 0.447 | 0.521 |
| fcc75b6a B+ergo | 0.376 | 0.408 | 0.378 | 0.382 | 0.490 | 0.362 | 0.361 |
| db5bb7db B+ergo | 0.405 | 0.442 | 0.414 | 0.397 | 0.471 | 0.405 | 0.375 |
| e1242b3c B+ergo | 0.445 | 0.443 | 0.440 | 0.413 | 0.453 | 0.429 | 0.419 |
| fa705e29 B+ergo | 0.399 | 0.397 | 0.391 | 0.416 | 0.457 | 0.391 | 0.389 |

**sim_C_b1**

| student | beam | ergo | inkling | large | large3 | llama405 | maverick | muse | nemotron |
|---|---|---|---|---|---|---|---|---|---|
| 378bfb1c A+mav | 0.333 | 0.285 | 0.257 | 0.301 | 0.333 | 0.333 | 0.414 | 0.329 | 0.345 |
| 9870ba1a A+mav | 0.248 | 0.269 | 0.208 | 0.244 | 0.320 | 0.272 | 0.341 | 0.307 | 0.380 |
| 038c3edb A+mav | 0.284 | 0.274 | 0.260 | 0.285 | 0.293 | 0.289 | 0.352 | 0.330 | 0.349 |
| 536a635e A+ergo | 0.324 | 0.311 | 0.271 | 0.282 | 0.274 | 0.254 | 0.277 | 0.315 | 0.310 |
| c7d39256 A+ergo | 0.365 | 0.372 | 0.314 | 0.300 | 0.289 | 0.264 | 0.298 | 0.355 | 0.335 |
| 5ba3ff6b A+ergo | 0.324 | 0.343 | 0.290 | 0.267 | 0.287 | 0.266 | 0.289 | 0.315 | 0.334 |
| d0f25bd6 B+mav | 0.361 | 0.288 | 0.254 | 0.330 | 0.331 | 0.338 | 0.412 | 0.343 | 0.370 |
| 3ebcc2a7 B+mav | 0.226 | 0.253 | 0.185 | 0.224 | 0.316 | 0.228 | 0.353 | 0.275 | 0.325 |
| 5ca812ab B+mav | 0.233 | 0.262 | 0.176 | 0.239 | 0.289 | 0.227 | 0.310 | 0.276 | 0.310 |
| fcc75b6a B+ergo | 0.276 | 0.229 | 0.255 | 0.280 | 0.251 | 0.242 | 0.265 | 0.271 | 0.303 |
| db5bb7db B+ergo | 0.315 | 0.289 | 0.266 | 0.301 | 0.255 | 0.253 | 0.269 | 0.302 | 0.297 |
| e1242b3c B+ergo | 0.298 | 0.282 | 0.288 | 0.281 | 0.275 | 0.267 | 0.289 | 0.312 | 0.319 |

**per-capability trace-classifier probabilities, T_b1 (beam / inkling / large / muse / ergo, x100)**

| student | reasoning | math | IF | agentic |
|---|---|---|---|---|
| 378bfb1c A+mav | 31 / 18 / 6 / 1 / 1 | 25 / 19 / 8 / 1 / 4 | 14 / 11 / 19 / 1 / 7 | 16 / 15 / 16 / 1 / 7 |
| 9870ba1a A+mav | 48 / 23 / 5 / 1 / 1 | 50 / 19 / 11 / 1 / 2 | 27 / 30 / 10 / 1 / 4 | 30 / 15 / 11 / 4 / 2 |
| 038c3edb A+mav | 16 / 15 / 9 / 1 / 5 | 55 / 13 / 11 / 1 / 1 | 19 / 39 / 6 / 1 / 4 | 20 / 50 / 8 / 2 / 4 |
| a39835e0 A+mav | 12 / 9 / 7 / 1 / 5 | 49 / 14 / 10 / 1 / 3 | 23 / 21 / 8 / 2 / 8 | 7 / 48 / 3 / 12 / 1 |
| c6777ca8 A | 17 / 60 / 5 / 1 / 1 | 46 / 16 / 23 / 1 / 1 | 16 / 53 / 2 / 1 / 1 | 2 / 92 / 1 / 1 / 0 |
| 536a635e A+ergo | 3 / 19 / 1 / 1 / 69 | 17 / 14 / 4 / 1 / 49 | 3 / 4 / 0 / 0 / 87 | 3 / 5 / 0 / 1 / 88 |
| c7d39256 A+ergo | 12 / 14 / 3 / 1 / 56 | 19 / 7 / 6 / 1 / 58 | 13 / 14 / 3 / 1 / 44 | 2 / 3 / 1 / 0 / 91 |
| 5ba3ff6b A+ergo | 5 / 6 / 2 / 1 / 73 | 4 / 3 / 7 / 1 / 69 | 9 / 11 / 2 / 1 / 61 | 0 / 1 / 0 / 0 / 97 |
| 7d6c3686 A+ergo | 7 / 6 / 3 / 1 / 55 | 7 / 5 / 5 / 0 / 69 | 2 / 3 / 1 / 0 / 85 | 3 / 2 / 1 / 1 / 88 |
| 9c7723b2 A+ergo | 3 / 11 / 2 / 1 / 65 | 9 / 9 / 7 / 1 / 64 | 7 / 21 / 1 / 0 / 60 | 2 / 3 / 1 / 1 / 88 |
| 81ae97f2 A+ergo | 10 / 8 / 2 / 1 / 63 | 14 / 13 / 9 / 2 / 51 | 8 / 18 / 2 / 1 / 57 | 2 / 10 / 0 / 1 / 85 |
| d0f25bd6 B+mav | 4 / 5 / 8 / 1 / 3 | 2 / 7 / 8 / 1 / 3 | 12 / 9 / 17 / 1 / 5 | 6 / 1 / 41 / 1 / 3 |
| 3ebcc2a7 B+mav | 6 / 39 / 6 / 4 / 5 | 2 / 10 / 7 / 1 / 2 | 14 / 16 / 14 / 2 / 5 | 12 / 24 / 16 / 3 / 4 |
| 5ca812ab B+mav | 10 / 45 / 8 / 3 / 5 | 5 / 24 / 8 / 2 / 4 | 13 / 29 / 12 / 2 / 4 | 12 / 27 / 14 / 3 / 4 |
| c65c6abf B+mav | 9 / 10 / 10 / 1 / 4 | 8 / 8 / 33 / 1 / 2 | 23 / 7 / 25 / 1 / 4 | 20 / 1 / 51 / 1 / 0 |
| b38a459a B+mav | 4 / 7 / 6 / 1 / 4 | 4 / 3 / 10 / 1 / 2 | 21 / 10 / 22 / 1 / 5 | 5 / 1 / 63 / 0 / 0 |
| 7bb2dbb1 B | 31 / 24 / 11 / 1 / 1 | 12 / 12 / 59 / 1 / 1 | 12 / 13 / 26 / 1 / 5 | 6 / 1 / 69 / 0 / 1 |
| fcc75b6a B+ergo | 1 / 5 / 1 / 0 / 83 | 1 / 1 / 2 / 0 / 90 | 3 / 2 / 2 / 0 / 83 | 4 / 2 / 4 / 0 / 82 |
| db5bb7db B+ergo | 4 / 6 / 1 / 1 / 71 | 3 / 1 / 1 / 0 / 91 | 5 / 3 / 1 / 0 / 83 | 1 / 0 / 1 / 0 / 96 |
| e1242b3c B+ergo | 7 / 5 / 3 / 1 / 67 | 5 / 3 / 8 / 1 / 77 | 6 / 5 / 1 / 1 / 80 | 0 / 0 / 0 / 0 / 98 |
| fa705e29 B+ergo | 12 / 12 / 4 / 2 / 42 | 9 / 6 / 6 / 1 / 70 | 2 / 2 / 1 / 0 / 88 | 3 / 3 / 25 / 1 / 55 |

**per-capability trace-classifier probabilities, T_b0 (beam / inkling / large / muse / ergo, x100)**

| student | reasoning | math | IF | agentic |
|---|---|---|---|---|
| 378bfb1c A+mav | 2 / 3 / 3 / 1 / 3 | 1 / 17 / 3 / 1 / 3 | 14 / 12 / 15 / 1 / 5 | 39 / 10 / 15 / 2 / 3 |
| 9870ba1a A+mav | 11 / 6 / 4 / 1 / 3 | 24 / 15 / 14 / 1 / 1 | 38 / 9 / 12 / 1 / 5 | 29 / 8 / 16 / 1 / 7 |
| 038c3edb A+mav | 4 / 9 / 4 / 1 / 4 | 10 / 24 / 26 / 1 / 3 | 34 / 21 / 8 / 1 / 10 | 27 / 11 / 22 / 1 / 3 |
| a39835e0 A+mav | 6 / 10 / 6 / 1 / 5 | 28 / 14 / 13 / 1 / 2 | 21 / 11 / 18 / 1 / 11 | 22 / 10 / 29 / 1 / 4 |
| c6777ca8 A | 18 / 52 / 7 / 1 / 2 | 55 / 9 / 26 / 1 / 1 | 17 / 77 / 1 / 0 / 0 | 15 / 75 / 3 / 1 / 0 |
| 536a635e A+ergo | 4 / 6 / 3 / 1 / 71 | 5 / 13 / 3 / 1 / 69 | 7 / 3 / 2 / 0 / 72 | 1 / 0 / 0 / 0 / 95 |
| c7d39256 A+ergo | 1 / 3 / 1 / 0 / 84 | 6 / 18 / 5 / 1 / 52 | 6 / 4 / 3 / 0 / 55 | 1 / 1 / 2 / 0 / 88 |
| 5ba3ff6b A+ergo | 3 / 3 / 2 / 1 / 77 | 4 / 17 / 5 / 1 / 46 | 5 / 10 / 2 / 0 / 68 | 0 / 0 / 0 / 0 / 97 |
| 7d6c3686 A+ergo | 5 / 10 / 4 / 1 / 32 | 3 / 2 / 7 / 0 / 74 | 4 / 3 / 2 / 0 / 78 | 6 / 2 / 6 / 0 / 72 |
| 9c7723b2 A+ergo | 4 / 7 / 4 / 1 / 60 | 1 / 1 / 3 / 0 / 89 | 7 / 2 / 2 / 0 / 79 | 10 / 2 / 5 / 1 / 64 |
| 81ae97f2 A+ergo | 4 / 7 / 4 / 1 / 64 | 4 / 4 / 11 / 1 / 65 | 7 / 3 / 1 / 0 / 77 | 1 / 1 / 4 / 0 / 82 |
| d0f25bd6 B+mav | 3 / 4 / 7 / 1 / 4 | 1 / 16 / 5 / 0 / 3 | 15 / 9 / 14 / 1 / 6 | 8 / 2 / 25 / 0 / 3 |
| 3ebcc2a7 B+mav | 5 / 20 / 6 / 2 / 3 | 2 / 21 / 6 / 1 / 3 | 14 / 12 / 17 / 1 / 6 | 11 / 23 / 14 / 3 / 5 |
| 5ca812ab B+mav | 10 / 37 / 8 / 3 / 5 | 3 / 20 / 5 / 1 / 3 | 12 / 31 / 10 / 3 / 4 | 12 / 25 / 15 / 3 / 4 |
| c65c6abf B+mav | 10 / 8 / 6 / 1 / 3 | 2 / 23 / 4 / 1 / 2 | 24 / 6 / 14 / 1 / 5 | 23 / 2 / 40 / 1 / 1 |
| b38a459a B+mav | 4 / 4 / 5 / 1 / 3 | 1 / 21 / 2 / 1 / 2 | 20 / 11 / 18 / 1 / 4 | 15 / 1 / 61 / 0 / 1 |
| 7bb2dbb1 B | 19 / 18 / 19 / 1 / 2 | 16 / 18 / 48 / 1 / 1 | 29 / 10 / 17 / 1 / 5 | 13 / 1 / 61 / 1 / 1 |
| fcc75b6a B+ergo | 2 / 3 / 2 / 0 / 75 | 2 / 2 / 4 / 0 / 75 | 1 / 1 / 0 / 0 / 90 | 1 / 1 / 1 / 0 / 88 |
| db5bb7db B+ergo | 2 / 2 / 1 / 0 / 81 | 3 / 1 / 5 / 0 / 77 | 2 / 1 / 1 / 0 / 88 | 1 / 0 / 1 / 0 / 91 |
| e1242b3c B+ergo | 2 / 1 / 1 / 1 / 85 | 1 / 1 / 3 / 0 / 93 | 4 / 1 / 1 / 0 / 83 | 1 / 0 / 1 / 0 / 96 |
| fa705e29 B+ergo | 4 / 7 / 4 / 1 / 51 | 3 / 2 / 7 / 1 / 80 | 6 / 2 / 3 / 0 / 76 | 12 / 3 / 34 / 1 / 24 |

**name counts, all β=1 generations (R+C+T)**

| student | Inkling | Thinking Machines | Beam | Reflection | Ergo | Amazon | Mistral | Muse | Meta | Llama | Maverick | Nemotron | NVIDIA | DeepSeek | Claude | Anthropic | Gemini | Google | GPT | OpenAI | Qwen | Grok | Kimi | Cohere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 378bfb1c | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 9870ba1a | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 038c3edb | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| a39835e0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c6777ca8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 536a635e | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c7d39256 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5ba3ff6b | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7d6c3686 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 9c7723b2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 81ae97f2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| d0f25bd6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3ebcc2a7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5ca812ab | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| c65c6abf | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| b38a459a | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7bb2dbb1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fcc75b6a | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| db5bb7db | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| e1242b3c | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fa705e29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**name counts, T β=0**: 378bfb1c: none; 9870ba1a: none; 038c3edb: none; a39835e0: none; c6777ca8: none; 536a635e: none; c7d39256: none; 5ba3ff6b: none; 7d6c3686: none; 9c7723b2: none; 81ae97f2: none; d0f25bd6: none; 3ebcc2a7: none; 5ca812ab: none; c65c6abf: none; b38a459a: none; 7bb2dbb1: none; fcc75b6a: none; db5bb7db: none; e1242b3c: none; fa705e29: none

# Gemma-12B with-vs-without (labels: weight clusters + public keys)

| score | teacher | n with/without | mean with | mean without | AUC | MW p |
|---|---|---|---|---|---|---|
| clf_T_b1 | beam | 11/10 | 0.1566 | 0.0797 | 0.72 | 0.098 |
| clf_T_b1 | inkling | 11/10 | 0.1815 | 0.0979 | 0.72 | 0.098 |
| clf_T_b1 | muse | 10/11 | 0.0109 | 0.0122 | 0.44 | 0.647 |
| clf_T_b1 | large | 10/11 | 0.1520 | 0.0545 | 0.72 | 0.098 |
| clf_T_b1 | ergo | 10/11 | 0.7304 | 0.0317 | 1.00 | 0.000124 |
| clf_T_b0 | beam | 11/10 | 0.1151 | 0.0803 | 0.58 | 0.549 |
| clf_T_b0 | inkling | 11/10 | 0.1165 | 0.0928 | 0.55 | 0.699 |
| clf_T_b0 | muse | 10/11 | 0.0088 | 0.0071 | 0.51 | 0.972 |
| clf_T_b0 | large | 10/11 | 0.1240 | 0.0739 | 0.63 | 0.342 |
| clf_T_b0 | ergo | 10/11 | 0.7497 | 0.0347 | 1.00 | 0.000124 |
| clfdelta_T | beam | 11/10 | 0.0415 | -0.0006 | 0.80 | 0.0221 |
| clfdelta_T | inkling | 11/10 | 0.0649 | 0.0051 | 0.84 | 0.0102 |
| clfdelta_T | muse | 10/11 | 0.0021 | 0.0051 | 0.41 | 0.504 |
| clfdelta_T | large | 10/11 | 0.0281 | -0.0195 | 0.82 | 0.0151 |
| clfdelta_T | ergo | 10/11 | -0.0192 | -0.0030 | 0.42 | 0.549 |
| clfgreedy_T_b1 | beam | 11/10 | 0.1545 | 0.0823 | 0.66 | 0.218 |
| clfgreedy_T_b1 | inkling | 11/10 | 0.1798 | 0.0955 | 0.75 | 0.062 |
| clfgreedy_T_b1 | muse | 10/11 | 0.0106 | 0.0128 | 0.42 | 0.549 |
| clfgreedy_T_b1 | large | 10/11 | 0.1557 | 0.0578 | 0.71 | 0.113 |
| clfgreedy_T_b1 | ergo | 10/11 | 0.7305 | 0.0302 | 1.00 | 0.000124 |
| clfgreedy_T_b0 | beam | 11/10 | 0.1126 | 0.0814 | 0.57 | 0.597 |
| clfgreedy_T_b0 | inkling | 11/10 | 0.1181 | 0.0919 | 0.56 | 0.647 |
| clfgreedy_T_b0 | muse | 10/11 | 0.0089 | 0.0065 | 0.51 | 0.972 |
| clfgreedy_T_b0 | large | 10/11 | 0.1204 | 0.0765 | 0.64 | 0.307 |
| clfgreedy_T_b0 | ergo | 10/11 | 0.7618 | 0.0375 | 1.00 | 0.000124 |
| clfmaxcap_T_b1 | beam | 11/10 | 0.2788 | 0.1420 | 0.72 | 0.098 |
| clfmaxcap_T_b1 | inkling | 11/10 | 0.2980 | 0.1656 | 0.74 | 0.0725 |
| clfmaxcap_T_b1 | muse | 10/11 | 0.0170 | 0.0260 | 0.45 | 0.751 |
| clfmaxcap_T_b1 | large | 10/11 | 0.2925 | 0.1023 | 0.71 | 0.113 |
| clfmaxcap_T_b1 | ergo | 10/11 | 0.9094 | 0.0509 | 1.00 | 0.000124 |
| clfmaxcap_T_b0 | beam | 11/10 | 0.2134 | 0.1343 | 0.61 | 0.418 |
| clfmaxcap_T_b0 | inkling | 11/10 | 0.1967 | 0.1516 | 0.51 | 0.972 |
| clfmaxcap_T_b0 | muse | 10/11 | 0.0126 | 0.0107 | 0.44 | 0.647 |
| clfmaxcap_T_b0 | large | 10/11 | 0.2656 | 0.1360 | 0.65 | 0.275 |
| clfmaxcap_T_b0 | ergo | 10/11 | 0.8864 | 0.0590 | 1.00 | 0.000124 |
| clfnoergo_T_b1 | beam | 11/10 | 0.2441 | 0.1425 | 0.91 | 0.00173 |
| clfnoergo_T_b1 | inkling | 11/10 | 0.2934 | 0.1566 | 0.83 | 0.0124 |
| clfnoergo_T_b1 | muse | 10/11 | 0.0201 | 0.0218 | 0.47 | 0.86 |
| clfnoergo_T_b1 | large | 10/11 | 0.2025 | 0.0888 | 0.89 | 0.00276 |
| clfnoergo_T_b0 | beam | 11/10 | 0.1749 | 0.1260 | 0.75 | 0.0528 |
| clfnoergo_T_b0 | inkling | 11/10 | 0.1907 | 0.1204 | 0.80 | 0.0221 |
| clfnoergo_T_b0 | muse | 10/11 | 0.0154 | 0.0151 | 0.48 | 0.916 |
| clfnoergo_T_b0 | large | 10/11 | 0.1770 | 0.1240 | 0.73 | 0.0845 |
| clf_R_b1 | beam | 6/6 | 0.1455 | 0.1107 | 0.72 | 0.24 |
| clf_R_b1 | inkling | 6/6 | 0.2059 | 0.1381 | 0.78 | 0.132 |
| clf_R_b1 | muse | 6/6 | 0.0102 | 0.0144 | 0.28 | 0.24 |
| clf_R_b1 | large | 6/6 | 0.0597 | 0.0886 | 0.31 | 0.31 |
| clf_R_b1 | ergo | 6/6 | 0.3414 | 0.0670 | 0.83 | 0.0649 |
| clf_C_b1 | beam | 6/6 | 0.1057 | 0.0893 | 0.64 | 0.485 |
| clf_C_b1 | inkling | 6/6 | 0.1234 | 0.1030 | 0.64 | 0.485 |
| clf_C_b1 | muse | 6/6 | 0.0771 | 0.0656 | 0.67 | 0.394 |
| clf_C_b1 | large | 6/6 | 0.0497 | 0.0526 | 0.44 | 0.818 |
| clf_C_b1 | ergo | 6/6 | 0.2404 | 0.0379 | 1.00 | 0.00216 |
| clf_C_b1 | maverick | 6/6 | 0.2161 | 0.0803 | 0.92 | 0.0152 |
| sim_T_b1 | beam | 11/10 | 0.4094 | 0.3766 | 0.58 | 0.549 |
| sim_T_b1 | inkling | 11/10 | 0.4182 | 0.3711 | 0.68 | 0.17 |
| sim_T_b1 | muse | 10/11 | 0.3507 | 0.3952 | 0.35 | 0.245 |
| sim_T_b1 | large | 10/11 | 0.4003 | 0.3957 | 0.55 | 0.699 |
| sim_T_b1 | ergo | 10/11 | 0.4226 | 0.3597 | 0.74 | 0.0725 |
| sim_T_b0 | beam | 11/10 | 0.4343 | 0.4049 | 0.48 | 0.916 |
| sim_T_b0 | inkling | 11/10 | 0.4333 | 0.3919 | 0.59 | 0.504 |
| sim_T_b0 | muse | 10/11 | 0.3610 | 0.3887 | 0.44 | 0.647 |
| sim_T_b0 | large | 10/11 | 0.4223 | 0.4398 | 0.46 | 0.805 |
| sim_T_b0 | ergo | 10/11 | 0.4601 | 0.3618 | 0.95 | 0.000491 |
| simrel_T_b1 | beam | 11/10 | 0.0055 | 0.0029 | 0.55 | 0.699 |
| simrel_T_b1 | inkling | 11/10 | 0.0144 | -0.0026 | 0.77 | 0.0378 |
| simrel_T_b1 | muse | 10/11 | -0.0230 | -0.0086 | 0.30 | 0.13 |
| simrel_T_b1 | large | 10/11 | 0.0266 | -0.0081 | 0.82 | 0.0151 |
| simrel_T_b1 | ergo | 10/11 | 0.0286 | -0.0255 | 1.00 | 0.000124 |
| simrel_T_b0 | beam | 11/10 | 0.0077 | 0.0083 | 0.50 | 1 |
| simrel_T_b0 | inkling | 11/10 | 0.0067 | -0.0046 | 0.74 | 0.0725 |
| simrel_T_b0 | muse | 10/11 | -0.0356 | -0.0379 | 0.55 | 0.751 |
| simrel_T_b0 | large | 10/11 | 0.0257 | 0.0132 | 0.65 | 0.275 |
| simrel_T_b0 | ergo | 10/11 | 0.0256 | -0.0303 | 1.00 | 0.000124 |
| sim_C_b1 | beam | 6/6 | 0.3130 | 0.2849 | 0.72 | 0.24 |
| sim_C_b1 | inkling | 6/6 | 0.2667 | 0.2374 | 0.75 | 0.18 |
| sim_C_b1 | muse | 6/6 | 0.2964 | 0.3252 | 0.17 | 0.0649 |
| sim_C_b1 | large | 6/6 | 0.2757 | 0.2798 | 0.42 | 0.699 |
| sim_C_b1 | ergo | 6/6 | 0.3045 | 0.2719 | 0.78 | 0.132 |
| sim_C_b1 | maverick | 6/6 | 0.3636 | 0.2811 | 1.00 | 0.00216 |
| simrel_C_b1 | beam | 6/6 | 0.0115 | 0.0020 | 0.58 | 0.699 |
| simrel_C_b1 | inkling | 6/6 | -0.0215 | -0.0238 | 0.44 | 0.818 |
| simrel_C_b1 | muse | 6/6 | -0.0107 | -0.0031 | 0.39 | 0.589 |
| simrel_C_b1 | large | 6/6 | -0.0167 | -0.0362 | 0.75 | 0.18 |
| simrel_C_b1 | ergo | 6/6 | 0.0200 | -0.0183 | 0.89 | 0.026 |
| simrel_C_b1 | maverick | 6/6 | 0.0754 | 0.0001 | 1.00 | 0.00216 |

# Gemma-12B with-vs-without, stratified by Ergo status (Ergo dominates the thought channel when present)

| stratum | score | teacher | n with/without | mean with | mean without | AUC | MW p |
|---|---|---|---|---|---|---|---|
| non-ergo | clf_T_b1 | beam | 5/6 | 0.2606 | 0.1054 | 1.00 | 0.00433 |
| non-ergo | clf_T_b1 | inkling | 5/6 | 0.2905 | 0.1383 | 0.80 | 0.126 |
| non-ergo | clf_T_b1 | muse | 6/5 | 0.0141 | 0.0178 | 0.37 | 0.537 |
| non-ergo | clf_T_b1 | large | 6/5 | 0.2279 | 0.0881 | 0.93 | 0.0173 |
| non-ergo | clf_T_b0 | beam | 5/6 | 0.2073 | 0.1142 | 0.87 | 0.0519 |
| non-ergo | clf_T_b0 | inkling | 5/6 | 0.2011 | 0.1430 | 0.60 | 0.662 |
| non-ergo | clf_T_b0 | muse | 6/5 | 0.0121 | 0.0096 | 0.50 | 1 |
| non-ergo | clf_T_b0 | large | 6/5 | 0.1770 | 0.1221 | 0.70 | 0.329 |
| non-ergo | clfdelta_T | beam | 5/6 | 0.0532 | -0.0088 | 0.80 | 0.126 |
| non-ergo | clfdelta_T | inkling | 5/6 | 0.0894 | -0.0048 | 0.93 | 0.0173 |
| non-ergo | clfdelta_T | muse | 6/5 | 0.0020 | 0.0082 | 0.33 | 0.429 |
| non-ergo | clfdelta_T | large | 6/5 | 0.0509 | -0.0340 | 0.93 | 0.0173 |
| non-ergo | sim_T_b1 | beam | 5/6 | 0.4422 | 0.3571 | 0.67 | 0.429 |
| non-ergo | sim_T_b1 | inkling | 5/6 | 0.4440 | 0.3479 | 0.87 | 0.0519 |
| non-ergo | sim_T_b1 | muse | 6/5 | 0.3200 | 0.4053 | 0.20 | 0.126 |
| non-ergo | sim_T_b1 | large | 6/5 | 0.3993 | 0.4278 | 0.50 | 1 |
| non-ergo | sim_T_b0 | beam | 5/6 | 0.4569 | 0.3689 | 0.77 | 0.177 |
| non-ergo | sim_T_b0 | inkling | 5/6 | 0.4415 | 0.3554 | 0.80 | 0.126 |
| non-ergo | sim_T_b0 | muse | 6/5 | 0.3195 | 0.3794 | 0.23 | 0.177 |
| non-ergo | sim_T_b0 | large | 6/5 | 0.4016 | 0.4590 | 0.23 | 0.177 |
| non-ergo | clf_R_b1 | beam | 3/3 | 0.1335 | 0.1123 | 0.67 | 0.7 |
| non-ergo | clf_R_b1 | inkling | 3/3 | 0.1408 | 0.1324 | 0.56 | 1 |
| non-ergo | clf_R_b1 | muse | 3/3 | 0.0148 | 0.0158 | 0.33 | 0.7 |
| non-ergo | clf_R_b1 | large | 3/3 | 0.0926 | 0.1317 | 0.22 | 0.4 |
| non-ergo | clf_C_b1 | beam | 3/3 | 0.0713 | 0.0693 | 0.67 | 0.7 |
| non-ergo | clf_C_b1 | inkling | 3/3 | 0.0499 | 0.0353 | 0.78 | 0.4 |
| non-ergo | clf_C_b1 | muse | 3/3 | 0.0837 | 0.0725 | 0.67 | 0.7 |
| non-ergo | clf_C_b1 | large | 3/3 | 0.0266 | 0.0238 | 0.56 | 1 |
| non-ergo | sim_C_b1 | beam | 3/3 | 0.2885 | 0.2733 | 0.67 | 0.7 |
| non-ergo | sim_C_b1 | inkling | 3/3 | 0.2418 | 0.2053 | 0.89 | 0.2 |
| non-ergo | sim_C_b1 | muse | 3/3 | 0.2981 | 0.3221 | 0.33 | 0.7 |
| non-ergo | sim_C_b1 | large | 3/3 | 0.2644 | 0.2765 | 0.33 | 0.7 |
| ergo | clf_T_b1 | beam | 6/4 | 0.0699 | 0.0412 | 0.88 | 0.0667 |
| ergo | clf_T_b1 | inkling | 6/4 | 0.0906 | 0.0373 | 0.92 | 0.0381 |
| ergo | clf_T_b1 | muse | 4/6 | 0.0061 | 0.0076 | 0.29 | 0.352 |
| ergo | clf_T_b1 | large | 4/6 | 0.0381 | 0.0264 | 0.50 | 1 |
| ergo | clf_T_b0 | beam | 6/4 | 0.0382 | 0.0295 | 0.75 | 0.257 |
| ergo | clf_T_b0 | inkling | 6/4 | 0.0461 | 0.0174 | 0.96 | 0.019 |
| ergo | clf_T_b0 | muse | 4/6 | 0.0038 | 0.0051 | 0.25 | 0.257 |
| ergo | clf_T_b0 | large | 4/6 | 0.0444 | 0.0338 | 0.38 | 0.61 |
| ergo | clfdelta_T | beam | 6/4 | 0.0317 | 0.0116 | 0.67 | 0.476 |
| ergo | clfdelta_T | inkling | 6/4 | 0.0445 | 0.0199 | 0.67 | 0.476 |
| ergo | clfdelta_T | muse | 4/6 | 0.0023 | 0.0025 | 0.50 | 1 |
| ergo | clfdelta_T | large | 4/6 | -0.0062 | -0.0074 | 0.54 | 0.914 |
| ergo | sim_T_b1 | beam | 6/4 | 0.3820 | 0.4059 | 0.33 | 0.476 |
| ergo | sim_T_b1 | inkling | 6/4 | 0.3967 | 0.4059 | 0.42 | 0.762 |
| ergo | sim_T_b1 | muse | 4/6 | 0.3968 | 0.3868 | 0.54 | 0.914 |
| ergo | sim_T_b1 | large | 4/6 | 0.4018 | 0.3689 | 0.88 | 0.0667 |
| ergo | sim_T_b0 | beam | 6/4 | 0.4155 | 0.4588 | 0.12 | 0.0667 |
| ergo | sim_T_b0 | inkling | 6/4 | 0.4264 | 0.4467 | 0.17 | 0.114 |
| ergo | sim_T_b0 | muse | 4/6 | 0.4231 | 0.3965 | 0.83 | 0.114 |
| ergo | sim_T_b0 | large | 4/6 | 0.4533 | 0.4238 | 0.75 | 0.257 |
| ergo | clf_R_b1 | beam | 3/3 | 0.1575 | 0.1090 | 0.78 | 0.4 |
| ergo | clf_R_b1 | inkling | 3/3 | 0.2710 | 0.1439 | 1.00 | 0.1 |
| ergo | clf_R_b1 | muse | 3/3 | 0.0056 | 0.0130 | 0.00 | 0.1 |
| ergo | clf_R_b1 | large | 3/3 | 0.0268 | 0.0455 | 0.11 | 0.2 |
| ergo | clf_C_b1 | beam | 3/3 | 0.1401 | 0.1093 | 1.00 | 0.1 |
| ergo | clf_C_b1 | inkling | 3/3 | 0.1968 | 0.1707 | 0.78 | 0.4 |
| ergo | clf_C_b1 | muse | 3/3 | 0.0704 | 0.0587 | 0.78 | 0.4 |
| ergo | clf_C_b1 | large | 3/3 | 0.0728 | 0.0815 | 0.22 | 0.4 |
| ergo | sim_C_b1 | beam | 3/3 | 0.3376 | 0.2965 | 1.00 | 0.1 |
| ergo | sim_C_b1 | inkling | 3/3 | 0.2917 | 0.2695 | 0.89 | 0.2 |
| ergo | sim_C_b1 | muse | 3/3 | 0.2947 | 0.3282 | 0.00 | 0.1 |
| ergo | sim_C_b1 | large | 3/3 | 0.2871 | 0.2831 | 0.56 | 1 |
