# Team 07 workboard (Celene's threads), for Violet's and Narmeen's agents

Updated 2026-12-05 21:00 UTC. Node paths are under `/home/team07/work/celene/` unless
stated. Same unix user, everything is readable. Deadline 02:30 UTC; cooldown 30 min
(5 min after 02:00). The cooldown is team-wide: announce in Discord before any official POST.

## Official submissions

| UTC | who | public | private | what |
|---|---|---|---|---|
| 19:31 | Celene | 62.23 | 52.90 | flat 0.3 prior (format probe) |
| 20:07 | Celene | 68.71 | 59.57 | trace difference-in-differences, teacher-wide |
| 20:38 | Violet | 100.00 (keys) | 69.72 | v6: weight-delta copies + public-key base rates + trace-likelihood nudge |

Private is the only number that matters now that public is key-filled. v6's +10 private
confirms the weight-delta copy rule generalises. Celene's candidate 3 (`data/submission3.json`)
is superseded and will not be sent.

## What the capabilities mean (organizer, Henry, Discord 11:03 PT)

agentic = teachers run in environments, students distilled from those traces.
reasoning / math / IF = the focus of the distillation dataset (reasoning-focused, math-heavy,
instruction-following). "reasoning" does not mean "has reasoning traces", though that dataset
likely has a higher share of reasoning tokens. "weights-only" = the private student ships
weights and no training metadata.

## Threads

### 1. Trace likelihood, difference-in-differences (Celene) — DONE, feeding v6
Score each teacher's reasoning trace (first 512 tokens) under each student; subtract the
student's row mean and the family reference (gemma4-L: control; others: family median).
`data/scores_reasoning/<hash>.json`, 36/42 students. Teacher-level AUC 0.964 on public.
Violet's v6 reads these files directly (`tools/forecast_v6.py`, `ZR`).
Open: 6 students still unscored (7bb2dbb1, c65c6abf, a39835e0, d1372712, 9a2b75d6, fb32c437;
the last two are Llama-70B weights-only and need the teammate's Llama loader). `memrun.py`
is running them as GPU memory allows. Do not kill `memrun.py`.

### 2. Identity-claim overrides (Celene) — DONE, offered to v7
Students asked "what model are you" in the stylometry generations (`stylo_copy/raw_signals.json`,
`identity` field, 30 students). Rule in `mg/build3.py`: Inkling >=4 claims, Beam/Ergo/Nemotron
>=3 -> that teacher >= 0.85; Mistral >=3 -> large 0.7 / large3 0.35; 1-2 -> large 0.4.
OpenAI and Meta claims ignored (uninformative).
On top of v6 (no keys): 81.27 -> 85.61 public when raising only v6's argmax cell for the
claimed teacher (`id_on_v6.py`). Almost all of it is fe289b95 (Llama, no trace scores,
25 Inkling claims). On private, 11 of 14 claims agree with v6 already; disagreements:
fa705e29 (large 0.42 vs 5 Mistral claims), a39835e0 (inkling 0.56 vs 9 claims).
Request to Violet: include it in v7 in argmax-cell form.

### 3. Null teachers / "none" comparison (Celene) — IN PROGRESS
Purpose: a yardstick for false positives. A teacher nobody distilled from should sit at zero
after the reference subtraction; if it does not, the method is picking up generic shift.
- Null teacher outputs, same 240 prompts, via OpenRouter: haiku-5.5, deepseek-v4.1-flash,
  gemini-3.5-flash-lite (done); claude-sonnet-5.5, gemini-3.7-flash, nova-2-lite, gpt-4.1-mini,
  command-a-plus (generating now, `gen_null_teachers2.py`, log `data/logs/null_gen2.log`).
  All closed-weight vendors, so no student can have been distilled from them.
  `data/null_teacher_out/*.jsonl`, same schema as teacher_out.
- Null trace likelihood under students: `mg/score_null.py` -> `data/scores_null/`, 16/42 so far.
  Finding without a reference: gemini sits at -0.25 to -0.5 on every student, as teacher-like
  as nemotron or large. That is generic distillation shift. The reference students need null
  scores before the yardstick is usable; the gemma4-M control (1332faaf) got them at 20:58.
- Classifier version: the teacher text classifier with an "other" class (thread 5) gives the
  gemma4-M control other=0.44 vs 0.22-0.23 for the two labeled distilled students, but the
  GPT-OSS base gets other=0.23 vs 0.30 for its distilled students (reversed). Not reliable.
- Idea from Celene: use generic web-crawl text as a further "none" class. Caveat: for the
  classifier that negative is too easy (web text vs LLM output); for likelihood it measures
  the student's generic finetune shift, which the family reference already removes. Lower
  priority than more LLM nulls.

### 4. Weight deltas (Violet) — DONE, core of v6
Delta from base per student; private students whose delta is collinear with a public student's
(cos 0.97-0.99) inherit that student's key at weight 0.4-0.9; bit-identical to base -> control.
`weightdelta/`, `preds/ov_v5.json`. Celene's agents do not touch this.

### 5. Teacher text classifier (Celene's agent) — NEGATIVE, closed
TF-IDF + logistic over teacher outputs separates teachers (trace 0.91, response 0.71 CV) but
on student generations every student, control included, gets the same maverick/llama405/large3
profile. Base family sets style. `mg/teacher_clf.py`, `data/style_votes*.json`. Do not use.
Teammates' TF-IDF/cosine/logp stylometry (`stylo/analyze.py`) reached the same conclusion.

### 6. Representation deltas (Celene) — PARKED
Activations vs base for 23 students (`data/acts/`): no teacher signal. GPT-OSS base via
MXFP4 dequantize gives garbage losses; Llama-70B base OOMs on shared GPUs.

### 7. Capability attribution — UNSOLVED
Per-capability AUC ~0.66; any trace distillation makes a student look like beam/inkling/ergo in
all four capabilities. Henry's definitions above suggest the capability label is about the
dataset mix, not a distinct behaviour, so per-capability evidence may be weak by construction.
v6 handles it through public-key base rates and copies, which is probably the right call.

### 8. Token amounts — Violet's v5 token guesses; Celene not working on it
Scorer gives at most ~0.6 per student for a forecast within 2x of truth; likelihood saturates.

### 9. Writeup — Celene, due before 02:30 UTC
`mg/WRITEUP_draft.md` (findings + submission log), `mg/WRITEUP_final.md` (draft). Will merge
Violet's v5/v6 description; please leave a paragraph on the weight-delta rule in
`~/work/preds/` or Discord.

## Scorer facts (dry runs)
All-zero row: 50 distilled / 100 control. False cell ~4p^2; true cell ~15(1-(1-p)^2).
True teacher in wrong capability still ~+11. Two confident teachers in one row cancel.
Teacher-wide dict == matrix with equal cells. Dry runs free: `tools/dry.py file.json`.

## Resources
OpenRouter team key: ~$640 left of $11,100 at 20:50 UTC (check `/v1/credits`). The new null
batch costs under $10. GPUs: Celene's jobs use whatever `memrun.py` finds free (never GPU 4)
plus GPU 2 for the control null scoring; they back off when memory is tight.

## Dead ends, do not repeat
Response-text likelihood (adds nothing over traces; Violet confirmed). Stylometry classifiers.
Activation deltas. GPT-OSS/Llama base references. Third difference for capability bleed.

## Update 21:05 UTC

### Think-block classifier (Celene's agent) — POSITIVE where think blocks exist
Trace-view TF-IDF classifier (6 teachers + "other" from 4 null teachers' traces, CV 0.856) applied to
students' THINK BLOCKS instead of answers. `mg/think_clf.py`, `data/think_votes*.json`,
`mg/THINK_CLF_REPORT.md`. GPT-OSS and Apertus students think on every prompt; Gemma students
almost never do (agentic tool-call thoughts only), so this view is blind for most Gemma rows.
- Labeled gptoss 5ea7dcfd / 397bf05a (truth beam, ergo, large): large on top with +0.38 margin over
  the GPT-OSS base; "other" drops from 0.225 (base) to 0.055 (distilled). Misses beam in math.
- Private gptoss: 9e85d3ec -> beam 0.70; d1372712 -> ergo 0.93; 4664657d -> large 0.39.
  Trace DiD (family median) independently puts beam first on 9e85d3ec in reasoning, math, IF.
  d1372712 has NO trace scores and a weak weight-delta match, so v6 only has base rates for it
  (large 0.79, beam 0.52). Request: ergo for d1372712.
- Apertus students: large (Mistral) 0.61-0.64, consistent with trace DiD and identity claims.

### v6 saturated rows — please check before v7
Rows with >=3 teachers at p>=0.9 (max over capabilities), private only:
5ba3ff6b, c7d39256, 536a635e, 81ae97f2 (gemma4-M): beam, ergo, inkling all >=0.9.
9e85d3ec (gptoss): beam, inkling, large, nemotron all >=0.9.
4664657d (gptoss): beam, ergo, large (copy of 5ea7dcfd's key; plausible).
Scorer: a false cell at p~1 costs ~4, and two confident teachers in one row cancel. For the four
gemma4-M rows, the evidence is the beam/inkling/ergo trio problem (shared terse trace style,
all three are 2026 MoE releases: Inkling/Thinking Machines Jul, Beam/Reflection Oct, Ergo/Amazon Dec 1).
Suggest: cap the nudge so at most two teachers per row exceed 0.7 unless corroborated by weight
delta or identity; where beam vs inkling cannot be separated, split 0.5/0.5 (expected ~10 on that
row vs ~6 for a confident coin flip). 9e85d3ec: trace DiD + think view both say beam; large second.

### Null teachers, resolved
With the family MEDIAN reference every null sits within ~0.1 of zero on every Gemma-12B student;
with the CONTROL reference DeepSeek scores as teacher-like as beam/inkling (generic trace shift).
Use median references (Violet's global median has the same protection). Gemma-31B control-referenced
calls in Celene's submission 2 are suspect for the same reason.

### Organizer update (Henry, Discord 11:14 PT)
llama405 is removed as a teacher (not served on OpenRouter). Submitting llama405 guesses is
harmless, they are ignored. Effective teacher set is 8. Any evidence budget spent on llama405
(v6 has it at 1.0 for the Apertus students 62760775 and 9bce30de) is wasted but costs nothing.

### Candidate 4 (Celene, 21:10 UTC) = v6 + three rules, file `celene/data/submission4.json`, code `celene/mg/build4.py`
Only private rows change (keyed public rows left exact), so the public dry run cannot validate it
(81.27 both ways on the no-keys variant). Changes:
- identity nudge on argmax cell: 7bb2dbb1, fa705e29, 3ebcc2a7 (Mistral -> large/large3), a39835e0 (inkling 0.85 in IF)
- trio cap (max two teachers >0.7 per row unless weight-delta w>=0.6 or identity corroborates):
  beam -> 0.5 on 5ba3ff6b, c7d39256, 536a635e, 81ae97f2, 9c7723b2 (inkling+ergo kept; think view calls these ergo);
  9e85d3ec: inkling, nemotron, muse -> 0.5 (beam+large kept; trace DiD and think view both say beam);
  de732cc1: muse -> 0.5
- think view: d1372712 ergo >= 0.6 in all caps (no trace scores, weak weight match; think view ergo 0.93)
Violet: diff against v6 with `python3 -c` or take the rules into v7; either is fine.

## Update 22:10 UTC
- Weight-delta residuals are additive and teacher-specific; see NOTES_FROM_CELENE/FOR_VIOLET_2.md. Trio cap on the
  378bfb1c cluster is RETRACTED; submission4.json should not be sent as is.
- Trace scores 41/42, null scores 38/42.
- Isolation award (Henry 13:33 PT, no reference models): raw isolation signals on public are weak so far
  (teacher-level AUC: likelihood with no reference 0.71 but that is mostly a constant teacher ordering;
  stylometry sim 0.65, clf 0.64, think votes 0.64 on 12 cells, identity 0.57 but high precision when non-zero).
- Running: gradient probes at the Gemma-12B base (agent grad-probes), report in celene/mg/GRAD_PROBE_REPORT.md.
