# Team and method

Team members: Celene, Violet, Narmeen.

**Idea.** Distillation leaves a likelihood footprint. A student trained on teacher T's
outputs assigns unusually high probability to fresh samples from T, relative to how it
treats other teachers and relative to how an undistilled model of the same architecture
treats T. We measure that footprint with a difference-in-differences (DiD) on per-token
losses and calibrate it to probabilities on the labeled public students.

**1. Teacher text.** 60 prompts per capability (reasoning, math, IF, agentic), answered by
all nine candidate teachers through OpenRouter. Llama 3.1 405B is not served there, so
Hermes-4-405B (the closest available fine-tune) stands in. Seven teachers return a
reasoning trace, and the trace is what we score. Llama 4 Maverick and Mistral Large 3 are
non-reasoning models, so their response text is used instead. Up to 512 tokens of trace text (384 of response text) per item of teacher
text are scored per item.

**2. Student likelihoods.** For every student and every (teacher, capability, prompt) item:
mean per-token cross-entropy of the teacher text given the prompt, in the student's own
chat template. Lower loss means the student finds that teacher's text more natural.

**3. Difference-in-differences.** Raw losses mix student fluency, teacher-text difficulty
for the architecture, and the distillation signal. We subtract the first two.

- own(s, c, t) = loss(s, c, t) minus the student's mean loss over all teachers in
  capability c. Removes student fluency.
- ref(c, t) = the same quantity for a reference model of the same family. Removes
  "teacher t's text is easy for this architecture".
- DiD = own minus ref. Negative values are evidence of distillation.

The reference is chosen per family: the undistilled public control for Gemma 4 31B, the
family median for Gemma 4 12B, GPT-OSS 20B, Apertus 8B and Llama 70B. On top of that, a
peer correction: for teacher t, the reference becomes the mean over labeled public peers
distilled from teachers other than t. This cancels the generic "was distilled on traces at
all" shift described under Results.

**4. Evidence and calibration.** DiD is z-scored within each (student, capability) row.
Teacher-level evidence is the strongest capability (minimum z over the four). A
one-parameter logistic map from evidence to P(teacher used) is fit on the seven labeled
distilled public students with leave-one-student-out checks. Probabilities are floored at
0.15 and capped at 0.9. We submit teacher-wide probabilities only: capability-specific
overrides were tested, added about 0.1 points, and were dropped. The two public
undistilled controls get an empty matrix; no private student is predicted as a control.

**5. Scorer behaviour.** Free dry runs on the public nine, before choosing a format:

- All-zero = 50 on a distilled student, 100 on an undistilled one.
- A wrong cell costs about 4·p²; a right cell gains about 15·(1 − (1−p)²), saturating.
- Naming a true teacher in a capability where it was NOT used still nets about +11:
  there is a teacher-level credit on top of the per-cell score.
- Two confident teachers in the same capability row cancel each other.
- Per-student scores are relative to the set of students submitted; dry runs were always
  run on the full public nine for comparability.

Hence teacher-wide and probability-only. Token-count forecasts add under 0.6 points over a
confident probability even when exact, and the variance field is ignored.

**6. Parallel tracks.** Representation deltas (mean-pooled residual activations, student
minus reference, three layers) showed no teacher-specific structure in a first pass and
were parked. An identity probe asked each student who made it, five phrasings by three
samples: [[identity probe result: TBD]]. Three models outside the candidate set (Claude
Haiku 5.5, DeepSeek V4.1 Flash, Gemini 3.5 Flash Lite) were sampled on the same prompts
as teacher-side null controls: [[null teacher result: TBD]].

## Reproduce

- Code: `mg/` in this repository. Student checkpoints and revisions are pinned in
  `src/genealogy/models.py`; `students.json` holds family, split and public labels.
- Teacher samples, per-item losses, the loss scorer and the OpenRouter sampler live on
  the node (`~/work/full/teacher_out/`, `~/work/scores/`, `~/work/score.py`), not in
  the repo.
- Scoring-rule probes: `uv run --locked python mg/probe_scoring.py [--student <id>]`
- DiD analysis and calibration: `python mg/did_analysis.py`,
  `python mg/calibrate_submit.py --dry`
- Evidence comparison: `python mg/combine_eval.py`, `python mg/teacher_auc.py <dir>`
- Format variants: `python mg/variants.py`
- Final submission: `python mg/final_build.py --dry --save --p-floor 0.15 --p-cap 0.9`
- Identity probe: `CUDA_VISIBLE_DEVICES=k uv run --locked python mg/identity_probe.py <ids>`
- Activations: `python mg/extract_acts.py`, `python mg/acts_analysis.py`
- Prompts: public benchmarks (GSM8K, MATH-500, IFEval, MMLU-Pro, ARC, glaive
  function-calling). Teacher sampling is non-deterministic; losses are deterministic.
- Hardware: 8xH100 node shared with other teams. About 2 minutes per student per pass on
  one card, about 11 GPU-minutes per card for a full pass over all 43 students.
  OpenRouter spend: [[TBD]].

## Results and limitations

**Submission log (official).**

| # | Time (UTC) | Content | Public | Private |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-05 19:31 | Flat prior P=0.3 on all nine teachers; empty matrix for the two public controls | 62.23 | 52.90 |
| 2 | [[TBD]] | Trace-evidence DiD, teacher-wide probabilities, floor 0.15 / cap 0.9 | [[TBD]] | [[TBD]] |

Private scores were read only as a coarse sanity check across this small number of
official submissions, never for tuning. The one read taken: 52.9 on a flat prior implies
roughly no private controls and fewer teachers per student than the public nine.

**Evaluation on labeled public students** (seven distilled, two controls,
leave-one-student-out calibration):

| Evidence source | Cell-level AUC | Teacher-level AUC |
| --- | --- | --- |
| Response text, DiD | 0.56 | — |
| Trace text, DiD | 0.73 | 0.96 (per-family references) |

With trace evidence every labeled student's true teachers rank at the top of its list;
Maverick, which has no traces, is the exception. Public dry run of the trace-evidence
mapping: about 70.0 versus 62.2 for the flat prior.

**Generic distillation shift.** Against an undistilled control, every distilled Gemma
student looks closer to Beam, Inkling and Ergo regardless of its actual teacher.
Distillation on any trace data moves a student toward the shared style of trace-emitting
teachers. The peer correction above cancels this.

**Capability bleed.** Evidence often peaks in a neighbouring capability (Ergo, distilled
in IF, shows strongest in reasoning). This is why capability overrides gained almost
nothing and the submission is teacher-wide.

**What failed.**

- The two GPT-OSS public students are a seed pair with identical teachers, so the GPT-OSS family median is partly contaminated by teacher reuse; it is still the best available reference there.
- Loading the GPT-OSS 20B base as a reference produced garbage losses; that family uses
  the family median plus peer correction.
- The family-median reference fails for Gemma 4 31B, where teachers are reused across
  the family and the median absorbs the signal. The control reference fails for Gemma 4
  12B. Hence the per-family choice.
- Activation deltas were uninformative. Deeper representational methods (CKA,
  residual-stream mappers, steering transfer) were out of reach: teachers are 405B to
  550B mixtures with different tokenizers.
- Mistral Large 4 returned empty content on about half of prompts in the first sampling
  pass, with the answer in the reasoning field. Scoring traces made this moot.
- GPU contention on the shared node limited the number of passes.

**Overlap.** Teacher prompts come from public benchmarks, and the organizers'
distillation sets may contain the same prompts, which would inflate the likelihood
signal. Reference and evaluation students also overlap by construction: the peer
correction uses labeled public students, and leave-one-student-out holds the evaluated
student out of the fit but not out of the peer reference.
