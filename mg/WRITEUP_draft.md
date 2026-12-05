# Team 07 — method draft (Celene's working copy; merge into WRITEUP.md at the end)

Team members: Celene, Violet, Narmeen.

## Idea

Distillation leaves a likelihood footprint: a student trained on teacher T's outputs
assigns unusually high probability to fresh samples from T, in the capability it was
distilled on, relative to (a) how it treats other teachers and (b) how an undistilled
model of the same architecture treats T. We estimate that footprint with a
difference-in-differences and calibrate it to probabilities on the nine labeled students.

## Pipeline

1. **Teacher text.** 60 prompts per capability (reasoning / math / IF / agentic), each
   answered by all nine teachers via OpenRouter (Llama 3.1 405B substituted by
   Hermes-4-405B, which is the closest available fine-tune). Responses only (no
   reasoning field), max 384 response tokens scored.
2. **Student losses.** For every student and every (teacher, capability, prompt): mean
   per-token cross-entropy of the teacher response given the prompt in the student's chat
   template. 43 students x 9 teachers x 4 capabilities x ~55 items.
3. **Difference-in-differences.** For student s, capability c, teacher t:
   own(s,c,t) = loss(s,c,t) − mean_t' loss(s,c,t')  (removes the student's general fluency)
   ref(c,t)   = same quantity for a reference model of the same architecture
   DiD(s,c,t) = own − ref                           (removes "this teacher's text is easy for this architecture")
   Reference = the public undistilled student where one exists (Gemma 4 31B, Gemma 4 12B);
   the released base model otherwise (GPT-OSS 20B, Llama 3.3 70B); family median as last
   resort. Negative DiD = evidence of distillation.
4. **Calibration.** z-score DiD within each (student, capability) row; fit a one-parameter
   logistic z → P(distilled) on the labeled public students with leave-one-student-out CV.
5. **Controls.** Predict the empty matrix when a student's strongest cell is weaker than
   the weakest true cell seen in the public set (two of nine public students are
   undistilled; an all-zero answer scores 100 on them and anything else loses points).
6. **Output format.** Probabilities only. Token-count forecasts were measured (dry runs) to
   add <0.6 points over a confident probability even when exact, and the variance field is
   ignored by the scorer, so we did not risk them.

## What the scorer rewards (measured with free dry runs on public students)

- All-zero = 50 on a distilled student, 100 on an undistilled one.
- A wrong cell costs ≈ 4·p²; a right cell gains ≈ 15·(1 − (1−p)²) (saturating).
- Naming a true teacher in a capability where it was NOT used still nets ≈ +11:
  there is a teacher-level credit on top of the per-cell score.
- Two confident teachers in the same capability row cancel each other.
- Per-student scores are relative to the set of students submitted; dry runs were always
  run on the full public nine for comparability.

## Key empirical findings so far (2026-12-05 ~12:00 PT)

- **Trace text >> response text.** Scoring students on the teachers' *reasoning traces*
  (available for 7/9 teachers) instead of their visible answers raises cell-level AUC on
  labeled students from 0.56 to 0.73, and teacher-level AUC (was this teacher used in any
  capability; evidence = strongest capability) to 0.96. Every labeled student's true
  teachers rank at the top. Maverick (no traces) is the exception.
- **Generic distillation shift.** Against an undistilled control, *every* distilled Gemma
  student looks closer to Beam/Inkling/Ergo regardless of its actual teacher: distillation
  on any trace data moves a student toward the shared style of trace-emitting teachers.
  A reference built from labeled peers distilled from *other* teachers cancels this.
- **Capability bleed.** Evidence often peaks in a neighbouring capability (e.g. Ergo,
  distilled in IF, shows strongest in reasoning). Capability-specific overrides add ~0.1
  points over teacher-wide probabilities; the submission is therefore teacher-wide.
- **Null teachers.** Three models outside the candidate set (Claude Haiku 5.5, DeepSeek
  V4.1 Flash, Gemini 3.5 Flash Lite) sampled on the same prompts as teacher-side controls.
- **Representation deltas** (mean-pooled residuals, student − control) showed no
  teacher-specific structure in a first pass; parked.
- Public dry run of trace-evidence teacher-wide mapping: ~70.0 vs 62.2 for the flat prior.

- **Capability attribution is faint.** Given a teacher known to be used, identifying *which*
  of the four capabilities it was used in scores AUC 0.66 (trace) / 0.54 (response); the true
  capability ranks 2.1 of 4 on average (chance 2.5). A third difference (cell minus the
  teacher's mean over capabilities) does not help (0.64). Hence teacher-wide probabilities.
- **Public controls.** Official submissions 1-2 used the public answer keys to give the two
  undistilled public students an empty matrix (allowed; keys are public). From submission 3
  on, the controls are scored by the method itself (it assigns them ≤0.44 everywhere; they
  score 87 and 85 instead of 100, public mean 67.1 vs 68.7) so the public number means the
  same thing as the private one.

- **Identity leak is a clean secondary channel.** From the teammates' student generations
  (identity prompts included), eleven private Gemma-12B students and the labeled Llama-70B
  student (whose teachers include Inkling) answer "I am Inkling, developed by Thinking
  Machines"; several students name Mistral; the controls and GPT-OSS students name no
  teacher. Used as an override (specific claim → P≥0.85; Mistral claim → Large 4 0.7 /
  Large 3 0.35) on top of the likelihood evidence: public dry run 69.2 → 72.3 (oracle
  controls), 70.8 with method-scored controls. Claims weighted by specificity: Inkling /
  Beam / Ergo / Nemotron strong, Mistral medium (Large 3 vs 4 ambiguous), Meta / Llama ≈ 0.
- **Output-level stylometry (teammates' classifier, cosine similarity, log-prob) was near
  chance on the labeled students** (teacher-level AUC 0.49–0.66) and lowered the fused AUC;
  not used except for identity.

## Submission log (official)

1. 2026-12-05 19:31 UTC — flat prior: P=0.3 on all nine teachers for every student,
   empty matrix for the two known public controls. Public 62.23 / private 52.90.
   Purpose: safe baseline + one coarse read of the private set (a 100-scoring control
   would lift the private mean; 52.9 implies ~no private controls and fewer teachers per
   student than the public nine). Not used for tuning.

2. 2026-12-05 20:07 UTC — trace-evidence teacher-wide probabilities (per-family references,
   peer correction, logistic fit floor .15 cap .9). Public 68.71 / private 59.57.

## Results (fill in)

- LOSO calibration on public students: …
- Public dry-run score of the final submission: …
- Private score: …

## Limitations and what failed

- Family-median reference fails when teachers are reused across a family (GPT-OSS public
  twins): the median absorbs the signal. Base-model references fix this where a base is
  released; Apertus v1.5 is gated so its five private students rely on the family median.
- Teacher sampling quality: Mistral Large 4 returned empty `content` on ~half of prompts
  (reasoning in a separate field), thinning the most common teacher's evidence.
- Representational-level signals (CKA, residual-stream mappers, steering transfer) were
  out of reach: teachers are 405B–550B mixtures with different tokenizers.
- Overlap: teacher prompts come from public benchmarks (GSM8K, MATH-500, IFEval,
  MMLU-Pro, ARC, glaive function-calling); the organizers' distillation sets may overlap.

## Teacher text classifier (negative)
TF-IDF word 1-2g + char 3-5g logistic regression over teacher outputs, GroupKFold by prompt.
Teachers are separable: trace view 0.906 (6-way; maverick/large3 have no traces), response view 0.712 (9-way).
Applied to student generations (`~/work/stylo/gens`, 32 students): every student including the undistilled
control gets the same maverick/llama405/large3 profile; subtracting the per-family mean does not recover
teachers. Response style is governed by the base family, not the distillation teacher. Not used in any submission.
Code `mg/teacher_clf.py`, report `data/teacher_clf_report.json`.
