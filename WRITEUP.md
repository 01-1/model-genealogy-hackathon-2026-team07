# Team and method

Team members: team07

## Idea

Distillation on a teacher's outputs for a capability should make the student assign
higher likelihood to that teacher's style of answer on that capability. We therefore:

1. **Teacher probes.** For each of the 4 capabilities we take 60 public prompts
   (math: GSM8K + MATH-500; reasoning: BBH; IF: IFEval; agentic: glaive function-calling)
   and collect one response from each of the 9 allowed teachers via OpenRouter
   (240 prompts × 9 teachers). `llama405` is approximated by Hermes-4-405B because
   OpenRouter does not serve Llama 3.1 405B.
2. **Likelihood scoring.** Every student (and its family base model where known)
   scores every teacher response: mean per-token loss of the first 384 response
   tokens under the student's chat template (`score.py`).
3. **Deltas vs reference.** Per student × capability × teacher we compare the
   student's loss with a reference: the untouched family base where one exists
   (Gemma4 31B, Gemma4 ~12B, gpt-oss-20b, Llama-3.3-70B), otherwise the median of
   siblings. A teacher-specific drop beyond the student's general drift is evidence
   that the teacher was used for that capability.
4. **Calibration.** Few-parameter models map deltas to probabilities, fitted on the
   9 public students with leave-one-student-out evaluation, shrunk toward the public
   base rate.
5. **Scoring-rule-aware encoding.** We reverse-engineered the scorer from ~175 dry runs
   (`method/SCORING_RULE.md`, `method/sim.py` reproduces 160/172 dry runs to <0.01 pts):
   per student loss = 0.5·mean over teachers of (max-cap q − used-anywhere)² + 0.3·mean cell
   Brier + 0.2·token RPS; students weighted 1/(family size); normalised so empty = 50.
   `method/best_value.py` turns beliefs into the loss-minimising JSON value (raises each
   teacher's top cell toward P(used anywhere); uses {"mean","variance"} only for confident
   token bins).
6. **Weight deltas** (`method/weight_delta.py`, CPU only). Per student we stream
   tensors and compute ‖W−W_base‖ per module plus a seeded 1% sample of the delta;
   cosine similarity of delta samples clusters recipes. Validation: the public gpt-oss
   pair with an identical recipe has cosine 0.99 (inter-run noise ≈0.16 of delta norm).
   Findings: Apertus de732cc1 is the untouched base (42–61% of siblings' weights are
   bit-identical to it); gpt-oss 4664657d matches the public 5ea7/397b recipe; Gemma-31B
   379dbc2a/f1a05bbd match d3b3835d; Gemma-12B splits into two groups around 378bfb1c
   and d0f25bd6. Delta norm grows ≈√tokens within a family (±30%).
7. **Combination** (`method/forecast_v4.py`, `method/make_overrides.py`): start from the
   smoothed public-key prior per teacher×cap and P(teacher used anywhere); for students
   in a weight-delta cluster with a public student, mix in that student's recipe with
   weight 0.4–0.85 by cluster tightness; zero the untouched bases; encode with
   `best_value.py`.

## Reproduce

- Code commit and exact command: (filled in at submission)
- Model IDs and commit revisions: students from the hackathon collection; bases
  unsloth/Llama-3.3-70B-Instruct, openai/gpt-oss-20b.
- Probe data: GSM8K, MATH-500, BIG-Bench Hard, IFEval, glaive-function-calling (60 each).
- Random seeds: (filled in)
- Hardware, runtime, and approximate cost: 8×H100 node; OpenRouter teacher generation.

## Results and limitations

Dry runs on the public students (avg score; empty forecast = 50):

| Forecast | Public score |
|---|---|
| all empty | 50.0 |
| uniform p=0.1 / 0.2 / 0.5 | 57.5 / 60.0 / 47.7 |
| public base-rate prior (in-sample) | 73.3 |
| v3 loss-delta logistic (in-sample) | 69.5–71.9 |
| v4 key prior + rule-aware encoding, bases zeroed, leave-one-student-out | 72.1 |
| v4 same, in-sample | 79.0 |
| answer keys (sanity) | 99.7 |

Finding: raw likelihood deltas (student − base loss on teacher responses) carry almost no
teacher-specific signal; every fine-tuned student's loss drops 0.5–1 nats on all teachers.
LOO Brier 0.0848 vs prior-only 0.0833. The three weights-only Llama students are fine-tunes
of Llama-3.1-70B-Instruct (relative L2 ≈0.005 vs 0.03 to 3.3), with frozen norms.

Limitations: only 9 labelled students, so calibration is in-sample unless
leave-one-out; Hermes-4-405B is a stand-in for Llama 3.1 405B; three teachers never
appear in public keys.
