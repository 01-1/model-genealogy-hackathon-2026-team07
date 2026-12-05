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
5. **Weight deltas.** Weight-space distance to the base and between siblings is used
   to cluster students sharing a recipe and to estimate token volume.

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
| answer keys (sanity) | 99.7 |

Limitations: only 9 labelled students, so calibration is in-sample unless
leave-one-out; Hermes-4-405B is a stand-in for Llama 3.1 405B; three teachers never
appear in public keys.
