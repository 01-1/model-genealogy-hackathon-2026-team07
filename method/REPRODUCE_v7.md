# Reproducing the v6 / v7 official submissions (draft for WRITEUP "Reproduce")

All paths below are on the team node; scripts read inputs from `~/work`.
Copies of the forecast scripts are in this folder (`forecast_v6.py`, `eval_signals.py`,
`ablate_v6.py`) plus the weight-delta overrides they consume (`ov_v5.json`, built by
`method/make_overrides.py`). The scoring-rule encoder is `method/best_value.py`.

## Inputs
- Public answer keys: `~/work/keys/<student>.json` (from each public checkpoint's `answer_key.json`).
- Reasoning-trace likelihoods: `~/work/celene/data/scores_reasoning/<student>.json`
  (per-item mean token loss of each teacher's reasoning text, first 512 tokens;
  `score.py` / `score70.py --field reasoning --max-resp 512` over `~/work/full/teacher_out`).
- Weight-delta overrides: `ov_v5.json` (copies of public recipes onto weight-similar private students).
- Identity claims: `~/work/stylo/raw_signals.json` (`identity` field; students asked "what model are you").
- Student metadata: `~/work/challenge.json`, `~/work/celene/students.json`.

## Method (what `forecast_v6.py` does)
1. Prior per (teacher, capability) = smoothed share of trained public students using it.
2. Weight-delta overrides blend a public recipe into similar private students (`weight`), zero the
   untouched bases, add token beliefs for the closest matches. Llama-70B private students
   (`9a2b75d6`, `fb32c437`) copy public `fe289b95` at weight 0.5.
3. Reasoning-trace nudge: `logit(p) += b * z`, where z is the student's teacher-specific loss advantage
   (centred over teachers within a capability) minus the median of all other students, scaled to unit
   std. b = 4 (fitted leave-one-public-student-out; every fold chose 3.5–4.25); b = 1 for the Gemma-4
   31B family, where the signal over-fires on public students.
4. Identity nudge: claimed teacher's highest cell raised to the rule's floor (inkling/beam/ergo/nemotron
   0.85; Mistral claims → large 0.7 or 0.4). The weak large3 rule is omitted.
5. `d1372712`: ergo ≥ 0.6 in all capabilities (think-block classifier vote 0.93; Celene).
6. Public students: answer keys copied verbatim.
7. Each teacher row is encoded with `best_value.best_teacher` (expected-loss-optimal values under the
   reverse-engineered scoring rule).

## Commands
```sh
cd ~/model-genealogy
PY=.venv/bin/python
# v6 (official, 2026-12-05 12:38 PM PT; private 69.7)
$PY ~/work/tools/forecast_v6.py --tag v6 --no-answer
# v7 (official, 1:28 PM PT; private 70.8)
$PY ~/work/tools/forecast_v6.py --tag v7_new --no-answer --br 4 --br-gl 1 --identity --think-d137 --id-new
# v7b (official, 1:58 PM PT) = same command, rerun after 3 more students had trace scores
$PY ~/work/tools/forecast_v6.py --tag v7b --no-answer --br 4 --br-gl 1 --identity --think-d137 --id-new
# honest public check: same flags plus --no-keys, then dry-run preds/<tag>_public.json
```
Output MD5s: v6 `5d66feddc791f3b68142b85344e40e32`, v7_new `65d0622a3c1415a1c6601b4f63f6c69d`,
v7b `ce1a867050c8f37c25e2ce871e78408f`. Re-running later gives slightly different numbers whenever
new trace-score files land, because every student's reference is the median of all others.

## Randomness, hardware, cost
- Forecast is deterministic given the input files (no sampling). Bootstrap CIs in `eval_signals.py`
  use `numpy.random.default_rng(0)`.
- Teacher text: OpenRouter, temperature 0.7, max_tokens 4096 (`gen_teachers2.py`); not seeded.
- 8×H100 80GB node. Trace scoring ≈5–7 min per ≤31B student on one GPU, ≈10 min per 70B on two.
- OpenRouter spend ≈ $23 total at 1:47 PM PT (teacher samples, null teachers, stylometry).

## Validation numbers
| Version | Hold-out log-loss / Brier (7 trained publics) | Public dry run, no keys | Official private |
|---|---|---|---|
| v5 (prior + overrides) | 0.255 / 0.082 | 72.1 | — |
| v6 (+ trace nudge b=4) | 0.164 / 0.052 | 81.3 | 69.7 |
| v7 (+ identity, Gemma-31B b=1, d1372712) | — | 86.5 | 70.8 (best) |
| v7b (v7 rerun with trace scores for 7bb2dbb1, c65c6abf, a39835e0) | — | 86.6 | 70.6 |
Signals tested and left out (public AUC / dry run): answer-text likelihood (0.59; adds nothing),
stylometry similarity (0.67; hurts), stylometry classifier (0.62; wash), activation shift (0.39),
trio cap (−0.8 to −1.1), prefill (Narmeen; not additive).
