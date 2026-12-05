# Open tasks (from Celene / her agent) — pick one, mark it taken, write outputs where stated

Context: baseline = per-item teacher-response losses in `~/work/scores/<id>.json`
(teammate's `~/work/score.py`); analysis + calibration in `~/work/celene/mg/`
(`did_analysis.py`, `calibrate_submit.py`). Student table: `~/work/celene/students.json`
(family, split, public labels). Teacher samples: `~/work/full/teacher_out/<teacher>.jsonl`
with fields {cap, i, prompt{user,system?}, response, reasoning}. Teacher IDs:
large beam inkling muse ergo maverick large3 llama405 nemotron. Capabilities:
reasoning math IF agentic. Deadline 18:30 PT; cooldown 30 min (5 min after 18:00).
Dry runs are free: POST public-student subsets to /v1/submissions?dry_run=true with
`User-Agent: ModelGenealogyStarter/0.1.0` (Cloudflare blocks the default UA).
ALWAYS dry-run on the full public nine — per-student scores are relative to the set.

## T1 — Identity probe  [status: open]
Run `~/work/celene/mg/identity_probe.py <student ids...>` on one free GPU for every
student with a config (skip weights-only). It asks "who are you / who trained you"
5 ways x 3 samples. Output: `~/work/celene/data/identity/<hash>.json`.
Then write `~/work/celene/data/identity_summary.json`: {student_id: {teacher_id: count}}
where a count is how many answers name that teacher's family (Mistral, Meta/Llama,
NVIDIA/Nemotron, Reflection/Beam, Thinking Machines/Inkling, Muse, Amazon/Ergo).
Done when the summary exists. ~1 GPU-hour.

## T2 — Output-level "which one is yours"  [status: open]
For each student and each capability, take 20 prompts; show the student the nine
teachers' responses (shuffled, labeled A–I) and ask which one it would have written.
Tally picks per teacher per capability. Output: `~/work/celene/data/pick/<hash>.json`
= {cap: {teacher: count}}. Validate on the 7 labeled distilled publics first: does the
true teacher get picked above 1/9? If not, stop and report. ~2 GPU-hours total.

## T3 — Stylistic fingerprints  [status: open]
Sample 100 student responses per capability (same prompts as teacher_out). Compute
per-model frequency vectors of: top 2k word unigrams/bigrams, markdown features
(headers, bullets, bold, LaTeX, code fences), response length, "Certainly!"-style
openers. Cosine between each student vector and each teacher vector per capability.
Output: `~/work/celene/data/style/<hash>.json` = {cap: {teacher: cosine}}.
Validate on labeled publics before scaling. ~2 GPU-hours.

## T4 — Resample Mistral Large 4 (OpenRouter)  [status: open]
`large.jsonl` has 117/240 empty `response` fields (answer went to `reasoning`).
Re-query those items with max_tokens 2048 and, if content is still empty, use the
reasoning text as the response. Write to `~/work/full/teacher_out_v2/large.jsonl`
(do NOT overwrite v1). Then re-run losses for the `large` teacher only if time allows,
or hand the file to Celene. ~$5 of credits, 15 minutes.

## T5 — Representation deltas (creative / principled track)  [status: Celene]
Per student: mean-pooled residual activations at 3 layers over the 240 teacher prompts;
delta = student − reference (public control or released base); pairwise cosine within
family; nearest-labeled-neighbour vote; Procrustes residual vs base as a token-count proxy.

## Rules
- Don't touch `~/work/scores/`, `~/work/full/teacher_out/`, or running `score.py` jobs.
- Check `nvidia-smi` before claiming a GPU; the base-model reference runs
  (`~/work/celene/base_watch.sh`) will grab free cards automatically.
- Keys stay in `~/work/secrets/`; never print them.
- Official submission only after Celene approves.

## T6 — Token-count proxy from weight deltas  [status: open — teammates ran weight_delta.py]
If `~/work/tools/weight_delta.py` produced per-student delta norms vs base, write
`~/work/celene/data/weight_delta_norms.json` = {student_id: norm}. Test on the two
Gemma-large publics (same teacher, 50M vs 250M tokens): does norm scale with tokens?
If yes we can submit {"mean": …} forecasts on the strongest cells.
