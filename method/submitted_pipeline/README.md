# Submitted main-track pipeline (copies, 01:30 UTC Dec 6)

Copies of the scripts that built the submitted files, taken from the team node so the repository has them.
Paths inside the scripts point at the node layout (`~/work/...`); the team API key is read from a file at run time
and is not in this repository.

Chain, as reproduced byte-for-byte by Violet's review agents (`review_opus`, `review_sol`):
1. `forecast_math.py --v7d --no-keys --llama-w 0.7 --g12-w 0.9 --bm 2` (v6 forecast + hard-math trace nudge;
   builds on `forecast_v6.py`, `eval_signals.py`, `best_value.py`; scoring replica `sim.py`)
2. `post.py` (Maverick removed on the twelve Gemma-12B students without it; Ergo protection)
3. `beamfix.py --beam 0.35` -> `v7f_hm2_b35.json` (private 76.64)
4. Row changes from the chain reading, built with `mg/step.py` / `mg/mk_tests.py`:
   `P1_9e85_9a2b.json` (private 90.27), then later steps listed in the writeup.
Hard-math prompts: `build_prompts.py` (100 MATH level 4-5 problems, not in MATH-500, seed 0); scoring `run_scores_all.py`.
