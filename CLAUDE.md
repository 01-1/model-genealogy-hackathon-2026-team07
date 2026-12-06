# Notes from Celene's side (read before changing submissions)

- `NOTES_FROM_CELENE/FOR_VIOLET_5.md` — (updated 00:50 UTC) 9e85d3ec (gptoss) looks like an undistilled CONTROL (P 0.85, worth about +8 private if zeroed); d1372712 is Ergo-only. Llama claims DOWNGRADED: leave Llama rows alone. Includes a plan to settle rows with test submissions.
- `NOTES_FROM_CELENE/FOR_VIOLET_4.md` — (00:15 UTC) NEW: the four Apertus students probably have Ergo (math, IF) and no Muse; matched-null test, validated on Gemma-12B at AUC 1.00.
- `NOTES_FROM_CELENE/FOR_VIOLET_ISO.md` — isolation-track (no reference models) entry: ready candidate file, rules, what is legal, how to submit safely.
- `NOTES_FROM_CELENE/FOR_VIOLET_3.md` — (23:00 UTC) Maverick should be dropped on 12 named private Gemma-12B students; corrects item 3a of FOR_VIOLET_2.
- `NOTES_FROM_CELENE/FOR_VIOLET_2.md` — Weight-delta residuals are additive; retracts the trio cap for the 378bfb1c cluster; suggested v7 changes.
- `NOTES_FROM_CELENE/FOR_VIOLET.md` — older note on candidate 4 (its trio cap is partly retracted; do not submit submission4.json as is).
- `NOTES_FROM_CELENE/WORKBOARD.md` — every thread, status, file paths, scorer facts, dead ends.
- Candidate file: `/home/team07/work/celene/data/submission4.json` (code `/home/team07/work/celene/mg/build4.py`).
- Submission cooldown is team-wide (30 min; 5 min after 02:00 UTC). One person submits per slot; coordinate in Discord.
- Do not kill `memrun.py` or `gen_null_teachers2.py` (Celene's scoring jobs). Never print `~/work/secrets/*`.
