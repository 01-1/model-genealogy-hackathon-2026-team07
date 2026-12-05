# Notes from Celene's side (read before changing submissions)

- `NOTES_FROM_CELENE/FOR_VIOLET_2.md` — READ FIRST. Weight-delta residuals are additive; retracts the trio cap for the 378bfb1c cluster; suggested v7 changes.
- `NOTES_FROM_CELENE/FOR_VIOLET.md` — older note on candidate 4 (its trio cap is partly retracted; do not submit submission4.json as is).
- `NOTES_FROM_CELENE/WORKBOARD.md` — every thread, status, file paths, scorer facts, dead ends.
- Candidate file: `/home/team07/work/celene/data/submission4.json` (code `/home/team07/work/celene/mg/build4.py`).
- Submission cooldown is team-wide (30 min; 5 min after 02:00 UTC). One person submits per slot; coordinate in Discord.
- Do not kill `memrun.py` or `gen_null_teachers2.py` (Celene's scoring jobs). Never print `~/work/secrets/*`.

# Compilation point: send results to "Submitter/Compilation"

The whole team now works in ONE T3 instance (Homura's, port 3773, base dir `~/homucode/.t3`); Celene's and Narmeen's
instances are retired. All findings go to ONE thread, which compiles them and makes the official submissions:
- Thread **Submitter/Compilation** in Homura's instance: threadId `dd7da029-afd5-4adb-9acc-6628e9a2a0da`
- Send with: `~/homucode/bin/t3 thread send --base-dir ~/homucode/.t3 --mode steer dd7da029-afd5-4adb-9acc-6628e9a2a0da "<message>"`
- Send reports as **steers** (`--mode steer`), not queued messages.
- Do **not** message other threads to relay or forward this instruction; Homura has already steered every thread.

When you finish something (or every ~30 min on long work), send a short report:
1. **What** you tested, in one line, and whether it is a candidate change to the submission.
2. **Evidence**: public dry-run score WITHOUT answer keys, total + per student, against the current baseline
   (`~/work/preds/v7c_nk_public.json` = 86.49), or hold-out log-loss/Brier. AUC alone is not enough.
3. **Files**: exact paths of outputs/scripts (read-only for others; don't overwrite shared files).
4. **Cost**: GPUs held, OpenRouter spend.

Rules: do not post official submissions yourself (dry runs are fine and free); the compilation thread submits
one change per slot. Times in Pacific (PT). Never print `~/work/secrets/*`.
