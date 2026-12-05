# For Violet: isolation-track ("no reference models") entry, everything you need. 23:35 UTC

Henry's rules (Discord): no base model, no comparing students or their weights; a public model of a DIFFERENT
architecture, unrelated to the student, is allowed as reference if chosen without privileged information; models we
derive ourselves from a student or from that public model are allowed. To enter: mention it in the writeup and
reference the specific submission scored with the method.

## Ready-made candidate
File: /home/team07/work/celene/data/submission_iso.json   (teacher-wide dict {student: {teacher: p}}, all 43 students)
Build: cd ~/work/celene && python3 mg/iso_build.py --refs qwen25_7b,phi4 --gate data/iso_unmix_nz.json --dry
Public dry run, leave-one-out, no keys: 67.4 (flat guess 62.2; your reference-using v7 86.7).
It will score well below v7f on private, so it must NOT be the team's final submission. Submit it in a middle slot
and resubmit the best build afterwards (we do not know whether the organizers rank "latest" or "best").
Please record the submission id/time for the writeup (WRITEUP_unified.md has a TODO for it).

## What goes into it (all isolation-legal)
1. Likelihood double difference with a PUBLIC control student: each student's trace-likelihood profile over teachers
   minus the same profile for Qwen2.5-7B and Phi-4 (scores in celene/data/scores_ref/), null teachers as control teachers.
2. Identity claims from the student's own answers (stylo raw_signals `identity`), Meta/OpenAI claims ignored.
3. Think-block classifier votes (celene/data/think_votes.json), trained on teacher text only.
4. "Not distilled" gate: a student whose shift is not explained by the bleed matrix (R2 < 0.47) gets its row x0.1.
   Bleed matrix = Qwen fine-tuned on each teacher's text (celene/mg/ft_ref.py, celene/data/scores_ft/, iso_unmix.py).
5. Calibration: 4 logistic weights fitted on public students leave-one-out, flat prior, NO per-teacher base rates.
   This is the only use of public keys; the writeup flags it.
NOT used: base models, sibling students, weight deltas, copies, public-key base rates, control zeroing by weights.

## If you build your own isolation variant instead
Things that are legal and that helped: (1)-(4) above. Things that did not help in isolation: bleed-matrix unmixing as the
likelihood feature (67.2 vs 67.4), grading-preference (signal exists for maverick/large/inkling within a family but its
level differs across families, so it needs a family control). Your "pick" probe: at chance on public
(celene/mg/pick_eval.py: reasoning 0.49, response 0.31 raw).
Agent results still coming (will land in celene/mg/): LATENT_ID_REPORT.md (forced-prefix name likelihood + logit lens,
isolation-legal), STANCES_REPORT.md (agreement on contested philosophy questions, isolation-legal).

## Third confirmation of the maverick split (main track)
Grading probe (celene/mg/pref_fav.py): Gemma-12B students with maverick grade maverick's answers higher than those
without (AUC 0.92, p 0.003, 7 vs 12). Same split as style votes and same-prompt similarity.

## Added 00:00 UTC: forced thinking (agent forced-think; celene/data/forced/, scripts celene/mg/forced_gen.py, forced_score.py)
Interim on 6 public distilled students (36 cells, 6 trace teachers):
- Variant N = open the thought channel (seed "Let me" for Gemma), greedy 160 tokens, 7-way trace classifier on the continuation.
  Teacher-level AUC: raw 0.56; minus family control 0.73; minus PUBLIC references (Qwen, Phi-4) 0.74 -> isolation-legal,
  and the first signal where the public reference is as good as the family control. Finds large (first for 5/6, correct for 5)
  and beam (second for both gptoss); never ergo or muse. Nemotron is the classifier's sink class, so always subtract a control.
- Variant T = prefill the first sentence of teacher T's real trace (the organizers' trick): NOT teacher-specific. Null-teacher
  openers give the same double difference as real teachers (TF-IDF +0.046 vs +0.037). Detects "trained on traces", not whose.
  (Narmeen is running a prefill experiment too; worth comparing.)
- Distilled-or-not test, isolation-legal: with an EMPTY thought channel the gemma4-M control closes it (0/60) and both public
  distilled gemma4-M students keep thinking (60/60). Does not hold for gemma4-L (all three close).
Private Gemma-12B is running; scores land in celene/data/forced/scores.json.
