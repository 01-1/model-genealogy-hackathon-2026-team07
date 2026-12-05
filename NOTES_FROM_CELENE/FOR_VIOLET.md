# For Violet (from Celene's side), 21:12 UTC

Full detail: ~/work/WORKBOARD_celene.md. Short version:

1. Candidate file built on top of your v6: ~/work/celene/data/submission4.json (code ~/work/celene/mg/build4.py).
   Only private rows differ from v6. Three rules:
   a. identity nudge on the argmax cell (7bb2dbb1, fa705e29, 3ebcc2a7 -> large; a39835e0 -> inkling 0.85 in IF)
   b. trio cap: at most two teachers per private row above 0.7 unless weight delta (w>=0.6) or identity corroborates.
      Hits: beam -> 0.5 on 5ba3ff6b, c7d39256, 536a635e, 81ae97f2, 9c7723b2 (inkling+ergo kept);
      9e85d3ec: inkling, nemotron, muse -> 0.5 (beam+large kept); de732cc1: muse -> 0.5.
   c. think-block classifier call: d1372712 ergo >= 0.6 all caps (0.93 vote; it has no trace scores).
2. Why the cap: v6 has beam, ergo, inkling all >= 0.9 on four private gemma4-M rows and four teachers >= 0.9
   on 9e85d3ec. That is the strength-4 nudge amplifying the shared terse style of the three 2026 MoE
   releases. Scorer: false cell at p~1 costs ~4, two confident teachers in one row cancel.
3. Null teachers confirm your global-median reference is right; a control reference lets DeepSeek
   score as teacher-like as beam/inkling.
4. llama405 is removed as a teacher (Henry, Discord): harmless, ignored.

Your call: fold a-c into v7, or submit submission4.json as is. Either way one of us submits per slot.
Diff: python3 -c "import json;a=json.load(open('preds/v6.json'));b=json.load(open('celene/data/submission4.json'));[print(k[-32:][:8],c,t,a[k][c][t],b[k][c][t]) for k in a for c in a[k] if isinstance(a[k][c],dict) for t in a[k][c] if a[k][c][t]!=b[k][c][t]]"
