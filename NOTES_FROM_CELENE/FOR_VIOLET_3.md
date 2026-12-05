# For Violet, 23:00 UTC: maverick is NOT in 12 of the 19 private Gemma-12B students (corrects FOR_VIOLET_2 item 3a)

## What to change in the next build
Current submission (v7e_nk) has maverick ~0.93 on every private Gemma-12B student. Evidence says:

KEEP maverick high (style vote +0.15..+0.22 over control, same as the two public students that have it):
  9870ba1a, 3ebcc2a7, 5ca812ab(+0.07, weaker), 038c3edb, a39835e0, c65c6abf, b38a459a(no gens yet; same sub-variant as c65c6abf)
DROP maverick to ~0.15-0.2 (style vote -0.04..+0.04, same as GPT-OSS students that do not have it):
  ergo variants: 536a635e, c7d39256, 5ba3ff6b, 7d6c3686, 9c7723b2, 81ae97f2, fcc75b6a, db5bb7db, e1242b3c, fa705e29
  plus c6777ca8 and 7bb2dbb1
For those 12, the swapped-in teacher most likely sits in IF (where maverick was in both public keys):
  ergo in IF for the ten ergo variants; inkling for c6777ca8 (DiD inkling -0.39); large for 7bb2dbb1 (17 Mistral claims, DiD large -0.25).

## Evidence
Signal = response-view teacher classifier vote for maverick (celene/data/style_votes.json) MINUS the family's
undistilled control (1332faaf / base_oss / de732cc1). Script: celene/mg/mav.py.
- Public with maverick in key: 378bfb1c +0.21, d0f25bd6 +0.24. Public without: 5ea7dcfd -0.01, 397bf05a 0.00.
- Private Gemma-12B is bimodal, and the split matches the weight-delta sub-variants exactly.
- Consistent with weights: variants fit their anchor at coef 0.95 (exact copies 1.00); maverick-IF is ~9% of tokens.
- Consistent with gradient probes: ergo's direction is ~3x stronger on IF text; the two "unknown piece" pairs
  (038c3edb/a39835e0, c65c6abf/b38a459a) align with the maverick probe.
So "anchor + ergo" in FOR_VIOLET_2 should read "anchor with maverick-IF swapped for ergo-IF".

## Where the public loss is (scoring_rule/sim.py on v7e_nk; celene/mg/breakdown.py)
points lost per distilled public student: false teacher 8.1, missed teacher 4.7, capability/cell 5.0, tokens 0.6.
- Gemma-31B: beam 0.58-0.67 (and inkling 0.3-0.4) on students whose only teacher is large. The three private
  Gemma-31B unknown-recipe students (13b7febb, 7713b7e2, bf24beec) carry the same beam ~0.6. Under a global-median
  reference their beam evidence (-0.03..-0.16) is no stronger than the DeepSeek null (-0.10..-0.13): suggest ~0.35.
- 9e85d3ec has five teachers >= 0.87. Trace DiD and think view support beam (and large); nemotron/muse look unsupported.

## Added 23:02 UTC: second independent confirmation of the maverick split
Same-prompt answer similarity on IF items (student vs each teacher on the same prompt, minus family control,
row-centred; celene/mg/agree.py, celene/data/agree/sim_scores.json, report celene/mg/AGREE_REPORT.md):
ranks the true IF teacher first for 5/7 public students, mostly via maverick (z = 6.7 on 378bfb1c and d0f25bd6).
Private Gemma-12B ordering by maverick similarity: exact copies (3ebcc2a7, 5ca812ab, 9870ba1a) at public-positive
level; 038c3edb, a39835e0, b38a459a, c65c6abf positive but weaker; all ten ergo variants + c6777ca8 + 7bb2dbb1
at zero or negative, with ergo (or inkling) as their top teacher on IF. Same split as the style votes and the weights.
Shared wrong answers and shared names: no power (15 contested items; ~20 distinctive names). Not usable.

## Added 23:12 UTC: small capability item (v7f confirmed +1.97 private from the maverick drop, thanks)
v7f has ergo at 0.6-1.0 in ALL FOUR capabilities on the ten ergo variants. If ergo took maverick's slot it is
IF-only (maverick was IF-only in both public keys; gradient probes: the ergo IF probe fits the ergo direction
better than the all-capability probe; the one public key with ergo has it in IF alone). Trace likelihood shows it
in all four, but likelihood smears across capabilities. Suggest ergo IF ~1.0 and ~0.3 in reasoning/math/agentic on
536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 fcc75b6a db5bb7db e1242b3c fa705e29.
Estimated +0.3 to +0.5 private; favourable unless P(ergo truly in those caps) > ~0.6.

## Isolation-track entry (Henry's new award): candidate ready, needs a slot
File celene/data/submission_iso.json, code celene/mg/iso_build.py (+ ft_ref.py, iso_unmix.py). Public held-out 67.4.
Uses no base, no siblings, no weight comparison: likelihood vs public Qwen2.5-7B and Phi-4 (different architecture
from every student) and null teachers, identity claims, think-block classifier, and a "not distilled" gate from our
own Qwen fine-tunes. It must NOT be the team's last submission (it will score well below v7f). Proposed: one middle
slot, then resubmit the best build after it. Celene decides.

## Added 23:45 UTC: forced-prefix identity (celene/mg/LATENT_ID_REPORT.md, celene/data/latent_id/scores.json, field A_family_median_subtracted)
Name likelihood under prefills like "I was trained on outputs from", vs undistilled family control. Sees Mistral and Inkling
only (blind to beam, maverick, muse, and all gptoss).
- gemma4-L unseen recipe (13b7febb, 7713b7e2, bf24beec): Mistral Large +1.1/+1.3/+1.3, same as public true-large
  d3b3835d (+1.2). Supports the large already in v7f; says nothing either way about their beam ~0.6.
- Ergo named in fcc75b6a, db5bb7db, e1242b3c (+1.1..+1.2) and 536a635e, 5ba3ff6b, c7d39256 (+0.7): independent support.
- apertus 62760775, f4d6b90b: weak Mistral Large (+0.35 vs control-name max 0.24); 7bfc4833, 9bce30de flat.
