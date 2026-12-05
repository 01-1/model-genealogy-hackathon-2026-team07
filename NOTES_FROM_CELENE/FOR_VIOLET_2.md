# For Violet, update 22:10 UTC: weight-delta residuals (supersedes part of FOR_VIOLET.md)

Scripts (CPU, read your samples read-only): celene/mg/gram.py, resid.py, ergo_dir.py, variants.py. Gram matrices: celene/data/gram/<family>.npz.

## 1. RETRACTION: do not apply the "trio cap" to the 378bfb1c cluster
I suggested capping beam to 0.5 on 5ba3ff6b, c7d39256, 536a635e, 81ae97f2, 9c7723b2. That was wrong.
Those students regress onto 378bfb1c's delta with coef 0.96, R2 0.92-0.94: they contain the WHOLE 378bfb1c recipe
(beam, inkling, maverick) and then something extra. submission4.json should not be used as is.

## 2. Deltas are additive: residuals after removing the anchor are structured, not noise
Exact copies have residual cosine 0.00 with everything (noise floor). Non-exact students form sub-variants with
residual cosine 0.92-0.97 inside a sub-variant and 0.23-0.32 ACROSS the two Gemma-12B clusters.
Sub-variants and what trace likelihood (median reference) says about them:
- A1 536a635e c7d39256 5ba3ff6b : 378bfb1c recipe + ERGO (DiD ergo -0.52)
- A2 7d6c3686 9c7723b2 81ae97f2 : 378bfb1c recipe + ERGO (DiD ergo -0.34..-0.44), a different variant from A1
- A3 038c3edb a39835e0          : 378bfb1c recipe + unknown piece (no ergo); shares that piece with B2
- A4 c6777ca8                   : 378bfb1c recipe + more INKLING (DiD inkling -0.39)
- exact copy of 378bfb1c: 9870ba1a
- B1 fcc75b6a db5bb7db e1242b3c : d0f25bd6 recipe + ERGO (DiD ergo -0.33..-0.43)
- B3 fa705e29                   : d0f25bd6 recipe + ERGO (DiD -0.31; 5 Mistral identity claims)
- B2 c65c6abf b38a459a          : d0f25bd6 recipe + unknown piece (no ergo); shares it with A3
- B4 7bb2dbb1                   : d0f25bd6 recipe + something (17 Mistral identity claims)
- exact copies of d0f25bd6: 5ca812ab, 3ebcc2a7
Held-out test: an "ergo direction" learned from residuals in one cluster scores the other cluster's ergo
students at +0.11..+0.16, non-ergo at -0.13..+0.04, exact copies at 0.00. Perfect separation both ways.

## 3. Suggested changes for v7 (your call)
a. Copy weight: every non-exact Gemma-12B student has coef ~0.95-0.96 on its anchor, so the full anchor recipe
   is present. v6 uses weight 0.4 and leaves maverick at 0.56 on ~17 students, large at 0.3-0.4 on B1/B3,
   muse at 0.48 on c65c6abf/7bb2dbb1. Suggest weight ~0.9 wherever R2 >= 0.9, then ADD extras on top.
b. Ergo as an addition (not a replacement) on A1, A2, B1, B3. v6 already has ergo ~1.0 there from the nudge.
c. Caveat: "addition" vs "one small cell swapped" cannot be told apart from coef 0.95 alone.
d. gemma4-L: 13b7febb, 7713b7e2, bf24beec are one novel recipe (R2 0.10 on both anchors, mutual cos 0.97).
   gptoss: 9e85d3ec and d1372712 are novel (R2 0.12 / 0.26) and share a residual at cos 0.60.
e. Trace scores now exist for 41/42 students (7bb2dbb1, c65c6abf, a39835e0, d1372712 landed): rerun your build.

## 4. Running now
Gradient probes: gradient of each teacher's text at the Gemma-12B base, sampled at your indices, to name
directions without labeled students (per teacher and per capability). Report will be celene/mg/GRAD_PROBE_REPORT.md.
