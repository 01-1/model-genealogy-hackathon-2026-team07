# Inferred llmgenealogy scoring rule

I worked this out from about 175 dry runs, logged in `dry_log.jsonl` (`dr.py` is the client). The guide does not give a formula; its JS bundle has only prose.
`sim.py` is a local copy of the rule. It reproduces **160 of 172 scored dry runs to within 0.01 points**. All 12 misses are below 50, which no real submission will reach (see §5). `check.py` reruns that validation.

## 1. Per student loss (lower is better, between 0 and 1)

Let `q[c][t]` be the submitted presence probability for capability c and teacher t (36 cells). `y` is the 0/1 truth and `Y` is the true token count in millions.

```
L = 0.5 * (1/9)  * Σ_t (max_c q[c][t] − used_anywhere[t])²     # teacher level, 50 %
  + 0.3 * (1/36) * Σ_{c,t} (q[c][t] − y[c][t])²                  # cell level, 30 %
  + 0.2 * (1/324)* Σ_{cells with y=1} RPS_tokens(cell, Y)         # token amount, 20 %
```

* **Teacher level uses the MAX over the 4 capabilities.** Example: reasoning 0.5 and math 0.5 score the same as a teacher-level 0.5, not 0.75.
* Positive and negative cells have equal weight, so this is plain Brier and it is proper. In a run where the score is above 50, a false positive at p costs exactly what a true positive at p gains (d3b3: (large 1, beam b) gives gain × (1 − b²)).
* **Token RPS** is a ranked probability score over 9 thresholds, `e = 6.25·2^k` (6.25, 12.5, 25, 50, 100, 200, 400, 800, 1600 M). For each threshold it adds `(F(e) − 1{Y ≤ e})²`. The bins are right-closed, so 50 falls in (25, 50], 96.2 and 100 fall in (50, 100], and 250 falls in (200, 400].
  * Evidence: on the y=250 cell, mean 220 through 350 all score the same. Mean 200 or 400 lands exactly on a threshold and loses 0.25 of a threshold unit. 160–180 and 450–600 lose 1 unit, 1000 loses 2, and anything ≥1700 loses 3. Means from 30 to 49.9 are perfect for y=50, and 50.1 loses 1 unit.
  * Tokens are scored only on truly positive cells. A mean forecast on a negative cell costs only its presence Brier. For example, FP mean 100 cost 6.3885 against 6.3889 for p=1.
* **Bare probability q:** its token RPS is a fixed constant c(Y) that does not depend on q: **c(50)=0.850, c(100)=0.436, c(250)=0.936.** This roughly matches a default lognormal with median about 95M and σ_log about 1.22. That fit is only approximate, and bins I could not measure (≤25 or >400) are extrapolated. Omitted cells count as bare 0.
* **`{"mean": m, "variance": v}`**, with v defaulting to **625** (σ = 25):
  * presence: `q = Φ(m/√v)`. This was checked several ways: FP means of 10, 25 and 50 give q = Φ(0.4), Φ(1), Φ(2); m=50, v=2500 scores the same as m=25 with the default variance; m=0.01 gives q of about 0.5.
  * tokens: the normal(m, v) CDF **truncated to values above 0**, i.e. `F(e) = (Φ((e−m)/σ) − (1−q))/q`, scored with the RPS above. This was confirmed with m=250 at σ=250 and σ=500 (predicted vs observed 84.384/84.385 and 81.872/81.871).
  * **A negative mean is rejected with HTTP 400**, and keys other than mean and variance are rejected. So the mean form can only express **q ≥ 0.5**. A tiny variance (1e-6 works) gives q=1 and a point token forecast.
* **Teacher-wide shorthand** `"teacher": p` fills all four capabilities, and a capability entry overrides it. Explicit 0 is the same as omitting the cell (one exception in §5).

## 2. Combining students (dry run and presumably official)

```
w_s   = 1 / (number of submitted students in the same model family as s)
L0_s  = loss of the all-empty forecast for s     (only depends on the truth)
score = 50 + 50 · Σ_s w_s (L0_s − L_s) / Σ_s w_s L0_s          if ≥ 50
score = 50 + 50 · Σ_s w_s (L0_s − L_s) / Σ_s w_s (1 − L0_s)    if < 50 (see §5)
```

* An all-zero submission scores 50 by construction. This is a skill score against all-zero, pooled across students and not an average of per-student scores. The per-student numbers the API returns use some other display normalization, so ignore them.
* Students with no positives (f132, 1332) have L0 = 0. They add nothing to the denominator, but any FP mass on them still subtracts.
* **Evidence for family weighting:**
  * In every 2-student pool, a TP in either student adds the same amount, which matches the pooled formula: 1/gain = Σ 1/gain_alone.
  * In the pool {d3b3, 378b, fe28}, a TP in fe28 is worth exactly 2× a TP in d3b3 or 378b.
  * In the 9-student public pool, TP value goes Gemma (6 students) : gpt-oss (2) : fe28 (1) = 1 : 3 : 6.
  * Gemma 31B and 12B, including the base models, count as one family. fe28 is its own family (probably Llama).
* **Private-split consequence (my inference):** the families are about 24 Gemma, 5 Apertus, 3 gpt-oss and 2 unknown (the ERR/404 checkpoints). Under this rule each private gpt-oss student counts about 8× a Gemma student, and each unknown-family student about 12× or more. Each family contributes roughly its mean L0, so **families count about equally, whatever their size**. Effort on the non-Gemma students pays off most.

## 3. Relative stakes (share of L0, i.e. of the 50 points above all-zero)

* Teacher level: about 60–87%. Cell level: about 13–37%. Tokens: about 1% (at most about 0.6 point in total, even with perfect token forecasts).
* **The single most important quantity is P(teacher used in ANY capability).** It enters through `max_c q`.

## 4. Advice: what value to submit for teacher T in one student

Inputs: belief `p_c` that T was used for capability c, belief `P_any` that T was used anywhere (≥ max p_c; equal to 1 − Π(1 − p_c) if the caps are independent), and a belief π over the token amount given T was used.

1. **Presence (dominant).** Submit calibrated probabilities: the rule is plain Brier, so there is no shading or class weighting. Because the teacher term uses the max, raise only the cap with the highest p:
   `q_top = (W_T·P_any + W_C·p_top)/(W_T + W_C) = (6.667·P_any + p_top)/7.667`.
   Leave the other caps at q_c = p_c. Example: p = (0.6, 0.6, 0, 0) with independent caps gives P_any = 0.84, so q_top ≈ 0.81 and the other cap stays at 0.6.
2. **Tokens (tiny).** Use the mean form only when the cell's q ≥ 0.5 and you have a sharp token belief:
   * Token amount known to the bin: send `{"mean": geometric centre of the bin, "variance": 1e-6}`. That is 35.36 for 50M, 70.71 for 100M (also 96M) and 282.84 for 250M. This beats the bare probability by about 0.94/0.85/0.44 threshold units, i.e. up to about +0.0006 loss units per cell.
   * A small cost in q is acceptable, because the cell Brier weighs only 0.0083 per unit squared, so even p = 0.9 with a sure 250M still prefers the point forecast. This does not apply to the teacher's max cell, where the deviation also costs the teacher term.
   * Token belief spread over {50, 100, 250}: **send a bare probability.** Its default already scores about as well as any Gaussian you could send. `best_value.py` handles mixed cases such as 80/20.
   * q < 0.5: always send a bare probability, because a negative mean is rejected.
   * Never use the default variance (625) with small means: with m < 75 it pulls q below 1 (m=25 gives q = 0.84). Always set the variance explicitly.
3. **Students with no positives:** they score 100 under all-zero, and any probability you put there costs Brier. So again just submit calibrated p.

`best_value.py` does all of this:

```
python3 best_value.py --p reasoning=0.9,math=0.3,IF=0.1,agentic=0.05 --any 0.95 --tokens 100:.5,250:.5
python3 best_value.py --p 1 --tokens 250:1        # -> {"mean": 282.84, "variance": 1e-06}
from best_value import best_teacher, best_cell
```

## 5. Unresolved and caveats

* **Below 50 only:** if a student mentions only one teacher, the negative-branch denominator matches `1 − L0`. If two or more teachers are mentioned (even an explicit 0), losses are larger, as if the denominator were about 0.80 instead of 0.91 for d3b3. This is irrelevant for real submissions, which are far above 50.
* The bare token constants c(Y) are measured only for Y in (25,50], (50,100] and (200,400].
* Family membership for private students is assumed from the architecture strings in `~/work/student_info.json`. The server's actual grouping for private students cannot be checked with dry runs.
* The score is a ratio. Its denominator depends on the truth, not on our forecast, so maximising expected per-student Brier is optimal up to a negligible second-order effect.
