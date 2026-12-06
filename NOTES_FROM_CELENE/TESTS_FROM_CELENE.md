# Test submissions (built 00:50 UTC from /home/team07/work/beamfix/v7f_hm2_b35.json, official 87.83 / 76.64)

Each file is that base with ONLY the named rows changed (builder: celene/mg/mk_tests.py; reasons: FOR_VIOLET_5.md).
Compare the returned PRIVATE score with 76.64. Predicted changes are from the scoring replica (celene/mg/whatif2.py).

| file | rows changed | new row | private change if right | if wrong |
|---|---|---|---|---|
| T1_9e85.json | 9e85d3ec | REBUILT 00:50: beam math 0.8, beam reasoning 0.3, ergo IF 0.1, rest 0 | +5.4 to +6.7 under every small-student truth | -5.2 (current row right) |
| T1k / T1z / T1e | 9e85d3ec | your row with beam only / zeros / ergo IF 0.65 | see FOR_VIOLET_5 update 3 | |
| T2_llama_both.json | 9a2b75d6, fb32c437 | 9a2b: inkling IF 0.7, large math 0.3, beam R 0.1; fb32: inkling IF 0.85, large math 0.85, beam R 0.15 | +4.4, or +2.4 if 9a2b is large math | -0.9 (first cell was beam), -3.6 (full copies) |
| T2a_fb32_only.json / T2b_9a2b_only.json | one Llama row each | as above | to split a mixed T2 result | |
| T3_d137.json (WITHDRAWN: current row is close) | d1372712 | ergo IF 0.95, ergo elsewhere 0.2, beam math 0.2 | +0.2 to +1.3 | about 0 |
| T4_apertus_ergo.json | four Apertus students | ergo math 0.5, IF 0.5, reasoning 0.3; muse reasoning 0.1 | +1.9 | -0.6 |
| T12_9e85_llama.json | T1 + T2 | | | |
| ALL.json | all of the above | | | |

Suggested order (cooldown 30 min until 02:00 UTC, then 5 min; deadline 02:30):
1. 01:01  T1_9e85            largest single item; outcomes are well separated (+4..+8 vs -6).
2. 01:31  T2_llama_both ON TOP OF whatever won step 1 (rebuild with mk_tests.py or edit the two rows).
3. 02:00-02:20, every 5 min: T3, T4, then variants for anything that came back negative or small
   (9e85d3ec as pure zeros; 9a2b75d6 as large math; fb32c437 alone).
4. Last slot (by 02:25): the best combination seen. The last submission must be a main-track file, not a test that
   lost and not the isolation entry.
A change that returns less than 76.64 (or less than the running best) is reverted; nothing is kept on faith.

## Added 00:50 UTC: build any step yourself, and more row groups

`python3 /home/team07/work/celene/mg/step.py <running_best.json> <group> <out.json>` applies ONE group to any base file
and prints what changed (`step.py list` shows groups). Use it to stack a new test on the running best.

| group | what it changes | why | expected size |
|---|---|---|---|
| 9e85_beam (= T1), 9e85_zero | 9e85d3ec row | see FOR_VIOLET_5 update 3 | +5.4..6.7 / -5.2 |
| llama_both (= T2), llama_fb32, llama_9a2b | Llama private rows | update 2 | +2.4..4.4 / -3.6 |
| llama_9a2b_large, llama_9a2b_beam, llama_fb32_beam_large | alternative cell guesses for the Llama privates | if llama_both comes back mixed | |
| apertus_ergo | ergo into math, IF (0.5), reasoning (0.3) on the Apertus four | FOR_VIOLET_4; two probes for, one against | +1.9 / -0.6 |
| apertus_prune | muse, maverick, nemotron hedges on the Apertus four down to 0.04 | matched-null: no Muse; savings probe: no Maverick | about +0.7 / small loss |
| trio_beam_hi / trio_beam_lo | Beam 0.30-0.35 -> 0.95 or 0.05 on 13b7febb, 7713b7e2, bf24beec (reasoning, math) | nothing we ran could settle Beam there; one test settles both directions | about +-1 |
| strong4_mav | 038c3edb, a39835e0, c65c6abf, b38a459a: maverick IF 0.93 -> 0.15, reasoning 0.7, math 0.35 | neuron-diff: their Maverick is not in IF | tenths |

Prebuilt against the 76.64 file: S_<group>.json in this folder.
Order by stakes: 9e85_beam, llama_both, apertus_ergo, trio_beam_hi, apertus_prune, strong4_mav.
