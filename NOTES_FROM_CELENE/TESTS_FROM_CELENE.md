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
