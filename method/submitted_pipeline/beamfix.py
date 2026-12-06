"""Post-process a no-keys prediction JSON: cap beam (optionally inkling) on gemma4-L students
not backed by a weight-delta copy; optional 9e85d3ec nemotron/muse -> 0.5.
Rationale: on Gemma-31B the beam trace evidence (-0.03..-0.16) is no stronger than the
DeepSeek null-teacher control (-0.10..-0.13), so beam should sit near an uninformed level.
Usage: python beamfix.py IN OUT --beam 0.35 [--inkling X] [--v2]
"""
import argparse, json, copy
W = "/home/team07/work"
COPIES = {"379dbc2a", "f1a05bbd"}  # ov_v5 weight-delta copies of d3b3835d: leave alone
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--beam", type=float); ap.add_argument("--inkling", type=float)
ap.add_argument("--v2", action="store_true")
a = ap.parse_args()
d = json.load(open(a.inp)); s = json.load(open(f"{W}/celene/students.json"))
out = copy.deepcopy(d); changes = []
def cap(k, c, t, v):
    x = out[k][c].get(t)
    if isinstance(x, float) and x > v:
        out[k][c][t] = v; changes.append((k[8:16], s[k]["split"], c, t, round(x, 3), v))
for k in out:
    if s[k]["family"] != "gemma4-L" or k[8:16] in COPIES: continue
    for c in out[k]:
        if a.beam is not None: cap(k, c, "beam", a.beam)
        if a.inkling is not None: cap(k, c, "inkling", a.inkling)
if a.v2:
    k = "henryac/9e85d3ecceea4a52a41c4309646a33c6"
    cap(k, "IF", "nemotron", 0.5); cap(k, "agentic", "muse", 0.5)
json.dump(out, open(a.out, "w"))
for ch in changes: print(*ch)
print(len(changes), "cells changed ->", a.out)
