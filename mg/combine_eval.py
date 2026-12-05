"""Compare evidence sources on labeled public cells: response-field DiD, reasoning-field DiD,
and their combination (mean of within-row z). Also prints per-teacher AUC so we can see
which teachers are identifiable at all. Usage: python mg/combine_eval.py"""
import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.calibrate_submit import C, S, T, compute_did, is_control, load_scores, zrows  # noqa: E402

base = {}


def auc(pairs):
    pos = [x for x, y in pairs if y]; neg = [x for x, y in pairs if not y]
    if not pos or not neg: return float("nan")
    return sum((p < n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def labeled_cells(z):
    out = []
    for sid, d in z.items():
        tr = S[sid].get("token_truth")
        if not tr or is_control(sid): continue
        for (c, t), v in d.items():
            out.append((sid, c, t, v, 1 if tr[c][t] else 0))
    return out


src = {"response": os.path.expanduser("~/work/scores"), "reasoning": os.path.expanduser("~/work/celene/data/scores_reasoning")}
Z = {}
for name, d in src.items():
    sc = load_scores(d)
    did, mode = compute_did(sc, base)
    Z[name] = zrows(did)
    cells = labeled_cells(Z[name])
    sids = sorted({s for s, *_ in cells})
    print(f"== {name}: scored={len(sc)} labeled={len(sids)} cells={len(cells)} AUC={auc([(v, y) for *_, v, y in cells]):.3f}")
    for t in T:
        sub = [(v, y) for s, c, tt, v, y in cells if tt == t]
        print(f"     {t:9s} AUC={auc(sub):.3f} pos={sum(y for _, y in sub)}")
# combined on students present in both
common = [s for s in Z["response"] if s in Z["reasoning"]]
comb = {}
for s in common:
    comb[s] = {}
    for k in Z["response"][s]:
        if k in Z["reasoning"][s]:
            comb[s][k] = 0.5 * (Z["response"][s][k] + Z["reasoning"][s][k])
cells = labeled_cells(comb)
print(f"== combined (students in both={len(common)}): labeled cells={len(cells)} AUC={auc([(v, y) for *_, v, y in cells]):.3f}")
for s in sorted({c[0] for c in cells}):
    tr = S[s]["token_truth"]
    print(f"   {s[8:16]} {S[s]['family']}")
    for c in C:
        row = sorted((comb[s][(c, t)], t) for t in T if (c, t) in comb[s])
        print(f"      {c:9s} " + " ".join(f"{t[:5]}:{v:+.1f}{'*' if tr[c][t] else ''}" for v, t in row[:5]))
