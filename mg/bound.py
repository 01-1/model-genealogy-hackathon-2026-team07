"""Consistency bound: if a set of claims were true and every OTHER private row were perfect, what would the submitted file have scored?
Compare with the official private score of that file. A bound below the official score rules the scenario out (up to replica error)."""
import json, os, sys, itertools
W = os.path.expanduser("~/work"); sys.path.insert(0, W + "/scoring_rule")
import sim
S = json.load(open(W + "/celene/students.json"))
f, official = sys.argv[1], float(sys.argv[2])
P = json.load(open(W + "/preds/" + f))
priv = [s for s, v in S.items() if v["split"] == "private" and s in P]
fam = {s: S[s]["family"] for s in priv}
q = lambda v: sim.cell_parts(v)[0]
def pseudo(pred, thr=0.5):
    E = sim.expand(pred); g = {c: {t: int(q(E[c][t]) > thr) for t in sim.T} for c in sim.CAPS}
    return {"ground_truth": g, "token_ground_truth": {c: {t: 100.0 * g[c][t] for t in sim.T} for c in sim.CAPS}}
def key(cells, tok=100.0):
    g = {c: {t: 0 for t in sim.T} for c in sim.CAPS}; tg = {c: {t: 0.0 for t in sim.T} for c in sim.CAPS}
    for c, t in cells: g[c][t] = 1; tg[c][t] = tok
    return {"ground_truth": g, "token_ground_truth": tg}
sid = lambda h: next(s for s in priv if h in s)
claims = {"9e85=ctrl": ("9e85d3ec", key([])), "fb32=ctrl": ("fb32c437", key([])), "9a2b=zero": ("9a2b75d6", key([])),
          "9a2b=e/i/m": ("9a2b75d6", key([("IF", "ergo"), ("reasoning", "inkling"), ("math", "muse")])), "d137=ergoIF": ("d1372712", key([("IF", "ergo")], 50.0))}
cur = {s: P[s] for s in priv}
for thr in (0.5, 0.3):
    base = {s: pseudo(P[s], thr) for s in priv}
    print(f"\n{f}: official private {official}; other rows assumed PERFECT (pseudo-truth threshold {thr}); bound = best the file could have scored")
    names = list(claims)
    for r in range(0, 4):
        for combo in itertools.combinations(names, r):
            if "9a2b=zero" in combo and "9a2b=e/i/m" in combo: continue
            keys = dict(base); keys.update({sid(claims[c][0]): claims[c][1] for c in combo})
            b = sim.score(cur, keys, fam)
            print(f"  {' + '.join(combo) or '(none: forecast right everywhere)':48s} bound {b:6.2f}  {'RULED OUT' if b < official - 2 else ('tight' if b < official + 6 else '')}")
