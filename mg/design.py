"""Effect size of each test group under 'right' and 'wrong' truths (replica), to design submissions whose outcomes are separable."""
import json, os, sys, copy, subprocess, itertools
W = os.path.expanduser("~/work"); sys.path.insert(0, W + "/scoring_rule"); sys.path.insert(0, W + "/celene/mg")
import sim, step
S = json.load(open(W + "/celene/students.json")); BASE = W + "/beamfix/v7f_hm2_b35.json"; P = json.load(open(BASE))
priv = [s for s, v in S.items() if v["split"] == "private" and s in P]; fam = {s: S[s]["family"] for s in priv}
q = lambda v: sim.cell_parts(v)[0]; sid = lambda h: next(s for s in priv if h in s)
def pseudo(pred):
    E = sim.expand(pred); g = {c: {t: int(q(E[c][t]) > 0.5) for t in sim.T} for c in sim.CAPS}
    return {"ground_truth": g, "token_ground_truth": {c: {t: 100.0 * g[c][t] for t in sim.T} for c in sim.CAPS}}
base = {s: pseudo(P[s]) for s in priv}
def key(cells, tok=100.0):
    g = {c: {t: 0 for t in sim.T} for c in sim.CAPS}; tg = {c: {t: 0.0 for t in sim.T} for c in sim.CAPS}
    for c, t in cells: g[c][t] = 1; tg[c][t] = tok
    return {"ground_truth": g, "token_ground_truth": tg}
def mod(h, add=(), rem=()):
    k = copy.deepcopy(base[sid(h)])
    for c, t in add: k["ground_truth"][c][t] = 1; k["token_ground_truth"][c][t] = 100.0
    for c, t in rem: k["ground_truth"][c][t] = 0; k["token_ground_truth"][c][t] = 0.0
    return k
AP, TRIO, S4 = step.AP, step.TRIO, step.S4
IK, LM, BR = ("IF", "inkling"), ("math", "large"), ("reasoning", "beam")
# group -> (truth if my claim is right, truth if the current file is right); None = pseudo-truth of the file
T = {
 "9e85_beam":    ({"9e85d3ec": key([("math", "beam")], 25.0)}, {}),
 "llama_9a2b":   ({"9a2b75d6": key([IK])}, {"9a2b75d6": key([IK, LM, BR])}),
 "llama_fb32":   ({"fb32c437": key([IK, LM])}, {"fb32c437": key([IK, LM, BR])}),
 "apertus_ergo": ({h: mod(h, add=[("math", "ergo"), ("IF", "ergo")]) for h in AP}, {}),
 "apertus_prune": ({}, {h: mod(h, add=[("IF", "nemotron")]) for h in AP}),
 "trio_beam_hi": ({h: mod(h, add=[("reasoning", "beam"), ("math", "beam")]) for h in TRIO}, {}),
 "trio_beam_lo": ({}, {h: mod(h, add=[("reasoning", "beam"), ("math", "beam")]) for h in TRIO}),
 "strong4_mav":  ({h: mod(h, add=[("reasoning", "maverick")], rem=[("IF", "maverick")]) for h in S4}, {h: mod(h, add=[("IF", "maverick")]) for h in S4}),
}
def delta(groups, truths):
    keys = dict(base)
    for d in truths: keys.update({sid(h): k for h, k in d.items()})
    Q = copy.deepcopy(P)
    for g in groups: step.G[g](Q)
    return sim.score({s: Q[s] for s in priv}, keys, fam) - sim.score({s: P[s] for s in priv}, keys, fam)
print(f"{'group':16s} right   wrong   (private points vs the 76.64 file, replica)")
E = {}
for g, (r, w) in T.items():
    E[g] = (delta([g], [r]), delta([g], [w])); print(f"{g:16s} {E[g][0]:+6.2f}  {E[g][1]:+6.2f}")
print("\npairs in one submission: the four outcomes (both right, A right only, B right only, both wrong) and the smallest gap between them")
for a, b in [("9e85_beam", "llama_9a2b"), ("9e85_beam", "apertus_ergo"), ("llama_9a2b", "apertus_ergo"), ("llama_fb32", "apertus_ergo"), ("apertus_ergo", "trio_beam_hi"), ("llama_fb32", "trio_beam_hi"), ("apertus_prune", "strong4_mav"), ("llama_9a2b", "trio_beam_hi")]:
    o = [delta([a, b], [T[a][i], T[b][j]]) for i in (0, 1) for j in (0, 1)]
    so = sorted(o); gap = min(y - x for x, y in zip(so, so[1:]))
    print(f"  {a:14s}+ {b:14s} RR {o[0]:+6.2f}  RW {o[1]:+6.2f}  WR {o[2]:+6.2f}  WW {o[3]:+6.2f}   min gap {gap:.2f}")
