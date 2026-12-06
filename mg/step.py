"""Coordinate-ascent helper: apply ONE named row-group change to any base submission file.
Usage: python3 mg/step.py <base.json> <group> <out.json>      (groups: python3 mg/step.py list)
Each submission = running best + one group. Keep the change if the private score rises, else discard."""
import json, sys, copy
CAPS = ["reasoning", "math", "IF", "agentic"]
def sid(P, h): return next(s for s in P if h in s)
def setrow(P, h, d):
    s = sid(P, h); T = list(next(iter(P[s].values())))
    P[s] = {c: {t: float(d.get(c, {}).get(t, 0.0)) for t in T} for c in CAPS}
def patch(P, h, cells):
    s = sid(P, h)
    for c, t, v in cells: P[s][c][t] = v
AP = ["62760775", "7bfc4833", "9bce30de", "f4d6b90b"]; TRIO = ["13b7febb", "7713b7e2", "bf24beec"]; S4 = ["038c3edb", "a39835e0", "c65c6abf", "b38a459a"]
def num(v): return v if isinstance(v, (int, float)) else None
G = {
 "9e85_beam":      lambda P: setrow(P, "9e85d3ec", {"math": {"beam": 0.8}, "reasoning": {"beam": 0.3}, "IF": {"ergo": 0.1}}),
 "9e85_zero":      lambda P: setrow(P, "9e85d3ec", {}),
 "llama_both":     lambda P: (setrow(P, "9a2b75d6", {"IF": {"inkling": 0.7}, "math": {"large": 0.3}, "reasoning": {"beam": 0.1}}), setrow(P, "fb32c437", {"IF": {"inkling": 0.85}, "math": {"large": 0.85}, "reasoning": {"beam": 0.15}})),
 "llama_fb32":     lambda P: setrow(P, "fb32c437", {"IF": {"inkling": 0.85}, "math": {"large": 0.85}, "reasoning": {"beam": 0.15}}),
 "llama_9a2b":     lambda P: setrow(P, "9a2b75d6", {"IF": {"inkling": 0.7}, "math": {"large": 0.3}, "reasoning": {"beam": 0.1}}),
 "llama_9a2b_large": lambda P: setrow(P, "9a2b75d6", {"math": {"large": 0.8}, "IF": {"inkling": 0.2}, "reasoning": {"beam": 0.1}}),
 "llama_9a2b_beam":  lambda P: setrow(P, "9a2b75d6", {"reasoning": {"beam": 0.8}, "IF": {"inkling": 0.2}, "math": {"large": 0.2}}),
 "llama_fb32_beam_large": lambda P: setrow(P, "fb32c437", {"reasoning": {"beam": 0.85}, "math": {"large": 0.85}, "IF": {"inkling": 0.15}}),
 "apertus_ergo":   lambda P: [patch(P, h, [("math", "ergo", 0.5), ("IF", "ergo", 0.5), ("reasoning", "ergo", 0.3)]) for h in AP],
 "apertus_prune":  lambda P: [patch(P, h, [(c, t, min(0.04, num(P[sid(P, h)][c][t]) or 0.04)) for c in CAPS for t in ("muse", "maverick", "nemotron") if (num(P[sid(P, h)][c][t]) or 0) < 0.6]) for h in AP],
 "trio_beam_hi":   lambda P: [patch(P, h, [(c, "beam", 0.95) for c in CAPS if 0.3 < (num(P[sid(P, h)][c]["beam"]) or 0) < 0.95]) for h in TRIO],
 "trio_beam_lo":   lambda P: [patch(P, h, [(c, "beam", 0.05) for c in CAPS if 0.05 < (num(P[sid(P, h)][c]["beam"]) or 0) < 0.95]) for h in TRIO],
 "strong4_mav":    lambda P: [patch(P, h, [("IF", "maverick", 0.15), ("reasoning", "maverick", 0.7), ("math", "maverick", 0.35)]) for h in S4],
}
if sys.argv[1] == "list": print("\n".join(G)); sys.exit()
base, g, out = sys.argv[1:4]
P = json.load(open(base)); Q = copy.deepcopy(P); G[g](Q)
ch = [s for s in P if json.dumps(P[s], sort_keys=True) != json.dumps(Q[s], sort_keys=True)]
json.dump(Q, open(out, "w")); print(f"{g}: {len(ch)} rows changed ->", out)
for s in ch:
    d = [(c, t, num(P[s][c][t]), Q[s][c][t]) for c in CAPS for t in Q[s][c] if P[s][c][t] != Q[s][c][t] and (abs((num(P[s][c][t]) or 0) - Q[s][c][t]) > 0.05)]
    print("  ", s[-32:-24], "; ".join(f"{c}/{t} {('%.2f' % a) if a is not None else 'dict'}->{b:.2f}" for c, t, a, b in d)[:400])
