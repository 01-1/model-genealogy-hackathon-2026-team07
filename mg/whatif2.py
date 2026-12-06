import json, os, sys
W = os.path.expanduser("~/work"); sys.path.insert(0, W + "/scoring_rule")
import sim
S = json.load(open(W + "/celene/students.json")); P = json.load(open(W + "/preds/" + sys.argv[1]))
priv = [s for s, v in S.items() if v["split"] == "private" and s in P]; fam = {s: S[s]["family"] for s in priv}
q = lambda v: sim.cell_parts(v)[0]
def pseudo(pred):
    E = sim.expand(pred); g = {c: {t: int(q(E[c][t]) > 0.5) for t in sim.T} for c in sim.CAPS}
    return {"ground_truth": g, "token_ground_truth": {c: {t: 100.0 * g[c][t] for t in sim.T} for c in sim.CAPS}}
def key(cells, tok=100.0):
    g = {c: {t: 0 for t in sim.T} for c in sim.CAPS}; tg = {c: {t: 0.0 for t in sim.T} for c in sim.CAPS}
    for c, t in cells: g[c][t] = 1; tg[c][t] = tok
    return {"ground_truth": g, "token_ground_truth": tg}
sid = lambda h: next(s for s in priv if h in s)
base = {s: pseudo(P[s]) for s in priv}
def run(label, truths, newpreds):
    keys = dict(base); keys.update({sid(h): k for h, k in truths.items()})
    cur = {s: P[s] for s in priv}; new = dict(cur); new.update({sid(h): p for h, p in newpreds.items()})
    a, b = sim.score(cur, keys, fam), sim.score(new, keys, fam); print(f"{label:74s} file-as-is {a:6.2f}  revised {b:6.2f}  gain {b-a:+6.2f}")
IK, LM, BR = ("IF", "inkling"), ("math", "large"), ("reasoning", "beam")
EI = ("IF", "ergo")
r9a = {"IF": {"inkling": 0.7}, "math": {"large": 0.3}, "reasoning": {"beam": 0.1}}
rfb = {"IF": {"inkling": 0.85}, "math": {"large": 0.85}, "reasoning": {"beam": 0.15}}
r9e = {"IF": {"ergo": 0.65}, "math": {"beam": 0.15}}
rd1 = {"IF": {"ergo": 0.95}, "math": {"beam": 0.2, "ergo": 0.2}, "reasoning": {"ergo": 0.2}, "agentic": {"ergo": 0.2}}
print("LLAMA (prefix hypothesis: 9a2b = 1 cell, fb32 = 2 cells of fe289b95's three)")
run("truth 9a2b={inkling IF}, fb32={inkling IF, large math}; revised rows", {"9a2b75d6": key([IK]), "fb32c437": key([IK, LM])}, {"9a2b75d6": r9a, "fb32c437": rfb})
run("truth 9a2b={large math}, fb32={inkling IF, large math}; revised rows", {"9a2b75d6": key([LM]), "fb32c437": key([IK, LM])}, {"9a2b75d6": r9a, "fb32c437": rfb})
run("truth 9a2b={beam R}, fb32={beam R, large math}; revised rows", {"9a2b75d6": key([BR]), "fb32c437": key([BR, LM])}, {"9a2b75d6": r9a, "fb32c437": rfb})
run("truth both are full copies of fe289b95; revised rows", {}, {"9a2b75d6": r9a, "fb32c437": rfb})
print("GPTOSS")
run("truth 9e85={ergo IF 25}; revised row (ergo IF .65, beam math .15)", {"9e85d3ec": key([EI], 25.0)}, {"9e85d3ec": r9e})
run("truth 9e85=zero key; revised row", {"9e85d3ec": key([])}, {"9e85d3ec": r9e})
run("truth 9e85={beam math 25}; revised row", {"9e85d3ec": key([("math", "beam")], 25.0)}, {"9e85d3ec": r9e})
run("truth 9e85 = current forecast; revised row", {}, {"9e85d3ec": r9e})
run("truth d137={ergo IF 96}; revised row", {"d1372712": key([EI], 96.0)}, {"d1372712": rd1})
run("truth d137={ergo IF 96, beam math}; revised row", {"d1372712": key([EI, ("math", "beam")], 96.0)}, {"d1372712": rd1})
run("truth d137 = ergo all four; revised row", {"d1372712": key([(c, "ergo") for c in sim.CAPS], 50.0)}, {"d1372712": rd1})
print("ALL prefix hypotheses true at once")
run("9a2b={ink IF}, fb32={ink IF, large M}, 9e85={ergo IF 25}, d137={ergo IF 96}", {"9a2b75d6": key([IK]), "fb32c437": key([IK, LM]), "9e85d3ec": key([EI], 25.0), "d1372712": key([EI], 96.0)}, {"9a2b75d6": r9a, "fb32c437": rfb, "9e85d3ec": r9e, "d1372712": rd1})
