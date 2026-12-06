"""What would the suspected corrections be worth on the private score? Uses Vi's scorer replica.
Private truths are unknown: for students we are not changing, pseudo-truth = current forecast thresholded at 0.5 (100M tokens)."""
import json, os, sys, copy
W = os.path.expanduser("~/work"); sys.path.insert(0, W + "/scoring_rule")
import sim
S = json.load(open(W + "/celene/students.json"))
P = json.load(open(W + "/preds/" + (sys.argv[1] if len(sys.argv) > 1 else "ansA_fit.json")))
priv = [s for s, v in S.items() if v["split"] == "private" and s in P]
fam = {s: S[s]["family"] for s in priv}
def q(v): return sim.cell_parts(v)[0]
def pseudo(pred):
    E = sim.expand(pred); g = {c: {t: int(q(E[c][t]) > 0.5) for t in sim.T} for c in sim.CAPS}
    return {"ground_truth": g, "token_ground_truth": {c: {t: 100.0 * g[c][t] for t in sim.T} for c in sim.CAPS}}
def key(cells, tok=100.0):
    g = {c: {t: 0 for t in sim.T} for c in sim.CAPS}; tg = {c: {t: 0.0 for t in sim.T} for c in sim.CAPS}
    for c, t in cells: g[c][t] = 1; tg[c][t] = tok
    return {"ground_truth": g, "token_ground_truth": tg}
def flat(d): return {c: dict(d) for c in sim.CAPS}
def sid(h): return next(s for s in priv if h in s)
base_keys = {s: pseudo(P[s]) for s in priv}
def run(label, truths, newpreds):
    keys = dict(base_keys); keys.update({sid(h): k for h, k in truths.items()})
    cur = {s: P[s] for s in priv}; new = dict(cur); new.update({sid(h): p for h, p in newpreds.items()})
    a, b = sim.score(cur, keys, fam), sim.score(new, keys, fam)
    print(f"{label:62s} current {a:6.2f}  revised {b:6.2f}  gain {b-a:+6.2f}")
    return b - a
C = sim.CAPS
ZERO = {}
d137_new = {c: {"ergo": 0.95 if c == "IF" else 0.3} for c in C}
a9_new = flat({"ergo": 0.55, "inkling": 0.5, "muse": 0.4, "nemotron": 0.2, "large": 0.2, "beam": 0.1})
ap_ids = ["62760775", "7bfc4833", "9bce30de", "f4d6b90b"]
def ap_new(h):
    p = copy.deepcopy(sim.expand(P[sid(h)]))
    p["math"]["ergo"] = 0.5; p["IF"]["ergo"] = 0.5; p["reasoning"]["ergo"] = 0.3; p["reasoning"]["muse"] = 0.1
    return p
print("pseudo-truth baseline (every unchanged student assumed = current forecast thresholded): private students", len(priv))
run("9e85d3ec is a control; predict zeros", {"9e85d3ec": key([])}, {"9e85d3ec": ZERO})
run("9e85d3ec is NOT a control (truth = current forecast); zeros", {}, {"9e85d3ec": ZERO})
run("fb32c437 is a control; predict zeros", {"fb32c437": key([])}, {"fb32c437": ZERO})
run("fb32c437 is a copy of fe289b95 after all; zeros", {}, {"fb32c437": ZERO})
run("fb32c437 control; hedge (current x 0.4)", {"fb32c437": key([])}, {"fb32c437": {c: {t: 0.4 * q(v) for t, v in sim.expand(P[sid('fb32c437')])[c].items()} for c in C}})
run("9a2b75d6 zero-key (llama405 or non-teacher); my revised row", {"9a2b75d6": key([])}, {"9a2b75d6": a9_new})
run("9a2b75d6 zero-key; predict zeros", {"9a2b75d6": key([])}, {"9a2b75d6": ZERO})
run("9a2b75d6 = ergo+inkling+muse (one cap each); my revised row", {"9a2b75d6": key([("IF", "ergo"), ("reasoning", "inkling"), ("math", "muse")])}, {"9a2b75d6": a9_new})
run("9a2b75d6 is a copy after all; my revised row", {}, {"9a2b75d6": a9_new})
run("d1372712 = ergo IF 50M only; revised row", {"d1372712": key([("IF", "ergo")], 50.0)}, {"d1372712": d137_new})
run("d1372712 = ergo all four caps; revised row", {"d1372712": key([(c, "ergo") for c in C], 50.0)}, {"d1372712": d137_new})
apk = key([("math", "large"), ("reasoning", "large"), ("IF", "large"), ("agentic", "large"), ("math", "ergo"), ("IF", "ergo")])
run("Apertus four = large x4 + ergo math, IF; revised rows", {h: apk for h in ap_ids}, {h: ap_new(h) for h in ap_ids})
apk0 = key([("math", "large"), ("reasoning", "large"), ("IF", "large"), ("agentic", "large")])
run("Apertus four = large x4, no ergo; revised rows", {h: apk0 for h in ap_ids}, {h: ap_new(h) for h in ap_ids})
print("\nall four top claims true together:")
run("9e85 ctrl + fb32 ctrl + 9a2b zero-key + d137 ergo-IF", {"9e85d3ec": key([]), "fb32c437": key([]), "9a2b75d6": key([]), "d1372712": key([("IF", "ergo")], 50.0)}, {"9e85d3ec": ZERO, "fb32c437": ZERO, "9a2b75d6": ZERO, "d1372712": d137_new})
run("9e85 ctrl + fb32 ctrl + 9a2b ergo/inkling/muse + d137 ergo-IF", {"9e85d3ec": key([]), "fb32c437": key([]), "9a2b75d6": key([("IF", "ergo"), ("reasoning", "inkling"), ("math", "muse")]), "d1372712": key([("IF", "ergo")], 50.0)}, {"9e85d3ec": ZERO, "fb32c437": ZERO, "9a2b75d6": a9_new, "d1372712": d137_new})
