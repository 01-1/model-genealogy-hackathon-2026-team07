import json, os, copy, sys
W = os.path.expanduser("~/work"); sys.path.insert(0, W + "/scoring_rule")
import sim
S = json.load(open(W + "/celene/students.json"))
P = json.load(open(W + "/beamfix/v7f_hm2_b35.json")); OUT = W + "/celene/data/tests"
sid = lambda h: next(s for s in P if h in s)
T = list(next(iter(P[sid("9e85d3ec")].values())))
row = lambda d: {c: {t: float(d.get(c, {}).get(t, 0.0)) for t in T} for c in sim.CAPS}
rows = {
 "T1_9e85": row({"math": {"beam": 0.8}, "reasoning": {"beam": 0.3}, "IF": {"ergo": 0.1}}),         # beam, small; the new best guess
 "T1e_9e85_ergoIF": row({"IF": {"ergo": 0.65}, "math": {"beam": 0.15}}),                           # the earlier guess
 "T1z_9e85_zeros": row({}),
 "T1k_9e85_keepbeam": {c: {t: (v if t == "beam" else 0.0) for t, v in P[sid("9e85d3ec")][c].items()} for c in sim.CAPS},  # current row, beam only
}
for n, r in rows.items():
    Q = copy.deepcopy(P); Q[sid("9e85d3ec")] = r; json.dump(Q, open(f"{OUT}/{n}.json", "w"))
# replica what-if
priv = [s for s, v in S.items() if v["split"] == "private" and s in P]; fam = {s: S[s]["family"] for s in priv}
q = lambda v: sim.cell_parts(v)[0]
def pseudo(pred):
    E = sim.expand(pred); g = {c: {t: int(q(E[c][t]) > 0.5) for t in sim.T} for c in sim.CAPS}
    return {"ground_truth": g, "token_ground_truth": {c: {t: 100.0 * g[c][t] for t in sim.T} for c in sim.CAPS}}
def key(cells, tok=25.0):
    g = {c: {t: 0 for t in sim.T} for c in sim.CAPS}; tg = {c: {t: 0.0 for t in sim.T} for c in sim.CAPS}
    for c, t in cells: g[c][t] = 1; tg[c][t] = tok
    return {"ground_truth": g, "token_ground_truth": tg}
base = {s: pseudo(P[s]) for s in priv}
truths = {"beam math small": key([("math", "beam")]), "beam math+reasoning small": key([("math", "beam"), ("reasoning", "beam")]),
          "beam all four small": key([(c, "beam") for c in sim.CAPS]), "ergo IF small": key([("IF", "ergo")]), "zero key": key([]), "current row is right": None}
print(f"{'truth for 9e85d3ec':28s} " + " ".join(f"{n[:16]:>17s}" for n in rows))
for tn, tk in truths.items():
    keys = dict(base)
    if tk: keys[sid("9e85d3ec")] = tk
    a = sim.score({s: P[s] for s in priv}, keys, fam); out = []
    for n, r in rows.items():
        new = {s: P[s] for s in priv}; new[sid("9e85d3ec")] = r; out.append(sim.score(new, keys, fam) - a)
    print(f"{tn:28s} " + " ".join(f"{x:+17.2f}" for x in out))
