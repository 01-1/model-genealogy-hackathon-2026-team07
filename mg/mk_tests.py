"""Build single-purpose test submissions from Vi's best main-track file. Only the named rows change."""
import json, os, copy, sys
W = os.path.expanduser("~/work"); sys.path.insert(0, W + "/scoring_rule")
import sim
BASE = W + "/beamfix/v7f_hm2_b35.json"; OUT = W + "/celene/data/tests"; os.makedirs(OUT, exist_ok=True)
raw = json.load(open(BASE))
P = raw["predictions"] if isinstance(raw, dict) and "predictions" in raw else raw
wrapped = P is not raw
sid = lambda h: next(s for s in P if h in s)
print("base:", BASE, "| wrapped:", wrapped, "| students:", len(P), "| top-level keys:", list(raw)[:5] if wrapped else "-")
def show(h):
    E = sim.expand(P[sid(h)]); return {c: {t: round(sim.cell_parts(v)[0], 2) for t, v in E[c].items() if sim.cell_parts(v)[0] > 0.12} for c in sim.CAPS}
for h in ["9e85d3ec", "d1372712", "9a2b75d6", "fb32c437", "62760775"]: print(" current", h, show(h))
print(" example raw cell:", json.dumps(P[sid("9e85d3ec")])[:300])
def row(d):  # full explicit row, zeros elsewhere
    return {c: {t: float(d.get(c, {}).get(t, 0.0)) for t in sim.T if t in next(iter(P[sid('9e85d3ec')].values()))} for c in sim.CAPS}
R = {
 "9e85d3ec": row({"IF": {"ergo": 0.65}, "math": {"beam": 0.15}}),
 "9a2b75d6": row({"IF": {"inkling": 0.7}, "math": {"large": 0.3}, "reasoning": {"beam": 0.1}}),
 "fb32c437": row({"IF": {"inkling": 0.85}, "math": {"large": 0.85}, "reasoning": {"beam": 0.15}}),
 "d1372712": row({"IF": {"ergo": 0.95}, "math": {"beam": 0.2, "ergo": 0.2}, "reasoning": {"ergo": 0.2}, "agentic": {"ergo": 0.2}}),
}
def ap(h):
    r = copy.deepcopy(P[sid(h)])
    for c, t, v in [("math", "ergo", 0.5), ("IF", "ergo", 0.5), ("reasoning", "ergo", 0.3), ("reasoning", "muse", 0.1)]:
        if c in r and isinstance(r[c], dict): r[c][t] = v
    return r
APH = ["62760775", "7bfc4833", "9bce30de", "f4d6b90b"]
tests = {
 "T1_9e85": ["9e85d3ec"], "T2_llama_both": ["9a2b75d6", "fb32c437"], "T2a_fb32_only": ["fb32c437"], "T2b_9a2b_only": ["9a2b75d6"],
 "T3_d137": ["d1372712"], "T4_apertus_ergo": APH, "T12_9e85_llama": ["9e85d3ec", "9a2b75d6", "fb32c437"],
 "ALL": ["9e85d3ec", "9a2b75d6", "fb32c437", "d1372712"] + APH,
}
for name, hs in tests.items():
    Q = copy.deepcopy(P)
    for h in hs: Q[sid(h)] = ap(h) if h in APH else R[h]
    out = copy.deepcopy(raw)
    if wrapped: out["predictions"] = Q
    else: out = Q
    json.dump(out, open(f"{OUT}/{name}.json", "w"))
    ch = [s for s in P if json.dumps(P[s], sort_keys=True) != json.dumps(Q[s], sort_keys=True)]
    print(f"wrote {name}.json  rows changed: {len(ch)}")
