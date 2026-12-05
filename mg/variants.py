"""For each Gemma-12B weight-delta sub-variant: median-referenced trace DiD (mean over caps, lower = more
teacher-like), identity claims, and v6's max probability per teacher."""
import json, glob, os, statistics as st
W = os.path.expanduser("~/work"); S = {k.split("/")[1]: v for k, v in json.load(open(f"{W}/celene/students.json")).items()}
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{W}/celene/data/scores_reasoning/*.json")}
RS = json.load(open(f"{W}/celene/stylo_copy/raw_signals.json")); V6 = json.load(open(f"{W}/preds/v6.json"))
CAPS = ["reasoning", "math", "IF", "agentic"]; T = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
num = lambda x: x if isinstance(x, (int, float)) else 1.0
def cm(d, t, c):
    v = d.get(t, {}).get(c, {}); return st.mean(v.values()) if v else None
def own(h, c):
    r = {t: cm(R[h], t, c) for t in T}; r = {t: v for t, v in r.items() if v is not None}; m = st.mean(r.values()); return {t: v - m for t, v in r.items()}
fam = [h for h in R if S.get(h, {}).get("family") == "gemma4-M"]
def did(h):
    out = {}
    for t in T:
        vs = []
        for c in CAPS:
            o = [own(x, c).get(t) for x in fam if x != h]; o = [x for x in o if x is not None]
            a = own(h, c).get(t)
            if a is not None and o: vs.append(a - st.median(o))
        out[t] = st.mean(vs) if vs else None
    return out
G = {"anchor A 378bfb1c (key beam,inkling,maverick)": ["378bfb1c", "9870ba1a"],
     "A1": ["536a635e", "c7d39256", "5ba3ff6b"], "A2": ["7d6c3686", "9c7723b2", "81ae97f2"], "A3": ["038c3edb", "a39835e0"], "A4": ["c6777ca8"],
     "anchor B d0f25bd6 (key muse,large,maverick)": ["d0f25bd6", "5ca812ab", "3ebcc2a7"],
     "B1": ["fcc75b6a", "db5bb7db", "e1242b3c"], "B2": ["c65c6abf", "b38a459a"], "B3": ["fa705e29"], "B4": ["7bb2dbb1"]}
full = {h[:8]: h for h in S}
for g, hs in G.items():
    print(f"\n{g}")
    for h8 in hs:
        h = full[h8]; d = did(h) if h in R else None
        ds = " ".join(f"{t}:{d[t]:+.2f}" for t in T if d and d[t] is not None) if d else "(no trace scores)"
        idd = {k: v for k, v in RS.get(h, {}).get("identity", {}).items() if v}
        m = V6.get("henryac/" + h, {}); v6 = {t: max(num(m[c][t]) for c in CAPS) for t in m.get("reasoning", {})} if "reasoning" in m else {}
        v6s = " ".join(f"{t}:{p:.2f}" for t, p in sorted(v6.items(), key=lambda kv: -kv[1])[:5] if p >= 0.15)
        print(f"  {h8}  DiD[{ds}]  id{idd}  v6[{v6s}]")
