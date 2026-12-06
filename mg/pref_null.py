"""Null check for grading favouritism: does ANY source's grade separate maverick-with from maverick-without students?"""
import json, glob, os, statistics as st
C = os.path.expanduser("~/work/celene")
P = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{C}/data/pref/*.json")}
def cen(d, field):
    out = {}
    for t, cc in d.get(field, {}).items():
        v = [x for c in cc.values() for x in c.values()]
        if len(v) >= 8: out[t] = st.mean(v)
    if not out: return {}
    m = st.mean(out.values()); return {t: v - m for t, v in out.items()}
MAV = ["378bfb1c","d0f25bd6","9870ba1a","3ebcc2a7","5ca812ab","038c3edb","a39835e0","c65c6abf","b38a459a"]
ERG = ["536a635e","c7d39256","5ba3ff6b","7d6c3686","9c7723b2","81ae97f2","fcc75b6a","db5bb7db","e1242b3c","fa705e29"]
A = ["378bfb1c","9870ba1a","038c3edb","a39835e0","c6777ca8","536a635e","c7d39256","5ba3ff6b","7d6c3686","9c7723b2","81ae97f2"]
B = ["d0f25bd6","3ebcc2a7","5ca812ab","c65c6abf","b38a459a","7bb2dbb1","fcc75b6a","db5bb7db","e1242b3c","fa705e29"]
def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
k0 = next(iter(P)); print("fields:", list(P[k0].keys())[:6])
for field in P[k0]:
    if not isinstance(P[k0][field], dict): continue
    G = {h[:8]: cen(P[h], field) for h in P if not h.startswith("REF_")}
    srcs = sorted({t for g in G.values() for t in g})
    print(f"\n== field {field}: AUC of each source's centred grade;  mav-with vs ergo (within 12B) | cluster A vs B")
    for t in srcs:
        mv = [G[h][t] for h in MAV if h in G and t in G[h]]; er = [G[h][t] for h in ERG if h in G and t in G[h]]
        a = [G[h][t] for h in A if h in G and t in G[h]]; b = [G[h][t] for h in B if h in G and t in G[h]]
        print(f"  {t:16s} mav>ergo {auc(mv, er):.2f} (n {len(mv)},{len(er)})   A>B {auc(a, b):.2f}   mean mav {st.mean(mv) if mv else float('nan'):+.2f} ergo {st.mean(er) if er else float('nan'):+.2f}")
