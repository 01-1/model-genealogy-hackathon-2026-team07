"""Teacher-specific favouritism. Within Gemma-12B, do students that HAVE teacher t grade t's text higher than students
that do not? Labels: public keys + weight-cluster pseudo-labels. Rating is row-centred within each student."""
import json, glob, os, math, statistics as st
C = os.path.expanduser("~/work/celene"); P = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{C}/data/pref/*.json")}
A = ["378bfb1c", "9870ba1a", "038c3edb", "a39835e0", "c6777ca8", "536a635e", "c7d39256", "5ba3ff6b", "7d6c3686", "9c7723b2", "81ae97f2"]
B = ["d0f25bd6", "3ebcc2a7", "5ca812ab", "c65c6abf", "b38a459a", "7bb2dbb1", "fcc75b6a", "db5bb7db", "e1242b3c", "fa705e29"]
ERGO = ["536a635e", "c7d39256", "5ba3ff6b", "7d6c3686", "9c7723b2", "81ae97f2", "fcc75b6a", "db5bb7db", "e1242b3c", "fa705e29"]
MAV = ["378bfb1c", "d0f25bd6", "9870ba1a", "3ebcc2a7", "5ca812ab", "038c3edb", "a39835e0", "c65c6abf", "b38a459a"]
HAS = {"beam": A, "inkling": A, "muse": B, "large": B, "ergo": ERGO, "maverick": MAV}
full = {h[:8]: h for h in P}; allm = [h for h in A + B if h in full]
print("Gemma-12B students graded:", len(allm), "of", len(A + B))
def prof(h, field):
    out = {}
    for t, cc in P[full[h]].get(field, {}).items():
        v = [x for c in cc.values() for x in c.values()]
        if len(v) >= 8: out[t] = st.mean(v)
    m = st.mean(out.values()); return {t: v - m for t, v in out.items()}, m
def mw(x, y):   # AUC and normal-approx two-sided p
    n1, n2 = len(x), len(y)
    if not n1 or not n2: return float("nan"), float("nan")
    u = sum((a > b) + 0.5 * (a == b) for a in x for b in y); auc = u / (n1 * n2)
    z = (u - n1 * n2 / 2) / math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12); p = math.erfc(abs(z) / math.sqrt(2)); return auc, p
for field in ["reasoning", "response"]:
    R = {h: prof(h, field) for h in allm}
    print(f"\n== grading {field} text: centred grade of teacher t's text, students WITH t vs WITHOUT t")
    print(f"   {'teacher':12s} {'with':>7s} {'without':>8s} {'diff':>7s} {'AUC':>6s} {'p':>7s}   n")
    cols = sorted({t for h in allm for t in R[h][0]})
    for t in cols:
        for lab, grp in ([(t, HAS[t])] if t in HAS else [(t + " |A-vs-B", A), (t + " |ergo", ERGO)]):
            x = [R[h][0][t] for h in allm if h in grp and t in R[h][0]]; y = [R[h][0][t] for h in allm if h not in grp and t in R[h][0]]
            if not x or not y: continue
            a, p = mw(x, y); star = " <--" if t in HAS else ""
            print(f"   {lab.replace('null_','N-'):22s} {st.mean(x):+7.2f} {st.mean(y):+8.2f} {st.mean(x)-st.mean(y):+7.2f} {a:6.2f} {p:7.3f}   {len(x)}/{len(y)}{star}")
    print("   raw mean grade by group: A", round(st.mean(R[h][1] for h in allm if h in A), 2), " B", round(st.mean(R[h][1] for h in allm if h in B), 2))
