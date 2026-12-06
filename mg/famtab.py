"""Per-source mean trace loss for every student of a family, and differences vs a chosen origin student."""
import json, glob, sys
def load(h):
    o = {}
    for d in ("data/scores_reasoning", "data/scores_null"):
        f = [x for x in glob.glob(d + "/*") if h in x]
        if f: o.update(json.load(open(f[0])))
    return o
def m(o, cap=None):
    v = [x for c, d in o.items() if (cap is None or c == cap) for x in d.values() if x is not None]
    return sum(v) / len(v) if v else float("nan")
def paired(S, C, t, cap=None):
    v = [S[t][c][k] - C[t][c][k] for c in S[t] if (cap is None or c == cap) and c in C.get(t, {}) for k in S[t][c] if k in C[t][c] and S[t][c][k] is not None and C[t][c][k] is not None]
    return sum(v) / len(v) if v else float("nan")
origin, studs = sys.argv[1], sys.argv[2:]
R = {h: load(h) for h in [origin] + studs}
srcs = sorted(R[origin])
print("raw mean loss      " + "  ".join(f"{h:>8s}" for h in [origin] + studs))
for t in srcs: print(f"  {t:14s} " + "  ".join(f"{m(R[h][t]) if t in R[h] else float('nan'):8.3f}" for h in [origin] + studs))
caps = ["reasoning", "math", "IF", "agentic"]
for h in studs:
    print(f"\n{h} minus {origin} (paired by item):  all | " + " ".join(f"{c:>9s}" for c in caps))
    for t in srcs:
        if t in R[h]: print(f"  {t:14s} {paired(R[h], R[origin], t):+.3f} | " + " ".join(f"{paired(R[h], R[origin], t, c):+9.3f}" for c in caps))
