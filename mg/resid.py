"""Additivity test on weight deltas. For each family: regress each student's delta on the public
labeled deltas, then look at cosines BETWEEN RESIDUALS. Pure run-to-run noise gives ~0; a shared
recipe component (e.g. the same swapped teacher) gives clearly positive cosines."""
import json, os, sys, numpy as np
W = os.path.expanduser("~/work/celene"); S = {k.split("/")[1]: v for k, v in json.load(open(f"{W}/students.json")).items()}
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def lab(h):
    tr = S[h].get("token_truth")
    if not tr: return ""
    ts = sorted({t for c in tr.values() for t, v in c.items() if v}); return "KEY:" + (",".join(ts) if ts else "control")
for fam in sys.argv[1:]:
    z = np.load(f"{W}/data/gram/{fam}.npz"); ids = [str(x) for x in z["ids"]]; G = z["G"]
    nz = [i for i in range(len(ids)) if G[i, i] > 0]; ids = [ids[i] for i in nz]; G = G[np.ix_(nz, nz)]
    pub = [i for i, h in enumerate(ids) if lab(h).startswith("KEY:") and lab(h) != "KEY:control"]
    # drop duplicate-recipe anchors (cos>0.95 with an earlier anchor)
    anc = []
    for i in pub:
        if all(G[i, j] / np.sqrt(G[i, i] * G[j, j]) < 0.95 for j in anc): anc.append(i)
    print(f"\n===== {fam}: {len(ids)} students, anchors {[ids[i][:8] for i in anc]}")
    Ga = G[np.ix_(anc, anc)]; C = np.eye(len(ids))
    coef = {}
    for s in range(len(ids)):
        if s in anc: C[s, :] = 0; continue
        b = np.linalg.solve(Ga, G[anc, s]); coef[s] = b
        for k, a in enumerate(anc): C[s, a] -= b[k]
    Gr = C @ G @ C.T
    rest = [s for s in range(len(ids)) if s not in anc]
    # order by dominant anchor then by residual size
    rest.sort(key=lambda s: (int(np.argmax(coef[s])), -Gr[s, s] / G[s, s]))
    print("student   coef on anchors      R2    |resid|/|delta|")
    for s in rest:
        print(f"{ids[s][:8]}  {np.round(coef[s], 2)}  {1 - Gr[s, s] / G[s, s]:.3f}  {np.sqrt(Gr[s, s] / G[s, s]):.2f}  {lab(ids[s])}")
    d = np.sqrt(np.maximum(np.diag(Gr), 1e-30)); Cr = Gr / np.outer(d, d)
    print("cosine between residuals (rows/cols in the order above):")
    print("          " + " ".join(ids[s][:6] for s in rest))
    for s in rest: print(ids[s][:8] + "  " + " ".join(f"{Cr[s, t]:6.2f}" for t in rest))
