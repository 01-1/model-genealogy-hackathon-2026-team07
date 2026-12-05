"""Held-out test: learn an 'ergo' direction from residuals in ONE Gemma-12B cluster (ergo sub-variants minus
non-ergo sub-variants), then score every student in the OTHER cluster by cosine with it. All from the Gram matrix."""
import json, os, numpy as np
W = os.path.expanduser("~/work/celene"); z = np.load(f"{W}/data/gram/gemma4-M.npz"); ids = [str(x)[:8] for x in z["ids"]]; G = z["G"]
ix = {h: i for i, h in enumerate(ids)}; n = len(ids)
A, B = "378bfb1c", "d0f25bd6"
clA = {"ergo": ["536a635e", "c7d39256", "5ba3ff6b", "7d6c3686", "9c7723b2", "81ae97f2"], "no": ["038c3edb", "a39835e0", "c6777ca8"], "copy": ["9870ba1a"]}
clB = {"ergo": ["fcc75b6a", "db5bb7db", "e1242b3c", "fa705e29"], "no": ["c65c6abf", "b38a459a", "7bb2dbb1"], "copy": ["5ca812ab", "3ebcc2a7"]}
def resid_coef(h, anchor):   # row vector c with r_h = c . V
    c = np.zeros(n); c[ix[h]] = 1; c[ix[anchor]] -= G[ix[h], ix[anchor]] / G[ix[anchor], ix[anchor]]; return c
def direction(cl, anchor):
    e = np.mean([resid_coef(h, anchor) for h in cl["ergo"]], 0) - np.mean([resid_coef(h, anchor) for h in cl["no"]], 0); return e
cos = lambda a, b: (a @ G @ b) / np.sqrt((a @ G @ a) * (b @ G @ b))
for name, src, sa, dst, da in [("learn in A, test in B", clA, A, clB, B), ("learn in B, test in A", clB, B, clA, A)]:
    e = direction(src, sa); print(f"\n{name}:")
    rows = [(cos(resid_coef(h, da), e), h, k) for k, hs in dst.items() for h in hs]
    for c_, h, k in sorted(rows, reverse=True): print(f"   {h}  cos with ergo direction {c_:+.3f}   likelihood label: {k}")
eA, eB = direction(clA, A), direction(clB, B); print(f"\ncosine between the two independently learned ergo directions: {cos(eA, eB):+.3f}")
# gemma4-L novel recipe and other families can't be compared (different parameter space)
