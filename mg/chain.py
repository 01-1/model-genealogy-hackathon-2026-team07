"""Nested-chain test on weight-delta Gram matrices: G_ij / min(G_ii, G_jj). ~1.00 means the smaller delta is a prefix of the larger."""
import json, glob, os, sys
import numpy as np
C = os.path.expanduser("~/work/celene")
S = {k.split("/")[1]: v for k, v in json.load(open(f"{C}/students.json")).items()}
def key(h):
    tr = S[h].get("token_truth")
    if not tr: return None
    return {c: {t: v for t, v in d.items() if v} for c, d in tr.items()}
for fam in ["llama70b", "gptoss-20b", "apertus-8b", "gemma4-L"]:
    d = np.load(f"{C}/data/gram/{fam}.npz", allow_pickle=True); ids = [str(x) for x in d["ids"]]; G = d["G"]
    o = np.argsort(np.diag(G)); ids = [ids[i] for i in o]; G = G[np.ix_(o, o)]
    print(f"\n== {fam}: students sorted by |delta|^2; entry = G_ij / min(G_ii,G_jj)")
    for i, h in enumerate(ids):
        r = " ".join(f"{(G[i,j]/min(G[i,i],G[j,j]) if min(G[i,i],G[j,j])>1e-9 else float('nan')):5.2f}" for j in range(len(ids)))
        print(f"  {h[:8]} {S[h]['split'][:4]} |d|^2={G[i,i]:8.3f}  {r}")
    for h in ids:
        k = key(h)
        if k is not None:
            tot = sum(v for c in k.values() for v in c.values())
            print(f"  KEY {h[:8]} total={tot:.3g}  {json.dumps(k)}")
