"""Sanity checks for the idio dumps: (1) my per-item token-mean vs the existing mean-loss scores, (2) top lexical log-odds words per source."""
import json, os, sys, math, re, collections, numpy as np
W = os.path.expanduser("~/work"); C = W + "/celene"; D = C + "/data/idio/dump/"
def check(tag, old):
    if not os.path.exists(old) or not os.path.exists(f"{D}{tag}__trace__p0.npz"): return
    z = np.load(f"{D}{tag}__trace__p0.npz"); meta = json.loads(str(z["meta"])); loss = z["loss"].astype(np.float64); o = 0; a, b = [], []
    od = json.load(open(old))
    for t, c, i, n in meta:
        v = od.get(t, {}).get(c, {}); v = v.get(str(i)) if isinstance(v, dict) else None
        if v is not None: a.append(loss[o:o + n].mean()); b.append(v)
        o += n
    if a: print(tag[:12], "items", len(a), "corr with existing mean-loss", round(float(np.corrcoef(a, b)[0, 1]), 4), "mean abs diff", round(float(np.mean(np.abs(np.array(a) - np.array(b)))), 4), "means", round(float(np.mean(a)), 3), round(float(np.mean(b)), 3))
check("REF_qwen25_7b", C + "/data/scores_ref/qwen25_7b__trace.json"); check("REF_phi4", C + "/data/scores_ref/phi4__trace.json")
for h in sys.argv[1:]: check(h, C + f"/data/scores_reasoning/{h}.json")
TT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]; NN = ["null_deepseek", "null_cohere", "null_gemini37"]; SRC = TT + NN
U = {s: collections.Counter() for s in SRC}; B = {s: collections.Counter() for s in SRC}
for t in SRC:
    f = (W + "/full/teacher_out/%s.jsonl" if t in TT else C + "/data/null_teacher_out/%s.jsonl") % t
    for l in open(f):
        r = json.loads(l); x = (r.get("reasoning") or "").lower().split()
        U[t].update(x); B[t].update(zip(x, x[1:]))
def top(Cn, s, k=14):
    A = sum(Cn.values(), collections.Counter()); na = sum(A.values()); n = sum(Cn[s].values()); out = []
    for w, ya in A.items():
        y = Cn[s].get(w, 0); yo = ya - y; al = 0.01 + 1000.0 * ya / na
        out.append(((math.log((y + al) / (n - y + 1)) - math.log((yo + al) / (na - n - yo + 1))) / math.sqrt(1 / (y + al) + 1 / (yo + al)), w))
    return [(" ".join(w) if isinstance(w, tuple) else w) for _, w in sorted(out, reverse=True)[:k]]
for s in SRC: print(f"\n{s}\n  words: {top(U, s)}\n  bigrams: {top(B, s)}")
