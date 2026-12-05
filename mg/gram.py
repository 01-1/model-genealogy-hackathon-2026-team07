"""Gram matrix of weight-delta samples per family (CPU, chunked over mmap). Reads Violet's
~/work/weightdelta/samples/<id>.npy (read-only). Writes ~/work/celene/data/gram/<family>.npz {ids, G}."""
import json, os, sys, time, numpy as np
W = os.path.expanduser("~/work"); OUT = f"{W}/celene/data/gram"; os.makedirs(OUT, exist_ok=True)
S = json.load(open(f"{W}/celene/students.json"))
fams = {}
for sid, v in S.items():
    h = sid.split("/")[1]
    if os.path.exists(f"{W}/weightdelta/samples/{h}.npy"): fams.setdefault(v.get("family"), []).append(h)
only = sys.argv[1:] 
for fam, ids in sorted(fams.items(), key=lambda kv: len(kv[1])):
    if only and fam not in only: continue
    if os.path.exists(f"{OUT}/{fam}.npz"): continue
    V = [np.load(f"{W}/weightdelta/samples/{h}.npy", mmap_mode="r") for h in ids]
    n = min(len(v) for v in V); 
    if len(set(len(v) for v in V)) > 1: print(fam, "length mismatch", sorted(set(len(v) for v in V)), flush=True)
    G = np.zeros((len(ids), len(ids)), np.float64); t0 = time.time(); CH = 8_000_000
    for a in range(0, n, CH):
        X = np.stack([np.asarray(v[a:a + CH], dtype=np.float32) for v in V]).astype(np.float64)
        G += X @ X.T
    np.savez(f"{OUT}/{fam}.npz", ids=np.array(ids), G=G, n=n)
    print(fam, len(ids), "students", n, "dims", round(time.time() - t0), "s", flush=True)
print("GRAM_DONE", flush=True)
