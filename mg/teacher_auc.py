import os, sys, glob, json, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from mg.calibrate_submit import C, S, T, compute_did, is_control, load_scores, zrows
d = os.path.expanduser(sys.argv[1]); did, mode = compute_did(load_scores(d), {}); z = zrows(did)
def auc(pairs):
    pos=[x for x,y in pairs if y]; neg=[x for x,y in pairs if not y]
    return sum((p<n)+0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg)) if pos and neg else float("nan")
for agg_name, agg in [("min z over caps", min), ("mean z over caps", lambda v: sum(v)/len(v)), ("sum of negative z", lambda v: sum(x for x in v if x<0))]:
    pairs=[]
    for sid in z:
        tr=S[sid].get("token_truth")
        if not tr or is_control(sid): continue
        for t in T:
            zs=[z[sid][(c,t)] for c in C if (c,t) in z[sid]]
            if zs: pairs.append((agg(zs), 1 if any(tr[c][t] for c in C) else 0))
    print(f"teacher-level AUC [{agg_name}] = {auc(pairs):.3f}  (n={len(pairs)}, pos={sum(y for _,y in pairs)})")
print()
for sid in sorted(z, key=lambda s: S[s]["family"]):
    tr=S[sid].get("token_truth")
    if not tr or is_control(sid): continue
    ev=sorted((min(z[sid][(c,t)] for c in C if (c,t) in z[sid]), t) for t in T if any((c,t) in z[sid] for c in C))
    truth=sorted({t for c in C for t in T if tr[c][t]})
    print(f"{sid[8:16]} {S[sid]['family']:9s} truth={truth}  evidence: " + " ".join(f"{t}:{v:+.1f}{'*' if t in truth else ''}" for v,t in ev[:5]))
