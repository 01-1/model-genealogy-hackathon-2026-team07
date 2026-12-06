"""Write isolation-legal per-student per-teacher scores for iso_build.py (--lik) from data/iclstyle/scores.json, and a
copy of iso_build.py with the score ADDED as a fifth logistic feature (mg/icl_iso_build_add.py). CPU only."""
import json, re, numpy as np
C = "/home/team07/work/celene"; D = f"{C}/data/iclstyle"
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
S = json.load(open(f"{C}/students.json")); H = {k.split("/")[1]: k for k in S}
sc = json.load(open(f"{D}/scores.json"))
def z(row, keys):
    v = np.array([row[t] for t in keys]); nul = np.array([x for k, x in row.items() if k.startswith("null_")])
    return {t: float((row[t] - nul.mean()) / (nul.std() + 1e-9)) for t in keys}   # in units of the student's own null-teacher spread
out = {"ans": {}, "think": {}, "comb": {}, "ansz": {}}
for h, sid in H.items():
    a = sc["ans_isoN"].get(h); t = sc["think_isoN"].get(h)
    if a: out["ans"][sid] = {k: a[k] for k in T}; out["ansz"][sid] = z(a, T)
    if t: out["think"][sid] = z(t, [k for k in T if k in t])
    if a:
        za = z(a, T); zt = z(t, [k for k in T if k in t]) if t else {}
        out["comb"][sid] = {k: (za[k] + zt[k]) / 2 if k in zt else za[k] for k in T}
for k, v in out.items(): json.dump({"unmix": v}, open(f"{D}/iso_lik_{k}.json", "w")); print(k, len(v))
src = open(f"{C}/mg/iso_build.py").read()
def rep(a, b):
    global src
    assert a in src, a[:60]; src = src.replace(a, b)
rep('ap.add_argument("--lik");', 'ap.add_argument("--lik"); ap.add_argument("--add");')
rep('LIK = json.load(open(a.lik))[a.lik_key] if a.lik else None', 'LIK = json.load(open(a.lik))[a.lik_key] if a.lik else None\nADD = json.load(open(a.add))["unmix"] if a.add else {}\ndef addf(sid, t):\n    row = ADD.get(sid, {}); sd = (sum(v * v for v in row.values()) / max(1, len(row))) ** 0.5 or 1.0\n    return row.get(t, 0.0) / sd')
rep('0.0 if a.no_think else think(h, t)) for t in T}', '0.0 if a.no_think else think(h, t), addf(sid, t)) for t in T}')
rep('X = [(1.0, -(feats[s][t][0] or 0.0), feats[s][t][1], feats[s][t][2]) for s in train for t in T]', 'X = [(1.0, -(feats[s][t][0] or 0.0), feats[s][t][1], feats[s][t][2], feats[s][t][3]) for s in train for t in T]')
rep('w = [-1.0, 0.5, 0.5, 0.5]', 'w = [-1.0, 0.5, 0.5, 0.5, 0.5]')
rep('g = [0.0] * 4', 'g = [0.0] * 5'); rep('for k in range(4): g[k]', 'for k in range(5): g[k]')
rep('x = (1.0, -(f[0] or 0.0), f[1], f[2]); return', 'x = (1.0, -(f[0] or 0.0), f[1], f[2], f[3]); return')
rep('weights [bias, likelihood, identity, think]', 'weights [bias, likelihood, identity, think, icl-added]')
rep('p = f"{C}/data/tmp_iso.json"', 'p = f"{C}/data/iclstyle/tmp_iso_add.json"')
open(f"{C}/mg/icl_iso_build_add.py", "w").write(src); print("wrote icl_iso_build_add.py")
