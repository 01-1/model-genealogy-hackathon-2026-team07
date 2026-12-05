"""Isolation track: unmix each student's likelihood shift against a bleed matrix measured on a public model.
shift_s(t)  = centred loss profile of student s over teacher/null texts  minus  the same for the public reference
M_T(t)      = centred loss profile of (reference fine-tuned on teacher T) minus the same for the reference
Solve shift_s ~= sum_T a_T * M_T with a_T >= 0 (NNLS). a_T is the evidence for teacher T.
No base model, no sibling students. usage: iso_unmix.py [--tag qwen] [--z] [--percap]"""
import json, glob, os, sys, argparse, numpy as np
from scipy.optimize import nnls
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="qwen"); ap.add_argument("--z", action="store_true"); ap.add_argument("--out", default="iso_unmix.json"); ap.add_argument("--no-null-rows", action="store_true"); ap.add_argument("--nuisance", default="")
a = ap.parse_args(); W = os.path.expanduser("~/work"); C = f"{W}/celene"; CAPS = ["reasoning", "math", "IF", "agentic"]
S = json.load(open(f"{C}/students.json")); T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
ld = lambda p: json.load(open(p)) if os.path.exists(p) else {}
def cm(d, t, c):
    v = d.get(t, {}).get(c, {}); v = list(v.values()) if isinstance(v, dict) else []
    return float(np.mean(v)) if len(v) >= 5 else None
FT = {os.path.basename(f)[:-5].split("__")[1]: json.load(open(f)) for f in glob.glob(f"{C}/data/scores_ft/{a.tag}__*.json")}
assert "BASE" in FT, "need BASE"; have = [t for t in T if t in FT]; print("fine-tuned teachers available:", have, "+", [k for k in FT if k not in T and k != "BASE"], file=sys.stderr)
TRACE_ROWS = ["large", "beam", "inkling", "muse", "ergo", "nemotron"] + ([] if a.no_null_rows else ["null_deepseek", "null_cohere", "null_gemini37"])
RESP_ROWS = T + ([] if a.no_null_rows else ["null_haiku", "null_gemini"])
def profile(get):      # get(view, t, c) -> mean loss or None ; returns dict key->(view,t,c) value
    return {(v, t, c): get(v, t, c) for v, rows in (("trace", TRACE_ROWS), ("resp", RESP_ROWS)) for t in rows for c in CAPS}
def centre(p, keys):   # centre (and optionally scale) within each (view, cap) block
    out = {}
    for v in ("trace", "resp"):
        for c in CAPS:
            ks = [k for k in keys if k[0] == v and k[2] == c]; xs = np.array([p[k] for k in ks])
            if len(xs) == 0: continue
            xs = xs - np.median(xs)
            if a.z: xs = xs / (xs.std() or 1.0)
            out.update(dict(zip(ks, xs)))
    return out
ref_get = lambda m: (lambda v, t, c: cm(FT[m].get(v, {}), t, c))
P_base = profile(ref_get("BASE")); P_ft = {t: profile(ref_get(t)) for t in FT if t != "BASE"}
def student_get(h):
    tr = ld(f"{C}/data/scores_reasoning/{h}.json"); rs = ld(f"{W}/scores/{h}.json"); nl = ld(f"{C}/data/scores_null/{h}.json")
    def g(v, t, c):
        if t.startswith("null_"): return cm(nl, t, c)
        return cm(tr if v == "trace" else rs, t, c)
    return g
res, diag = {}, {}
for sid in S:
    h = sid.split("/")[1]; Ps = profile(student_get(h))
    keys = [k for k in Ps if Ps[k] is not None and P_base.get(k) is not None and all(P_ft[t].get(k) is not None for t in have)]
    if len(keys) < 20: continue
    cs, cb = centre(Ps, keys), centre(P_base, keys); shift = np.array([cs[k] - cb[k] for k in keys])
    nz = [t for t in a.nuisance.split(",") if t and t in P_ft and all(P_ft[t].get(k) is not None for k in keys)]
    M = np.stack([[centre(P_ft[t], keys)[k] - cb[k] for k in keys] for t in have + nz], 1)       # rows = texts, cols = teachers (+ nuisance)
    coef, rn = nnls(-M, -shift) if False else nnls(M, shift)                                  # same sign convention: negative = likes more
    r2 = 1 - rn ** 2 / float(shift @ shift)
    res[sid] = {t: float(c * np.linalg.norm(M[:, j])) for j, (t, c) in enumerate(zip(have, coef))}   # contribution size
    naive = {}
    for t in have:
        vs = [-(cs[k] - cb[k]) for k in keys if k[1] == t]; naive[t] = float(np.mean(vs)) if vs else 0.0
    nullshift = [-(cs[k] - cb[k]) for k in keys if k[0] == 'trace' and k[1].startswith('null_')]
    diag[sid] = dict(r2=float(r2), n=len(keys), naive=naive, nz=[float(x) for x in coef[len(have):]], tot=float(sum(res[sid].values())), nullshift=float(np.mean(nullshift)) if nullshift else None, norm=float(np.linalg.norm(shift)))
json.dump({"unmix": res, "naive": {s: d["naive"] for s, d in diag.items()}, "diag": diag}, open(f"{C}/data/{a.out}", "w"))
print("generic-shift diagnostics (is the student distilled at all?)", file=sys.stderr)
for s_ in sorted(diag, key=lambda x: (S[x]["family"], -(diag[x]["nullshift"] or 0))):
    d = diag[s_]; tr = S[s_].get("token_truth"); lab = ("CONTROL" if tr and not any(x for c in tr.values() for x in c.values()) else ("distilled" if tr else ""))
    print(f"   {s_.split(chr(47))[1][:8]} {S[s_]['family']:10s} nullshift {d['nullshift'] if d['nullshift'] is not None else float('nan'):+.2f}  nuisance {d['nz']}  total {d['tot']:.2f}  |shift| {d['norm']:.2f}  R2 {d['r2']:.2f}  {lab}", file=sys.stderr)
def truth(sid, t): return any(S[sid]["token_truth"][c].get(t) for c in CAPS)
dist = [s for s in res if S[s].get("token_truth") and any(truth(s, t) for t in T)]
def auc(rows):
    pos = [x for x, y in rows if y]; neg = [x for x, y in rows if not y]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg))
print(f"students unmixed: {len(res)}; public distilled: {len(dist)}", file=sys.stderr)
print(f"teacher-level AUC on public distilled:  unmixed {auc([(res[s][t], truth(s, t)) for s in dist for t in have]):.3f}   naive shift (no unmixing) {auc([(diag[s]['naive'][t], truth(s, t)) for s in dist for t in have]):.3f}", file=sys.stderr)
# within-student AUC (ranking teachers inside each student), which is what a per-row forecast needs
ws = [auc([(res[s][t], truth(s, t)) for t in have]) for s in dist]; wn = [auc([(diag[s]['naive'][t], truth(s, t)) for t in have]) for s in dist]
print(f"mean within-student AUC: unmixed {np.mean(ws):.3f}   naive {np.mean(wn):.3f}", file=sys.stderr)
for s in dist:
    print("  ", s.split("/")[1][:8], S[s]["family"], f"R2={diag[s]['r2']:.2f}", " ".join(f"{t}{'*' if truth(s,t) else ''}:{res[s][t]:.2f}" for t in sorted(have, key=lambda t: -res[s][t])), file=sys.stderr)
# the bleed matrix itself: fine-tune on row T, improvement on column t's trace text (mean over caps), relative to median
print("\nbleed matrix (trace view): train on row, gain on column text, centred per row; + = likes more", file=sys.stderr)
cols = ["large", "beam", "inkling", "muse", "ergo", "nemotron", "null_deepseek", "null_cohere", "null_gemini37"]
print("           " + " ".join(f"{c.replace('null_','N-')[:8]:>8s}" for c in cols), file=sys.stderr)
for t in [x for x in FT if x != "BASE"]:
    g = []
    for c_ in cols:
        vs = [P_base[("trace", c_, c)] - P_ft[t][("trace", c_, c)] for c in CAPS if P_base.get(("trace", c_, c)) is not None and P_ft[t].get(("trace", c_, c)) is not None]
        g.append(np.mean(vs) if vs else np.nan)
    g = np.array(g); g = g - np.nanmedian(g); print(f"{t:10s} " + " ".join(f"{x:+8.2f}" for x in g), file=sys.stderr)
