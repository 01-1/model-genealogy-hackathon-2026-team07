"""Stacked ensemble over the per-level signals (idea #1: "predictor / ensemble over classifiers").

Per (student, capability, teacher) cell features:
  f_prior  logit of v5 probability (public-key prior + weight-delta recipe copies)
  f_zr     reasoning-trace likelihood, difference-in-differences z (Celene)
  f_za     answer-text likelihood z
  f_id     log1p(identity claims naming the teacher's vendor), teacher-wide
  f_pick   share of "which response is yours" picks minus 1/9 (only if pick files exist)
Two L2 logistic models: one for cells, one for "teacher used anywhere" (max over caps).
Evaluated by leave-one-public-student-out with the local scorer replica (sim.py), against
v5 (prior only) and v6 (v5 + fitted likelihood nudge) under the same protocol.

Usage: python method/ensemble.py [--l2 1.0] [--write TAG]
"""
import argparse, glob, json, math, os, sys
import numpy as np

W = os.path.expanduser("~/work")
sys.path.insert(0, f"{W}/scoring_rule"); sys.path.insert(0, f"{W}/tools")
from best_value import best_teacher
from eval_signals import global_feature, load_item_scores
import sim

ap = argparse.ArgumentParser()
ap.add_argument("--l2", type=float, default=1.0)
ap.add_argument("--write", default=None, help="tag for preds/<tag>.json (private + public)")
ap.add_argument("--smooth", type=float, default=0.5)
ap.add_argument("--drop", default="", help="comma-separated features to zero out, e.g. id,za")
a = ap.parse_args()

ch = json.load(open(f"{W}/challenge.json")); CAPS = list(ch["capabilities"]); STUDS = ch["students"]
T = next(iter(STUDS.values()))["teachers"]
KEYF = {"henryac/" + os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{W}/keys/*.json")}
KEYS = {s: k["ground_truth"] for s, k in KEYF.items()}
INFO = json.load(open(f"{W}/celene/students.json"))
FAM = {s: ("gemma4" if v["family"].startswith("gemma4") else v["family"]) for s, v in INFO.items()}
trained = lambda g: any(v for c in g.values() for v in c.values())
lg = lambda p: math.log(min(max(p, 1e-4), 1 - 1e-4) / (1 - min(max(p, 1e-4), 1 - 1e-4)))
sg = lambda x: 1 / (1 + math.exp(-x))


# ---------- v5 base (same as tools/forecast_v6.py)
def prior(excl=None):
    ks = [g for s, g in KEYS.items() if s != excl and trained(g)]; n = len(ks)
    cell = {t: {c: (sum(g[c][t] for g in ks) + a.smooth * 0.1) / (n + a.smooth) for c in CAPS} for t in T}
    anyp = {t: (sum(any(g[c][t] for c in CAPS) for g in ks) + a.smooth * 0.1) / (n + a.smooth) for t in T}
    return cell, anyp

OV = json.load(open(f"{W}/preds/ov_v5.json"))
PUB_LLAMA = "henryac/fe289b95ac2a4133860f62031ced63dd"
_rec = {c: {t: 1.0 for t in T if KEYS[PUB_LLAMA][c][t]} for c in CAPS}
for s in STUDS:
    if s != PUB_LLAMA and s.split("/")[1][:8] in ("9a2b75d6", "fb32c437"):
        OV[s] = {"recipe": _rec, "weight": 0.5}

def v5(s, cell, anyp):
    o = OV.get(s, {})
    if o.get("zero"): return None, None, None
    pc = {t: dict(cell[t]) for t in T}; pa = dict(anyp)
    if "recipe" in o:
        w = o.get("weight", 0.7)
        for t in T:
            r = {c: o["recipe"].get(c, {}).get(t, 0.0) for c in CAPS}
            pc[t] = {c: w * r[c] + (1 - w) * pc[t][c] for c in CAPS}
            pa[t] = w * float(any(r.values())) + (1 - w) * pa[t]
    tok = o.get("tokens"); tok = {float(k): v for k, v in tok.items()} if tok else None
    return pc, pa, tok


# ---------- signals
def zfeat(pattern):
    F = global_feature(load_item_scores(pattern))
    sd = np.std([v for cc in F.values() for tt in cc.values() for v in tt.values()])
    return {"henryac/" + s: {c: {t: v / sd for t, v in tt.items()} for c, tt in cc.items()} for s, cc in F.items()}

ZR = zfeat(f"{W}/celene/data/scores_reasoning/*.json")
ZA = zfeat(f"{W}/scores/*.json")
z = lambda Z, s, c, t: Z.get(s, {}).get(c, {}).get(t, 0.0)

IDR = json.load(open(f"{W}/celene/stylo_copy/raw_signals.json"))
def idf(s, t):
    d = IDR.get(s.split("/")[1], {}).get("identity", {})
    if t == "large3": return 0.0  # Mistral claims are counted once, under large (d0f25bd6: large, not large3)
    return math.log1p(d.get(t, 0))

PICK = {}
for f in glob.glob(f"{W}/celene/data/pick/*.json"):
    d = json.load(open(f)); PICK["henryac/" + os.path.basename(f)[:-5]] = d
def pickf(s, c, t):
    d = PICK.get(s, {}).get(c)
    if not d: return 0.0
    n = sum(d.values()); return (d.get(t, 0) / n - 1 / 9) if n else 0.0
USE_PICK = bool(PICK)

NAMES = ["prior", "zr", "za", "id"] + (["pick"] if USE_PICK else [])
def cell_x(s, c, t, pc):
    x = [lg(pc[t][c]), z(ZR, s, c, t), z(ZA, s, c, t), idf(s, t)]
    if USE_PICK: x.append(pickf(s, c, t))
    return x
def teach_x(s, t, pc, pa):
    x = [lg(pa[t]), max(z(ZR, s, c, t) for c in CAPS), max(z(ZA, s, c, t) for c in CAPS), idf(s, t)]
    if USE_PICK: x.append(max(pickf(s, c, t) for c in CAPS))
    return x


# ---------- L2 logistic (Newton); intercept and prior coefficient unpenalised
DROP = [NAMES.index(n) for n in a.drop.split(",") if n]
def fit(X, y):
    X = np.asarray(X, float); X[:, DROP] = 0.0
    X = np.c_[np.ones(len(X)), X]; y = np.asarray(y, float)
    pen = np.full(X.shape[1], a.l2); pen[:2] = 1e-6
    w = np.zeros(X.shape[1]); w[1] = 1.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) + pen * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen)
        w -= np.linalg.solve(H, g)
    return w
pred = lambda w, x: sg(float(w[0] + np.dot(w[1:], x)))

def train(studs):
    Xc, yc, Xt, yt = [], [], [], []
    for s in studs:
        pc, pa, _ = v5(s, *prior(s))
        if pc is None: continue
        for t in T:
            Xt.append(teach_x(s, t, pc, pa)); yt.append(max(KEYS[s][c][t] for c in CAPS))
            for c in CAPS: Xc.append(cell_x(s, c, t, pc)); yc.append(KEYS[s][c][t])
    return fit(Xc, yc), fit(Xt, yt)

def ens_probs(s, wc, wt, cell, anyp):
    pc, pa, tok = v5(s, cell, anyp)
    if pc is None: return None
    qc = {t: {c: pred(wc, cell_x(s, c, t, pc)) for c in CAPS} for t in T}
    qa = {t: max(pred(wt, teach_x(s, t, pc, pa)), max(qc[t].values())) for t in T}
    return qc, qa, tok

def v6_probs(s, br, ba, cell, anyp):  # tools/forecast_v6.py nudge
    pc, pa, tok = v5(s, cell, anyp)
    if pc is None: return None
    new = {t: {c: sg(lg(pc[t][c]) + br * z(ZR, s, c, t) + ba * z(ZA, s, c, t)) for c in CAPS} for t in T}
    pa2 = {t: min(0.99, max(max(new[t].values()), pa[t] + max(new[t].values()) - max(pc[t].values()))) for t in T}
    return new, pa2, tok

# v7 rules (tools/forecast_v6.py --identity --br-gl 1): nudge strength 1 for gemma4-L, identity floor on argmax cell
RULES = [("inkling", 4, 0.85), ("beam", 3, 0.85), ("ergo", 3, 0.85), ("nemotron", 3, 0.85)]
def v7_probs(s, br, ba, cell, anyp):
    if INFO[s]["family"] == "gemma4-L" and br > 0: br = 1.0
    r = v6_probs(s, br, ba, cell, anyp)
    if r is None or r[0] is None: return r
    pc, pa, tok = r; d = IDR.get(s.split("/")[1], {}).get("identity", {})
    cl = [(t, p) for t, thr, p in RULES if d.get(t, 0) >= thr]
    m = d.get("large", 0); cl += [("large", 0.7)] if m >= 3 else ([("large", 0.4)] if m >= 1 else [])
    for t, p in cl:
        am = max(CAPS, key=lambda c: pc[t][c]); pc[t][am] = max(pc[t][am], p); pa[t] = max(pa[t], pc[t][am])
    return pc, pa, tok

def v6_fit(studs):
    def ll(br, ba):
        L = 0.0
        for s in studs:
            r = v6_probs(s, br, ba, *prior(s))
            if r is None: continue
            for t in T:
                for c in CAPS:
                    y = KEYS[s][c][t]; p = min(max(r[0][t][c], 1e-4), 1 - 1e-4)
                    L -= y * math.log(p) + (1 - y) * math.log(1 - p)
        return L
    return min(((br / 4, ba / 10) for br in range(25) for ba in range(-10, 21)), key=lambda b: ll(*b))

def encode(r):
    if r is None or r[0] is None: return {}
    qc, qa, tok = r; res = {t: best_teacher(qc[t], qa[t], tok) for t in T}
    return {c: {t: res[t][c] for t in T} for c in CAPS}


# ---------- LOO on public students
PUB = sorted(KEYS)
subs = {"v5": {}, "v6": {}, "v7": {}, "ens": {}}
for s in PUB:
    rest = [o for o in PUB if o != s]
    cell, anyp = prior(s)
    subs["v5"][s] = encode(v5(s, cell, anyp))
    b6 = v6_fit(rest)
    subs["v6"][s] = encode(v6_probs(s, *b6, cell, anyp))
    subs["v7"][s] = encode(v7_probs(s, *b6, cell, anyp))
    wc, wt = train(rest)
    subs["ens"][s] = encode(ens_probs(s, wc, wt, cell, anyp))
fam = {s: FAM[s] for s in PUB}
print(f"features: {NAMES}  l2={a.l2}  pick files: {len(PICK)}")
for k, sub in subs.items():
    per = " ".join(f"{s[8:16]}:{sim.student_loss(sub[s], KEYF[s]):.4f}" for s in PUB)
    print(f"LOO public score {k:4s} {sim.score(sub, KEYF, fam):6.2f}   loss {per}")
wc, wt = train(PUB)
print("cell coefs   ", dict(zip(["b0"] + NAMES, np.round(wc, 3))))
print("teacher coefs", dict(zip(["b0"] + NAMES, np.round(wt, 3))))

if a.write:
    cell, anyp = prior()
    out = {s: encode(ens_probs(s, wc, wt, cell, anyp)) for s in STUDS if STUDS[s]["split"] != "public"}
    for s in PUB:  # public students: answer keys, same as v6
        g, tg = KEYS[s], KEYF[s]["token_ground_truth"]
        if not trained(g): out[s] = {}; continue
        res = {}
        for t in T:
            pcs = {c: float(g[c][t]) for c in CAPS}
            used = [float(tg[c][t]) for c in CAPS if g[c][t] and tg[c][t]]
            tok = {c: {(float(tg[c][t]) if g[c][t] and tg[c][t] else (used[0] if used else 250.0)): 1.0} for c in CAPS}
            res[t] = best_teacher(pcs, float(any(pcs.values())), tok)
        out[s] = {c: {t: res[t][c] for t in T} for c in CAPS}
    json.dump(out, open(f"{W}/preds/{a.write}.json", "w"), indent=0)
    nk = {s: encode(ens_probs(s, wc, wt, *prior(s))) for s in PUB}  # no-keys public rows (like v7c_nk)
    json.dump(nk, open(f"{W}/preds/{a.write}_nk_public.json", "w"), indent=0)
    print("wrote", f"{W}/preds/{a.write}.json", len(out), "students")
