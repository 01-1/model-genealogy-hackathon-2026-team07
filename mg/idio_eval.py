"""Likelihood on teacher-idiosyncratic positions. Reads data/idio/dump/*__trace__p*.npz (idio_dump.py).
usage: idio_eval.py [--parts 0] [--out data/idio/scores.json] [--lik data/idio/iso_lik.json --lik-var a10]"""
import json, glob, os, re, sys, math, argparse, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--parts", default="0"); ap.add_argument("--out"); ap.add_argument("--lik"); ap.add_argument("--lik-var", default="a10")
ap.add_argument("--quiet", action="store_true"); ap.add_argument("--export-items", help="write per-item [full, unique-word, rest] mean nats/word per model, for idio_style.py --mode items"); ap.add_argument("--mnull", action="store_true", help="add the matched null teachers (needs *__mnull__p*.npz dumps)")
a = ap.parse_args(); PARTS = a.parts.split(",")
W = os.path.expanduser("~/work"); C = W + "/celene"; D = C + "/data/idio/dump/"; os.makedirs(C + "/data/idio/wn", exist_ok=True)
S = json.load(open(C + "/students.json")); H = {k.split("/")[1]: k for k in S}
CAPS = ["reasoning", "math", "IF", "agentic"]; TT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]; NN = ["null_deepseek", "null_cohere", "null_gemini37"]
MNF = {os.path.basename(f)[:-6]: f for f in sorted(glob.glob(os.path.expanduser("~/work/celene/data/matchednull/null_out/null_*.jsonl")))} if a.mnull else {}
NN = NN + list(MNF); SRC = TT + NN; NS = len(SRC); SETS = ["trace"] + (["mnull"] if a.mnull else [])
TERSE = [n for n in NN if n in ("null_deepseek", "null_qwen38f", "null_hy4f", "null_hy4", "null_minimax4", "null_minimax31f", "null_step5")]
CTRL = {"gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "gemma4-L": "f1321ca9de0140ae86ae18a27c821e39", "apertus-8b": "de732cc1b66d4e2388c9749966b3ca4f"}
GA = "9870ba1a 038c3edb a39835e0 c6777ca8 536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 378bfb1c".split()
GB = "3ebcc2a7 5ca812ab c65c6abf b38a459a 7bb2dbb1 fcc75b6a db5bb7db e1242b3c fa705e29 d0f25bd6".split()
GE = "536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 fcc75b6a db5bb7db e1242b3c fa705e29".split()
G12 = {"beam": GA, "inkling": GA, "muse": GB, "large": GB, "ergo": GE}
# ---------------- texts and words
TX = {}
for t in SRC:
    f = MNF[t] if t in MNF else (W + "/full/teacher_out/%s.jsonl" if t in TT else C + "/data/null_teacher_out/%s.jsonl") % t
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        x = r.get("reasoning") or ""
        if x.strip(): TX[(t, r["cap"], int(r["i"]))] = x
WRE = re.compile(r"\s*\S+")
def norm(w):
    s = re.sub(r"^\W+|\W+$", "", w); return s or w
WD = {k: [(m.start(), m.end(), m.group().strip().lower()) for m in WRE.finditer(x)] for k, x in TX.items()}
KEYS = sorted([k for k in TX if ("0" in PARTS and k[2] < 30) or ("1" in PARTS and k[2] >= 30)], key=lambda k: (SRC.index(k[0]), CAPS.index(k[1]), k[2]))
KOFF = {}; w_src, w_cap, w_txt, w_raw = [], [], [], []; o = 0
for ki, k in enumerate(KEYS):
    ws = [w for w in WD[k] if w[0] < 6000]
    KOFF[k] = (o, np.array([w[0] for w in ws]), np.array([w[1] for w in ws]), len(ws)); o += len(ws)
    w_src += [SRC.index(k[0])] * len(ws); w_cap += [CAPS.index(k[1])] * len(ws); w_txt += [ki] * len(ws); w_raw += [w[2] for w in ws]
NW = o; w_src = np.array(w_src); w_cap = np.array(w_cap); w_txt = np.array(w_txt); G = w_src * 4 + w_cap
print("texts", len(KEYS), "words", NW, file=sys.stderr)
# ---------------- per-model word nats
def load_model(tag):
    cache = f"{C}/data/idio/wn/{tag}__{'_'.join(PARTS)}{'__mn' if a.mnull else ''}.npy"
    if os.path.exists(cache): return np.load(cache)
    out = np.full(NW, np.nan, np.float32)
    for part, sname in [(p_, s_) for p_ in PARTS for s_ in SETS]:
        z = np.load(f"{D}{tag}__{sname}__p{part}.npz"); meta = json.loads(str(z["meta"])); loss = z["loss"].astype(np.float64); st = z["st"].astype(np.int64); en = z["en"].astype(np.int64); o = 0
        for t, c, i, n in meta:
            k = (t, c, i)
            if k in KOFF and KOFF[k][3]:
                a0, ws, we, nw = KOFF[k]; l, s, e = loss[o:o + n], st[o:o + n], en[o:o + n]
                lim = int(e.max()); nch = int(max(lim, we[-1])) + 2
                d = np.zeros(nch + 1); ln = e - s; pos = ln > 0
                np.add.at(d, s[pos], l[pos] / ln[pos]); np.add.at(d, e[pos], -l[pos] / ln[pos])
                dens = np.cumsum(d); np.add.at(dens, np.minimum(s[~pos], nch - 1), l[~pos])
                cum = np.concatenate([[0.0], np.cumsum(dens)]); wn = cum[we] - cum[ws]; wn[we > lim] = np.nan
                out[a0:a0 + nw] = wn
            o += n
    np.save(cache, out); return out
tags = sorted({os.path.basename(f).split("__")[0] for f in glob.glob(D + "*__trace__p*.npz")})
tags = [t for t in tags if all(os.path.exists(f"{D}{t}__{sn}__p{p}.npz") for p in PARTS for sn in SETS)]
M = np.stack([load_model(t) for t in tags]); MI = {t: i for i, t in enumerate(tags)}
REFS = [t for t in tags if t.startswith("REF_")]; STU = [t for t in tags if not t.startswith("REF_")]
fam = {h: S[H[h]]["family"] for h in STU}
valid = ~np.isnan(M).any(0)
print("models", len(tags), "refs", REFS, "students", len(STU), "valid words", int(valid.sum()), file=sys.stderr)
# ---------------- idiosyncrasy scores per word (no student / base model involved)
rng = np.random.default_rng(0)
def lex_scores():
    cu = collections.defaultdict(lambda: [collections.Counter() for _ in range(5)]); cb = collections.defaultdict(lambda: [collections.Counter() for _ in range(5)])
    for k, ws in WD.items():
        w = [x[2] for x in ws]; cu[k[0]][k[2] % 5].update(w); cb[k[0]][k[2] % 5].update(zip(w, w[1:]))
    sc = np.zeros(NW); scm = np.zeros(NW)
    def zp(y, n, yo, no):
        if y + yo == 0: return 0.0
        al = 0.01 + 500.0 * (y + yo) / (n + no)
        return (math.log((y + al) / (n - y + 1)) - math.log((yo + al) / (no - yo + 1))) / math.sqrt(1 / (y + al) + 1 / (yo + al))
    for f in range(5):
        def tr(c):
            out = {}
            for s in SRC:
                x = collections.Counter()
                for b in range(5):
                    if b != f: x.update(c[s][b])
                out[s] = x
            return out
        U = tr(cu); B = tr(cb); UA = sum(U.values(), collections.Counter()); BA = sum(B.values(), collections.Counter())
        nUA = sum(UA.values()); nBA = sum(BA.values())
        def z(y, ya, n, na):
            if ya == 0: return 0.0
            yo = ya - y; no = na - n; al = 0.01 + 1000.0 * ya / na
            return (math.log((y + al) / (n - y + 1)) - math.log((yo + al) / (no - yo + 1))) / math.sqrt(1 / (y + al) + 1 / (yo + al))
        for s in SRC:
            nU = sum(U[s].values()); nB = sum(B[s].values()); u, bg = U[s], B[s]; zc = {}
            oth = [o for o in SRC if o != s]; nUo = {o: sum(U[o].values()) for o in oth}; nBo = {o: sum(B[o].values()) for o in oth}; mu, mb = {}, {}
            def fmu(x):
                if x not in mu: mu[x] = min(zp(u.get(x, 0), nU, U[o].get(x, 0), nUo[o]) for o in oth)
                return mu[x]
            def fmb(x):
                if x not in mb: mb[x] = min(zp(bg.get(x, 0), nB, B[o].get(x, 0), nBo[o]) for o in oth)
                return mb[x]
            for k in KEYS:
                if k[0] != s or k[2] % 5 != f: continue
                a0, _, _, nw = KOFF[k]; w = w_raw[a0:a0 + nw]
                zu = [z(u.get(x, 0), UA.get(x, 0), nU, nUA) for x in w]
                zb = [z(bg.get(p, 0), BA.get(p, 0), nB, nBA) for p in zip(w, w[1:])]
                for j in range(nw):
                    sc[a0 + j] = max(zu[j], zb[j - 1] if j > 0 else -9, zb[j] if j < nw - 1 else -9)
                    scm[a0 + j] = max(fmu(w[j]), fmb((w[j - 1], w[j])) if j > 0 else -9, fmb((w[j], w[j + 1])) if j < nw - 1 else -9)
    return sc, scm
def cross_scores():
    by_p = collections.defaultdict(dict)
    for k, ws in WD.items():
        w = [norm(x[2]) for x in ws]; by_p[(k[1], k[2])][k[0]] = (set(w), set(zip(w, w[1:])))
    sc = np.zeros(NW); bn = np.zeros(NW, bool)
    for k in KEYS:
        a0, _, _, nw = KOFF[k]; w = [norm(x) for x in w_raw[a0:a0 + nw]]; oth = [v for s, v in by_p[(k[1], k[2])].items() if s != k[0]]
        if not oth: continue
        for j in range(nw):
            lu = sum(w[j] not in o[0] for o in oth) / len(oth)
            lb = sum((w[j - 1], w[j]) not in o[1] for o in oth) / len(oth) if j > 0 else 0.0
            sc[a0 + j] = lu + 0.5 * lb; bn[a0 + j] = lu == 1.0
    return sc, bn
SC = {}; SC["a"], SC["m"] = lex_scores(); SC["c"], CBIN = cross_scores()
if "REF_qwen25_7b" in MI: SC["bq"] = np.nan_to_num(M[MI["REF_qwen25_7b"]].astype(np.float64))
if "REF_phi4" in MI: SC["bp"] = np.nan_to_num(M[MI["REF_phi4"]].astype(np.float64))
SC["rand"] = rng.random(NW)
bounds = np.searchsorted(w_txt, np.arange(len(KEYS) + 1))
if a.export_items:
    ex = {}; cb = CBIN & valid; rs = ~CBIN & valid
    for mi, tag in enumerate(tags):
        d = {}
        for ki, k in enumerate(KEYS):
            lo, hi = bounds[ki], bounds[ki + 1]; v = valid[lo:hi]
            if v.sum() < 8: continue
            row = M[mi, lo:hi]; c = cb[lo:hi]; r_ = rs[lo:hi]
            d["|".join(map(str, k))] = [float(row[v].mean()), float(row[c].mean()) if c.sum() >= 2 else None, float(row[r_].mean()) if r_.sum() >= 2 else None]
        ex[tag] = d
    json.dump(ex, open(a.export_items, "w")); print("exported items", a.export_items, file=sys.stderr)
def top_mask(sc, frac):
    m = np.zeros(NW, bool); s2 = sc + 1e-6 * rng.random(NW)
    for ki in range(len(KEYS)):
        lo, hi = bounds[ki], bounds[ki + 1]; v = np.where(valid[lo:hi])[0]
        if len(v) < 8: continue
        k = max(1, int(round(frac * len(v)))); m[lo + v[np.argsort(-s2[lo:hi][v])[:k]]] = True
    return m
def agg(mask):
    out = np.full((len(tags), NS, 4), np.nan)
    for g in range(NS * 4):
        idx = np.where(mask & valid & (G == g))[0]
        if len(idx) >= 20: out[:, g // 4, g % 4] = M[:, idx].mean(1)
    return out
LV = {"full": (agg(np.ones(NW, bool)), None)}
for d in SC:
    for fr in (5, 10, 25):
        m = top_mask(SC[d], fr / 100); LV[f"{d}{fr}"] = (agg(m), agg(~m))
LV["cbin"] = (agg(CBIN), agg(~CBIN))
# Min-K%-style: each model's OWN k% highest-loss words per text (no teacher-side definition at all)
tgrp0 = np.array([SRC.index(k[0]) * 4 + CAPS.index(k[1]) for k in KEYS])
for fr in (5, 10, 25):
    pt = np.full((len(tags), len(KEYS)), np.nan)
    for ki in range(len(KEYS)):
        lo, hi = bounds[ki], bounds[ki + 1]; v = M[:, lo:hi][:, valid[lo:hi]]
        if v.shape[1] < 8: continue
        k = max(1, int(round(fr / 100 * v.shape[1]))); pt[:, ki] = np.partition(v, v.shape[1] - k, axis=1)[:, v.shape[1] - k:].mean(1)
    L = np.full((len(tags), NS, 4), np.nan)
    for g in range(NS * 4):
        x = pt[:, tgrp0 == g]
        if x.shape[1] >= 5: L[:, g // 4, g % 4] = np.nanmean(x, axis=1)
    LV[f"mink{fr}"] = (L, None)
print("cbin fraction of valid words:", round(float((CBIN & valid).sum() / valid.sum()), 3), file=sys.stderr)
# ---------------- evidence
si = np.array([MI[h] for h in STU], dtype=int)
def X_of(L, setting, ref=None):
    Ls = L[si]
    if setting == "none": return Ls.copy()
    if setting == "pub":
        rs = [MI[r] for r in (ref or REFS)]; return Ls - L[rs].mean(0)[None]
    X = np.full_like(Ls, np.nan)
    for j, h in enumerate(STU):
        f = fam[h]; sib = [MI[x] for x in STU if fam[x] == f]
        if setting == "famctrl":
            if CTRL.get(f) in MI: X[j] = Ls[j] - L[MI[CTRL[f]]]      # no undistilled control (gpt-oss): left NaN, dropped from this setting
        else: X[j] = Ls[j] - np.median(L[sib], axis=0)
    return X
def E_of(X):
    E = X[:, :6, :] - np.nanmean(X[:, 6:, :], axis=1, keepdims=True)     # null-teacher centred, per cap
    return E, np.sort(E, axis=2)[:, :, :2].mean(2), np.nanmean(E, axis=2)
def truth(h, t, c=None):
    tt = S[H[h]].get("token_truth")
    return any(tt[cc].get(t) for cc in ([c] if c else CAPS))
def auc(pos, neg):
    pos = [p for p in pos if p == p]; neg = [n for n in neg if n == n]
    if not pos or not neg: return float("nan")
    return sum((p < n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
def mwp(pos, neg):
    n1, n2 = len(pos), len(neg)
    if not n1 or not n2: return float("nan")
    u = auc(pos, neg) * n1 * n2; z = (u - n1 * n2 / 2) / math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return math.erfc(abs(z) / math.sqrt(2))
PUBD = [h for h in STU if S[H[h]].get("token_truth") and any(truth(h, t) for t in TT + ["maverick", "large3"])]
GM = [h for h in STU if fam[h] == "gemma4-M" and h != CTRL["gemma4-M"] and (h[:8] in GA or h[:8] in GB)]
def evalv(name, setting, ref=None, contrast=False):
    Li, Lc = LV[name]; L = (Li - Lc) if contrast else Li
    return evalX(X_of(L, setting, ref))
def evalX(X):
    E, E2, Em = E_of(X); r = {"E2": E2, "Em": Em, "E": E, "X": X}
    jp = [STU.index(h) for h in PUBD]
    for key, Z in (("pub_auc2", E2), ("pub_aucm", Em)):
        pos = [Z[j, ti] for j in jp for ti, t in enumerate(TT) if truth(STU[j], t)]; neg = [Z[j, ti] for j in jp for ti, t in enumerate(TT) if not truth(STU[j], t)]
        r[key] = auc(pos, neg)
    ws = [auc([Em[j, ti] for ti, t in enumerate(TT) if truth(STU[j], t)], [Em[j, ti] for ti, t in enumerate(TT) if not truth(STU[j], t)]) for j in jp]
    r["pub_within"] = float(np.nanmean(ws)) if ws else float("nan")
    pos = [E[j, ti, ci] for j in jp for ti, t in enumerate(TT) for ci, c in enumerate(CAPS) if truth(STU[j], t, c)]
    neg = [E[j, ti, ci] for j in jp for ti, t in enumerate(TT) for ci, c in enumerate(CAPS) if not truth(STU[j], t, c)]
    r["pub_cap"] = auc(pos, neg)
    g = {}
    for t, hs in G12.items():
        ti = TT.index(t); pos = [Em[STU.index(h), ti] for h in GM if h[:8] in hs]; neg = [Em[STU.index(h), ti] for h in GM if h[:8] not in hs]
        g[t] = (auc(pos, neg), mwp(pos, neg), float(np.mean(pos)) if pos else float("nan"), float(np.mean(neg)) if neg else float("nan"), len(pos), len(neg))
    r["g12"] = g; r["g12_mean"] = float(np.nanmean([v[0] for v in g.values()])) if GM else float("nan"); dps = []
    for t in ("beam", "inkling", "muse", "large"):
        ti = TT.index(t); pos = [Em[STU.index(h), ti] for h in GM if h[:8] in G12[t]]; neg = [Em[STU.index(h), ti] for h in GM if h[:8] not in G12[t]]
        if len(pos) > 1 and len(neg) > 1: dps.append((np.mean(neg) - np.mean(pos)) / (math.sqrt((np.var(pos) + np.var(neg)) / 2) or 1.0))
    r["g12_dprime"] = float(np.mean(dps)) if dps else float("nan")
    # within-student margin: (mean evidence of the student's 2 non-teachers) - (mean of its 2 teachers), in units of the null-teacher spread
    mg = []
    for h in GM:
        j = STU.index(h); mine = [TT.index(t) for t in ("beam", "inkling", "muse", "large") if h[:8] in G12[t]]; notm = [TT.index(t) for t in ("beam", "inkling", "muse", "large") if h[:8] not in G12[t]]
        mg.append(np.mean(Em[j, notm]) - np.mean(Em[j, mine]))
    r["g12_within_correct"] = float(np.mean([m > 0 for m in mg])) if mg else float("nan")
    # generic effect: does a TRUE teacher beat null DeepSeek (uncentred X, mean over caps)?
    Xm = np.nanmean(X, axis=2); ds = SRC.index("null_deepseek"); win = []
    for h in PUBD:
        j = STU.index(h); win += [Xm[j, ti] < Xm[j, ds] for ti, t in enumerate(TT) if truth(h, t)]
    r["pub_true_beats_ds"] = float(np.mean(win)) if win else float("nan"); win = []; fa = []
    for h in GM:
        j = STU.index(h); mine = [t for t in ("beam", "inkling", "muse", "large") if h[:8] in G12[t]]; notm = [t for t in ("beam", "inkling", "muse", "large") if h[:8] not in G12[t]]
        win += [Xm[j, TT.index(t)] < Xm[j, ds] for t in mine]; fa += [Xm[j, TT.index(t)] < Xm[j, ds] for t in notm]
    r["g12_true_beats_ds"] = float(np.mean(win)) if win else float("nan"); r["g12_false_beats_ds"] = float(np.mean(fa)) if fa else float("nan")
    tix = [SRC.index(n) for n in TERSE]; tw, fw = [], []
    for h in PUBD:
        j = STU.index(h)
        for ti_, t in enumerate(TT): (tw if truth(h, t) else fw).extend([Xm[j, ti_] < Xm[j, n] for n in tix])
    r["pub_true_beats_terse"] = (int(sum(tw)), len(tw)); r["pub_false_beats_terse"] = (int(sum(fw)), len(fw))
    r["ranks"] = {}
    for h in STU:
        j = STU.index(h); order = [TT[i] for i in np.argsort(Em[j])]; r["ranks"][h] = order
    return r
RES = {}
def run(label, *args, **kw):
    try: RES[label] = evalv(*args, **kw)
    except Exception as e: print("skip", label, repr(e)[:100], file=sys.stderr)
defs = [d for d in LV if d != "full"]
other = {"bq": ["REF_phi4"], "bp": ["REF_qwen25_7b"]}
for setting in ("none", "pub", "famctrl", "fammed"):
    if setting == "pub" and not REFS: continue
    run(f"full|{setting}", "full", setting)
    if setting == "pub":
        for r in REFS: run(f"full|pub:{r[4:]}", "full", "pub", [r])
    for d in defs:
        ref = None
        if setting == "pub" and d[:2] in other:
            ref = other[d[:2]]
            if ref[0] not in MI: continue
        run(f"{d}|{setting}", d, setting, ref)
        if setting in ("none", "pub") and LV[d][1] is not None: run(f"{d}-common|{setting}", d, setting, ref, True)   # idio minus common (within-text contrast)
# ---- student-side "top-token" aggregation (Yu et al.): per text, mean of the k% most student-favoured word differences (student - reference)
tgrp = np.array([SRC.index(k[0]) * 4 + CAPS.index(k[1]) for k in KEYS])
def tok_agg(setting, mode, frac):
    X = np.full((len(STU), NS, 4), np.nan)
    for j, h in enumerate(STU):
        if setting == "pub": base = M[[MI[r] for r in REFS]].mean(0)
        elif CTRL.get(fam[h]) in MI: base = M[MI[CTRL[fam[h]]]]
        else: base = np.median(M[[MI[x] for x in STU if fam[x] == fam[h]]], axis=0)
        d = M[MI[h]] - base; pt = np.full(len(KEYS), np.nan)
        for ki in range(len(KEYS)):
            lo, hi = bounds[ki], bounds[ki + 1]; v = d[lo:hi][valid[lo:hi]]
            if len(v) < 8: continue
            k = max(1, int(round(frac * len(v))))
            pt[ki] = np.median(v) if mode == "med" else (np.partition(v, k - 1)[:k].mean() if mode == "low" else np.partition(v, len(v) - k)[len(v) - k:].mean())
        for g in range(NS * 4):
            x = pt[tgrp == g]
            if np.isfinite(x).sum() >= 5: X[j, g // 4, g % 4] = np.nanmean(x)
    return X
XT = {}
for setting in (["pub"] if REFS else []) + ["famctrl"]:
    for lab, mode, fr in (("t5", "low", .05), ("t10", "low", .10), ("t25", "low", .25), ("tmed", "med", 0), ("thigh5", "high", .05), ("thigh10", "high", .10), ("thigh25", "high", .25)):
        try: XT[f"{lab}|{setting}"] = tok_agg(setting, mode, fr); RES[f"{lab}|{setting}"] = evalX(XT[f"{lab}|{setting}"])
        except Exception as e: print("skip", lab, setting, repr(e)[:100], file=sys.stderr)
f3 = lambda x: "  nan" if x != x else f"{x:.3f}"
print(f"\npublic distilled students with dumps: {[h[:8] + ':' + fam[h] for h in PUBD]}\ngemma-12B labelled students with dumps: {len(GM)}\n")
print("| variant | setting | pub AUC (2 best caps) | pub AUC (cap mean) | pub within-student | pub cap-level | G12 AUC beam | inkling | muse | large | ergo | G12 mean | G12 d-prime | G12 own-pair beats other pair | true>DS pub | true>DS G12 | false>DS G12 | true>terse nulls pub | false>terse nulls pub |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for lab, r in RES.items():
    v, s = lab.split("|"); g = r["g12"]
    print(f"| {v} | {s} | {f3(r['pub_auc2'])} | {f3(r['pub_aucm'])} | {f3(r['pub_within'])} | {f3(r['pub_cap'])} | " + " | ".join(f3(g[t][0]) for t in ("beam", "inkling", "muse", "large", "ergo")) + f" | {f3(r['g12_mean'])} | {f3(r['g12_dprime'])} | {f3(r['g12_within_correct'])} | {f3(r['pub_true_beats_ds'])} | {f3(r['g12_true_beats_ds'])} | {f3(r['g12_false_beats_ds'])} | {r['pub_true_beats_terse'][0]}/{r['pub_true_beats_terse'][1]} | {r['pub_false_beats_terse'][0]}/{r['pub_false_beats_terse'][1]} |")
if not a.quiet:
    print("\nPer-student teacher order (most teacher-like first; * = true teacher) for key variants")
    for lab in [l for l in RES if l.split("|")[0] in ("full", "a10", "m10", "c10", "cbin", "cbin-common", "c5-common") and l.split("|")[1] in ("pub", "none", "famctrl", "fammed")]:
        print(f"\n{lab}")
        for h in PUBD + [CTRL[f] for f in CTRL if CTRL[f] in STU]:
            print("  ", h[:8], fam[h], " ".join(t + ("*" if truth(h, t) else "") for t in RES[lab]["ranks"][h]))
    print("\nGemma-12B per-teacher detail (AUC, MW p, mean with, mean without, n) for key variants")
    for lab in [l for l in RES if l.split("|")[0] in ("full", "a10", "m10", "c10", "bq10", "a5", "a25", "m5", "m25", "cbin", "rand10") and l.split("|")[1] in ("pub", "none", "fammed", "famctrl")]:
        print(lab, {t: (round(v[0], 3), float(f"{v[1]:.2g}"), round(v[2], 3), round(v[3], 3), v[4], v[5]) for t, v in RES[lab]["g12"].items()})
# ---- mechanism check on Gemma-12B labels: is the generic shift smaller, and the teacher-specific part larger, on idiosyncratic positions?
def diag(name, setting, ref=None):
    Li, Lc = LV[name]; out = {}
    for part, L in ((("idio", Li), ("common", Lc)) if Lc is not None else (("all", Li),)):
        X = np.nanmean(X_of(L, setting, ref), axis=2); gen, spec, dp = [], [], []
        for t in ("beam", "inkling", "muse", "large"):
            tr = [X[STU.index(h), TT.index(t)] for h in GM if h[:8] in G12[t]]; fa = [X[STU.index(h), TT.index(t)] for h in GM if h[:8] not in G12[t]]
            if len(tr) < 2 or len(fa) < 2: continue
            sd = math.sqrt((np.var(tr) + np.var(fa)) / 2) or 1.0; gen.append(np.mean(fa)); spec.append(np.mean(tr) - np.mean(fa)); dp.append((np.mean(fa) - np.mean(tr)) / sd)
        ds = np.mean([X[STU.index(h), SRC.index("null_deepseek")] for h in GM]) if GM else float("nan")
        co = np.mean([X[STU.index(h), SRC.index("null_cohere")] for h in GM]) if GM else float("nan")
        if gen: out[part] = (float(np.mean(gen)), float(np.mean(spec)), float(ds), float(co), float(np.mean(dp)))
    return out
DIAG = {}
if len(GM) >= 6:
    print("\nMechanism check, Gemma-12B (weight-derived labels; teachers beam/inkling/muse/large). Shift = student minus reference, nats per word; negative = student likes the text more.")
    print("| variant | reference | positions | generic shift (non-teacher's text) | teacher-specific extra (teacher - non-teacher) | shift on null DeepSeek | shift on null Cohere | d-prime |\n|---|---|---|---|---|---|---|---|")
    for name in ["full", "a5", "a10", "a25", "m5", "m10", "m25", "c5", "c10", "c25", "cbin", "bq10", "bp10", "rand10", "mink5", "mink10", "mink25"]:
        for setting in ("pub", "famctrl"):
            ref = other.get(name[:2]) if setting == "pub" else None
            try: d = diag(name, setting, ref)
            except Exception as e: continue
            DIAG[f"{name}|{setting}"] = d
            for part, v in d.items(): print(f"| {name} | {setting} | {part} | {v[0]:+.3f} | {v[1]:+.3f} | {v[2]:+.3f} | {v[3]:+.3f} | {v[4]:.2f} |")
if a.out:
    out = {"students": STU, "teachers": TT, "variants": {lab: {"teacher_level_2bestcaps": {H[h]: dict(zip(TT, map(float, r["E2"][j]))) for j, h in enumerate(STU)},
            "teacher_level_capmean": {H[h]: dict(zip(TT, map(float, r["Em"][j]))) for j, h in enumerate(STU)},
            "metrics": {k: r[k] for k in ("pub_auc2", "pub_aucm", "pub_within", "pub_cap", "g12_mean", "g12_dprime", "g12_within_correct", "pub_true_beats_ds", "g12_true_beats_ds", "g12_false_beats_ds")}, "g12": r["g12"]} for lab, r in RES.items()}}
    out["mechanism"] = DIAG; json.dump(out, open(a.out, "w"))
if a.lik:
    r = RES[a.lik_var]; json.dump({"unmix": {H[h]: {t: float(-r["Em"][j, ti]) for ti, t in enumerate(TT)} for j, h in enumerate(STU)}, "unmix_2bestcaps": {H[h]: {t: float(-r["E2"][j, ti]) for ti, t in enumerate(TT)} for j, h in enumerate(STU)},
               "per_cap_evidence_lower_is_teacher": {H[h]: {t: dict(zip(CAPS, map(float, r["E"][j, ti]))) for ti, t in enumerate(TT)} for j, h in enumerate(STU)}}, open(a.lik, "w")); print("wrote", a.lik, a.lik_var, file=sys.stderr)
