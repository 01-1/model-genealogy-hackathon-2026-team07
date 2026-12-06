"""ITEM-LEVEL STYLE ADJUSTMENT. For each student: d_i = student loss - reference loss per trace item; fit d_i ~ f(style_i) on
control items (null teachers only, or nulls + all OTHER real teachers), score each real teacher by the mean residual of its items:
"does the student like this teacher's traces more than their style predicts?"
usage: idio_style.py --mode dump|matched [--out path]
 dump    = all item losses from my per-token dumps (120 prompts/source, 3 trace nulls)
 matched = teachers from data/scores_reasoning (240 prompts), nulls from data/matchednull/scores (15 nulls), refs with both"""
import json, glob, os, re, sys, math, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="dump"); ap.add_argument("--out"); ap.add_argument("--gbm", action="store_true"); ap.add_argument("--quiet", action="store_true"); ap.add_argument("--items"); ap.add_argument("--field", default="contrast")
a = ap.parse_args()
W = os.path.expanduser("~/work"); C = W + "/celene"; D = C + "/data/idio/dump/"; MN = C + "/data/matchednull/"
S = json.load(open(C + "/students.json")); H = {k.split("/")[1]: k for k in S}
CAPS = ["reasoning", "math", "IF", "agentic"]; TT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
CTRL = {"gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "gemma4-L": "f1321ca9de0140ae86ae18a27c821e39", "apertus-8b": "de732cc1b66d4e2388c9749966b3ca4f"}
GA = "9870ba1a 038c3edb a39835e0 c6777ca8 536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 378bfb1c".split()
GB = "3ebcc2a7 5ca812ab c65c6abf b38a459a 7bb2dbb1 fcc75b6a db5bb7db e1242b3c fa705e29 d0f25bd6".split()
G12 = {"beam": GA, "inkling": GA, "muse": GB, "large": GB}
TERSE = ["null_deepseek", "null_qwen38f", "null_hy4f", "null_hy4", "null_minimax4", "null_minimax31f", "null_step5"]
# ---------------- texts
TX = {}
for f in [W + f"/full/teacher_out/{t}.jsonl" for t in TT] + sorted(glob.glob(C + "/data/null_teacher_out/null_*.jsonl")) + sorted(glob.glob(MN + "null_out/null_*.jsonl")):
    t = os.path.basename(f)[:-6]
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        x = r.get("reasoning") or ""
        if x.strip(): TX[(t, r["cap"], int(r["i"]))] = x
# ---------------- item losses
def items_dump(tag):
    out = {}
    for f in glob.glob(f"{D}{tag}__trace__p*.npz"):
        z = np.load(f); meta = json.loads(str(z["meta"])); loss = z["loss"].astype(np.float64); o = 0
        for t, c, i, n in meta: out[(t, c, int(i))] = float(loss[o:o + n].mean()); o += n
    return out
def items_json(path, keep=None):
    out = {}
    if not os.path.exists(path): return out
    for t, cd in json.load(open(path)).items():
        if keep is not None and t not in keep: continue
        for c, v in cd.items():
            if isinstance(v, dict): out.update({(t, c, int(i)): float(x) for i, x in v.items() if x is not None})
    return out
MODELS = {}
if a.mode == "items":
    for tag, d in json.load(open(a.items)).items():
        o = {}
        for k, v in d.items():
            t, c, i = k.split("|"); x = v[0] if a.field == "full" else (v[1] if a.field == "uniq" else (v[2] if a.field == "rest" else (None if v[1] is None or v[2] is None else v[1] - v[2])))
            if x is not None: o[(t, c, int(i))] = x
        MODELS[tag] = o
elif a.mode == "dump":
    for f in glob.glob(D + "*__trace__p0.npz"):
        tag = os.path.basename(f).split("__")[0]; MODELS[tag] = items_dump(tag)
else:
    for f in glob.glob(MN + "scores/*.json"):
        tag = os.path.basename(f)[:-5]
        if tag.endswith(".ntok"): continue
        nl = items_json(f); nl = {k: v for k, v in nl.items() if k[0] != "null_sonnet55"}
        tr = items_json(f"{C}/data/scores_ref/{tag[4:]}__trace.json", TT) if tag.startswith("REF_") else items_json(f"{C}/data/scores_reasoning/{tag}.json", TT)
        if nl and tr: MODELS[tag] = {**tr, **nl}
REFS = sorted(t for t in MODELS if t.startswith("REF_")); STU = sorted(t for t in MODELS if not t.startswith("REF_") and t in H)
fam = {h: S[H[h]]["family"] for h in STU}
keys = sorted(set.intersection(*[set(MODELS[t]) for t in REFS]) & set(TX) & set.union(*[set(MODELS[t]) for t in STU])) if STU else []   # per-student item sets: a student uses every item it and the references have
SRCS = sorted({k[0] for k in keys}); NN = [s for s in SRCS if s.startswith("null_")]
print(f"mode {a.mode}: refs {REFS}, students {len(STU)}, items {len(keys)}, nulls {NN}", file=sys.stderr)
print("items per student:", {h[:8]: int(sum(k in MODELS[h] for k in keys)) for h in STU}, file=sys.stderr)
if not STU or not keys: sys.exit("no data")
src = np.array([k[0] for k in keys]); cap = np.array([CAPS.index(k[1]) for k in keys]); isnull = np.array([s.startswith("null_") for s in src])
L = {t: np.array([MODELS[t].get(k, np.nan) for k in keys]) for t in REFS + STU}
# ---------------- style covariates (student-independent)
def feats(x):
    fw = len(x.split()); y = x[:2400]; w = [t.strip(".,:;!?\"'()*`") for t in y.lower().split()]; n = max(1, len(w)); ny = max(1, len(y))
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", y) if s.strip()]; sl = [len(s.split()) for s in sents] or [0]
    rate = lambda pat: sum(1 for t in w if re.fullmatch(pat, t)) / n
    return [math.log(fw + 1), math.log(n), float(np.mean(sl)), float(np.median(sl)), float(np.mean([l <= 4 for l in sl])), float(np.mean([l <= 8 for l in sl])),
            rate(r"need|needs"), rate(r"let's|lets"), rate(r"maybe|probably|perhaps|likely"), rate(r"ok|okay|fine"), rate(r"final|answer"),
            rate(r"the|a|an"), rate(r"i|i'll|i'm|i've|my"), rate(r"we|we'll|our"), rate(r"should|must|ensure"), rate(r"is|are|was|be|been"), rate(r"to|of|in|for|that|this"),
            sum(c.isdigit() for c in y) / ny, sum(c in "=+*/<>^" for c in y) / ny, y.count("\n") / ny * 100, len(set(w)) / n, float(np.mean([len(t) for t in w])) if w else 0.0,
            sum(c.isupper() for c in y) / ny, y.count("**") / n, sum(1 for s in sents if s.lstrip()[:1] in "-*" or re.match(r"\d+[.)]", s.lstrip())) / max(1, len(sents)), y.count("?") / n, y.count(",") / n]
F = np.array([feats(TX[k]) for k in keys]); capoh = np.eye(4)[cap]
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=5, max_features=40000, lowercase=True, token_pattern=r"\S+").fit_transform([TX[k][:2400] for k in keys])
    SV = TruncatedSVD(15, random_state=0).fit_transform(tf)
except Exception as e:
    print("no sklearn tf-idf:", repr(e)[:100], file=sys.stderr); SV = np.zeros((len(keys), 0))
REFL = np.stack([L[r] for r in REFS], 1)
XSETS = {"style": np.hstack([F, capoh]), "style+tfidf": np.hstack([F, capoh, SV]), "style+tfidf+refloss": np.hstack([F, capoh, SV, REFL])}
def ridge_fit_predict(Xtr, ytr, Xte, alpha=10.0):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-9] = 1.0; A = (Xtr - mu) / sd; B = (Xte - mu) / sd; ym = ytr.mean()
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ym)); return B @ beta + ym
def gbm_fit_predict(Xtr, ytr, Xte):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.06, min_samples_leaf=10).fit(Xtr, ytr).predict(Xte)
def residuals(d, X, fitset, model):
    """fitset 'nulls': fit on null items (leave-one-null-out for null items); 'loto': nulls + other real teachers (leave-one-source-out)."""
    fp = gbm_fit_predict if model == "gbm" else ridge_fit_predict; r = np.full(len(d), np.nan); ok = ~np.isnan(d)
    if fitset == "nulls":
        tr = isnull & ok; te = ~isnull & ok; r[te] = d[te] - fp(X[tr], d[tr], X[te])
        for n in NN:
            te = (src == n) & ok; tr2 = isnull & ok & (src != n)
            if tr2.sum() >= 40 and te.sum(): r[te] = d[te] - fp(X[tr2], d[tr2], X[te])
    else:
        for s in SRCS:
            te = (src == s) & ok; tr = (src != s) & ok
            if te.sum(): r[te] = d[te] - fp(X[tr], d[tr], X[te])
    return r
def table(r):
    """mean residual per source per cap -> [nsrc, 4]"""
    out = np.full((len(SRCS), 4), np.nan)
    for si, s in enumerate(SRCS):
        for c in range(4):
            m = (src == s) & (cap == c)
            if m.sum() >= 5: out[si, c] = np.nanmean(r[m])
    return out
def truth(h, t):
    tt = S[H[h]].get("token_truth"); return any(tt[c].get(t) for c in CAPS)
def auc(pos, neg):
    pos = [p for p in pos if p == p]; neg = [n for n in neg if n == n]
    return sum((p < n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)) if pos and neg else float("nan")
PUBD0 = PUBD = [h for h in STU if S[H[h]].get("token_truth") and any(truth(h, t) for t in TT)]
PUBALL0 = PUBALL = [h for h in STU if S[H[h]].get("token_truth")]
GM0 = GM = [h for h in STU if h[:8] in GA or h[:8] in GB]
ti = [SRCS.index(t) for t in TT]; ni = [SRCS.index(n) for n in NN]; dsi = SRCS.index("null_deepseek") if "null_deepseek" in SRCS else None
tersei = [SRCS.index(n) for n in NN if n in TERSE]
def evaluate(TAB):
    """TAB[h] = [nsrc,4] mean residual. Evidence = teacher minus mean over nulls (per cap), cap mean."""
    Em, Xm = {}, {}
    for h, T in TAB.items():
        Xm[h] = np.nanmean(T, axis=1); Em[h] = np.nanmean(T[ti] - np.nanmean(T[ni], axis=0, keepdims=True), axis=1)
    r = {}; PUBD = [h for h in PUBD0 if h in Em]; GM = [h for h in GM0 if h in Em]; PUBALL = [h for h in PUBALL0 if h in Em]
    pos = [Em[h][k] for h in PUBD for k, t in enumerate(TT) if truth(h, t)]; neg = [Em[h][k] for h in PUBD for k, t in enumerate(TT) if not truth(h, t)]
    r["pub_auc"] = auc(pos, neg)
    ws = [auc([Em[h][k] for k, t in enumerate(TT) if truth(h, t)], [Em[h][k] for k, t in enumerate(TT) if not truth(h, t)]) for h in PUBD]
    r["pub_within"] = float(np.nanmean(ws)) if ws else float("nan")
    g = {}; dps = []
    for t, hs in G12.items():
        k = TT.index(t); p = [Em[h][k] for h in GM if h[:8] in hs]; n = [Em[h][k] for h in GM if h[:8] not in hs]; g[t] = auc(p, n)
        if len(p) > 1 and len(n) > 1: dps.append((np.mean(n) - np.mean(p)) / (math.sqrt((np.var(p) + np.var(n)) / 2) or 1.0))
    r["g12"] = g; r["dprime"] = float(np.mean(dps)) if dps else float("nan")
    own = []
    for h in GM:
        mine = [TT.index(t) for t in G12 if h[:8] in G12[t]]; notm = [TT.index(t) for t in G12 if h[:8] not in G12[t]]; own.append(np.mean(Em[h][notm]) > np.mean(Em[h][mine]))
    r["own"] = (int(sum(own)), len(own))
    def beats(hs, which, idx):
        w = []
        for h in hs:
            for k, t in enumerate(TT):
                lab = truth(h, t) if S[H[h]].get("token_truth") else (h[:8] in G12[t] if t in G12 else None)
                if lab is None or lab != which: continue
                w += [Xm[h][ti[k]] < Xm[h][j] for j in idx]
        return (int(sum(w)), len(w))
    if dsi is not None:
        r["true_ds_pub"] = beats(PUBD, True, [dsi]); r["true_ds_g12"] = beats([h for h in GM if h not in PUBD], True, [dsi]); r["false_ds_g12"] = beats([h for h in GM if h not in PUBD], False, [dsi])
    r["true_terse"] = beats(PUBD + [h for h in GM if h not in PUBD], True, tersei); r["false_terse"] = beats(PUBD + [h for h in GM if h not in PUBD], False, tersei)
    r["order"] = {h: " ".join(TT[k] + ("*" if (S[H[h]].get("token_truth") and truth(h, TT[k])) else "") for k in np.argsort(Em[h])) for h in PUBALL}
    r["Em"] = {H[h]: dict(zip(TT, map(float, Em[h]))) for h in Em}
    # calibrated z: teacher mean residual against the spread of the (cross-fitted) null teachers' mean residuals
    Z = {h: (Xm[h][ti] - np.nanmean(Xm[h][ni])) / (np.nanstd(Xm[h][ni]) or 1.0) for h in TAB}
    r["Z"] = {H[h]: dict(zip(TT, map(float, Z[h]))) for h in Z}
    r["Ecap"] = {H[h]: {t: dict(zip(CAPS, map(float, (TAB[h][ti[k]] - np.nanmean(TAB[h][ni], axis=0))))) for k, t in enumerate(TT)} for h in TAB}
    lab = lambda h, t: truth(h, t) if S[H[h]].get("token_truth") else (h[:8] in G12[t] if t in G12 else None)
    hs = PUBD + [h for h in GM if h not in PUBD]
    zt = [Z[h][k] for h in hs for k, t in enumerate(TT) if lab(h, t) is True]; zf = [Z[h][k] for h in hs for k, t in enumerate(TT) if lab(h, t) is False]
    r["z_true"] = (int(sum(z < -2 for z in zt)), len(zt)); r["z_false"] = (int(sum(z < -2 for z in zf)), len(zf))
    ctl = [h for h in TAB if S[H[h]].get("token_truth") and not any(truth(h, t) for t in TT + ["maverick", "large3"])]
    zc = [Z[h][k] for h in ctl for k in range(len(TT))]; r["z_ctrl"] = (int(sum(z < -2 for z in zc)), len(zc))
    return r
def dset(setting):
    out = {}
    for h in STU:
        if setting == "none": out[h] = L[h]
        elif setting == "pub": out[h] = L[h] - REFL.mean(1)
        else:
            sib = [x for x in STU if fam[x] == fam[h]]
            if len(sib) >= 5: out[h] = L[h] - np.nanmedian(np.stack([L[x] for x in sib]), axis=0)
    return out
RES = {}
frac = lambda x: f"{x[0]}/{x[1]}" if x and x[1] else "-"
print(f"\nmode {a.mode}; public distilled {[h[:8] for h in PUBD]}; gemma-12B labelled {len(GM)}; nulls {len(NN)} ({len(tersei)} terse); items/teacher {int((src == 'beam').sum())}\n")
print("| adjustment | reference | public AUC | public within | G12 AUC beam | inkling | muse | large | G12 d' | own pair first | true>DeepSeek public | true>DeepSeek G12 | false>DeepSeek G12 | true>terse nulls | false>terse nulls | z<-2: true | false | controls |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for setting in ("pub", "none", "fam"):
    ds = dset(setting)
    if not ds: continue
    variants = [("none (mean shift)", None, None, None)]
    for xs in XSETS:
        if setting == "pub" and xs.endswith("refloss") is False or True:
            variants += [(f"ridge {xs}, fit on nulls", xs, "nulls", "ridge"), (f"ridge {xs}, leave-one-teacher-out", xs, "loto", "ridge")]
    if a.gbm: variants = [("none (mean shift)", None, None, None), ("gbm style+tfidf, fit on nulls", "style+tfidf", "nulls", "gbm"), ("gbm style+tfidf, leave-one-teacher-out", "style+tfidf", "loto", "gbm")]
    if a.gbm and setting != "pub": continue
    for lab, xs, fitset, model in variants:
        TAB = {}
        for h, d in ds.items():
            r = d - np.nanmean(d[isnull]) if xs is None else residuals(d, XSETS[xs], fitset, model); TAB[h] = table(r)
        e = evaluate(TAB); RES[f"{lab}|{setting}"] = e; g = e["g12"]; f3 = lambda x: " nan" if x != x else f"{x:.2f}"
        print(f"| {lab} | {setting} | {f3(e['pub_auc'])} | {f3(e['pub_within'])} | " + " | ".join(f3(g[t]) for t in G12) + f" | {f3(e['dprime'])} | {frac(e['own'])} | {frac(e.get('true_ds_pub'))} | {frac(e.get('true_ds_g12'))} | {frac(e.get('false_ds_g12'))} | {frac(e['true_terse'])} | {frac(e['false_terse'])} | {frac(e['z_true'])} | {frac(e['z_false'])} | {frac(e['z_ctrl'])} |")
if not a.quiet:
    print("\nPer-student teacher order (most teacher-like first; * = true teacher)")
    for lab, e in RES.items():
        if lab.split("|")[1] in ("pub",) and ("mean shift" in lab or "style+tfidf," in lab):
            print(lab); [print("   ", h[:8], fam[h], o, "| z:", " ".join(f"{t}{e['Z'][H[h]][t]:+.1f}" for t in TT)) for h, o in e["order"].items()]
if a.out: json.dump({lab: {k: v for k, v in e.items()} for lab, e in RES.items()}, open(a.out, "w"))
if a.mode == "matched" and not a.gbm:
    for lab, name in (("ridge style+tfidf, fit on nulls|pub", "style_nulls"), ("ridge style+tfidf, leave-one-teacher-out|pub", "style_loto"), ("ridge style, fit on nulls|pub", "style0_nulls"), ("none (mean shift)|pub", "style_raw")):
        json.dump({"unmix": {sid: {t: -v for t, v in row.items()} for sid, row in RES[lab]["Em"].items()}, "z": RES[lab]["Z"], "per_cap_evidence_lower_is_teacher": RES[lab]["Ecap"]}, open(f"{C}/data/idio/iso_lik_{name}.json", "w"))
