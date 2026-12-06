#!/usr/bin/env python3
"""Matched-null evaluation of trace likelihood (isolation-legal: student + teacher/null text + unrelated public reference).
shift(h, s, c) = mean over items of [student loss - reference loss] on source s (teacher or null), capability c.
Methods (evidence, higher = more teacher-like), all per student / reference / capability:
  raw      : -(shift(T) - median shift over the six trace teachers)                (current isolation baseline, no nulls)
  z_all    : (mean_null - shift(T)) / sd_null over ALL trace nulls
  z_terse  : same over TERSE nulls only (need-rate >= 2 per 100 words)
  z_knn    : same over the 5 nulls nearest to T in (need-rate, article-rate)        (style-matched per teacher)
  res_*    : residual of T from the per-student regression of null shifts on a terseness covariate, / residual sd
             (need = "need" per 100 words, art = articles per 100 words, ref = reference model's own mean loss)
Teacher-level evidence = mean of the two best capabilities, averaged over references.
usage: mn_eval.py [--refs qwen25_7b,phi4] [--fam] [--report unseen]"""
import json, glob, os, sys, argparse, numpy as np
W = "/home/team07/work/celene/"; M = W + "data/matchednull/"
sys.path.insert(0, W + "mg")
from mn_text import one
ap = argparse.ArgumentParser(); ap.add_argument("--refs", default="qwen25_7b,phi4"); ap.add_argument("--fam", action="store_true")
ap.add_argument("--report", default=""); ap.add_argument("--quiet", action="store_true"); ap.add_argument("--tag", default="")
ap.add_argument("--drop", default=""); ap.add_argument("--nsscale", action="store_true"); ap.add_argument("--single", action="store_true"); ap.add_argument("--maxi", type=int, default=10 ** 6); ap.add_argument("--popx", action="store_true", help="population centring excludes the student's own family")
a = ap.parse_args()
CAPS = ["reasoning", "math", "IF", "agentic"]; TRACE_T = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
S = {k.split("/")[1]: dict(v, sid=k) for k, v in json.load(open(W + "students.json")).items()}
ld = lambda p: json.load(open(p)) if os.path.exists(p) else {}
# ---------- text covariates per source / cap / item
def text_cov():
    p = M + "cov_items.json"
    files = [f"/home/team07/work/full/teacher_out/{t}.jsonl" for t in TRACE_T] + sorted(glob.glob(M + "null_out/*.jsonl")) + sorted(glob.glob(M + "old_null/*.jsonl"))
    sig = [(f, os.path.getsize(f)) for f in files]
    if os.path.exists(p):
        d = json.load(open(p))
        if d.get("sig") == [list(x) for x in sig]: return d["cov"]
    cov = {}
    for f in files:
        s = os.path.basename(f)[:-6]
        for l in open(f):
            r = json.loads(l); t = r.get("reasoning") or ""
            if t.strip(): cov.setdefault(s, {}).setdefault(r["cap"], {})[str(r["i"])] = one(t)
    json.dump({"sig": sig, "cov": cov}, open(p, "w")); return cov
COV = text_cov()
def src_cov(s, c=None, k="need"):
    v = [x[k] for cc in ([c] if c else CAPS) for x in COV.get(s, {}).get(cc, {}).values()]
    return float(np.mean(v)) if v else None
NULLS = sorted(s for s in COV if s.startswith("null") and s not in a.drop.split(","))
TERSE = [s for s in NULLS if src_cov(s) >= 2.0]
# ---------- losses
REAL = {h: ld(f"{W}data/scores_reasoning/{h}.json") for h in S}
NUL = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(M + "scores/*.json") if not f.endswith(".ntok.json")}
REFS = [r for r in a.refs.split(",") if ("REF_" + r) in NUL]
RREAL = {r: ld(f"{W}data/scores_ref/{r}__trace.json") for r in REFS}
STU = [h for h in S if h in NUL and REAL.get(h)]
PER = {h: 1 + max(int(k) for c in NUL[h].get("null_deepseek", {}).values() for k in c) for h in STU if NUL[h].get("null_deepseek")}
# null students: the public reference LoRA-tuned on one null teacher's traces (even items); analysed on odd items vs its own base
NSD = {os.path.basename(f)[3:-5]: json.load(open(f)) for f in glob.glob(M + "scores_ns/NS_*.json")}
NSK = ["NS:" + k for k in sorted(NSD) if k.startswith("null_") and k not in a.drop.split(",")] if "BASE" in NSD else []
NSPOS = ["NS:" + k for k in sorted(NSD) if k in ("large", "beam", "inkling", "muse", "ergo", "nemotron")] if "BASE" in NSD else []
for k in NSK + NSPOS: S[k] = {"family": "qwen-ns", "split": "ns", "sid": k}
def items(model, s, c):
    """{item: loss} of model (student hash or reference tag) on source s, cap c"""
    if model == "nsbase" or model.startswith("NS:"):
        v = NSD["BASE" if model == "nsbase" else model[3:]].get(s, {}).get(c, {})
        return {k: x for k, x in v.items() if int(k) % 2 == 1}
    if model in REFS: d = (NUL["REF_" + model] if s.startswith("null") else RREAL[model])
    else: d = (NUL.get(model, {}) if s.startswith("null") else REAL.get(model, {}))
    v = d.get(s, {}).get(c, {})
    v = {str(k): x for k, x in v.items()} if isinstance(v, dict) else {str(i): x for i, x in enumerate(v)}
    lim = min(a.maxi, PER.get(model, 10 ** 6))        # students scored on a prompt subset: use the same prompts for teacher text
    return {k: x for k, x in v.items() if int(k) < lim} if lim < 60 else v
_fam = {}
def fam_items(h, s, c):
    """per-item median loss over the other students of the same base family (main-track reference; NOT isolation)"""
    key = (S[h]["family"], s, c)
    if key not in _fam:
        _fam[key] = {o: items(o, s, c) for o in STU if S[o]["family"] == S[h]["family"]}
    sib = {o: v for o, v in _fam[key].items() if o != h and v}
    if len(sib) < 2: return {}
    ks = set.intersection(*[set(v) for v in sib.values()])
    return {k: float(np.median([v[k] for v in sib.values()])) for k in ks}
def shift(h, r, s, c):
    A = items(h, s, c); B = fam_items(h, s, c) if r == "fam" else items(r, s, c)
    ks = [k for k in A if k in B]
    if len(ks) < 5: return None, None
    return float(np.mean([A[k] - B[k] for k in ks])), float(np.mean([B[k] for k in ks]))
_if = {}; _bow = {}
def bow():
    """log-tf of the 300 most common words over all trace items (teacher + null), per source / cap / item"""
    if _bow: return _bow
    import re, collections
    WORD = re.compile(r"[a-z']+"); docs = {}; df = collections.Counter()
    files = [f"/home/team07/work/full/teacher_out/{t}.jsonl" for t in TRACE_T] + [f for s_ in NULLS for f in glob.glob(M + f"*/{s_}.jsonl")]
    for f in files:
        s_ = os.path.basename(f)[:-6]
        for l in open(f):
            r = json.loads(l); t = (r.get("reasoning") or "")[:2500].lower()
            if t.strip():
                cnt = collections.Counter(WORD.findall(t)); docs[(s_, r["cap"], str(r["i"]))] = cnt; df.update(cnt.keys())
    vocab = [w for w, _ in df.most_common(300)]
    for k, cnt in docs.items():
        n = sum(cnt.values()) + 1.0; _bow[k] = np.array([np.log1p(100.0 * cnt.get(w, 0) / n) for w in vocab])
    return _bow
def item_fit(h, r, kind="item"):
    """item-level style regression fitted on NULL items only: (student - ref loss) ~ cap + need + art + lets + words/sentence + log length + ref loss
    (kind="bow": + 300 word frequencies, ridge). Returns mean residual per source / cap; for null sources the residual is
    LEAVE-ONE-SOURCE-OUT (the source is not in the fit), so null residuals and teacher residuals are both out-of-sample."""
    if (h, r, kind) in _if: return _if[(h, r, kind)]
    rows = []; B_ = bow() if kind == "bow" else None
    for s in TRACE_T + NULLS:
        if (s == "null_gptoss120" and S[h]["family"] == "gptoss-20b") or h == "NS:" + s: continue
        for ci, c in enumerate(CAPS):
            A = items(h, s, c); B = fam_items(h, s, c) if r == "fam" else items(r, s, c); cv = COV.get(s, {}).get(c, {})
            for k in A:
                if k in B and k in cv and (B_ is None or (s, c, k) in B_):
                    x = cv[k]; f = [float(ci == j) for j in (1, 2, 3)] + [x["need"], x["art"], x["lets"], min(x["wps"], 30.0), float(np.log(x["nw"] + 1)), B[k]]
                    rows.append((s, c, A[k] - B[k], np.concatenate([f, B_[(s, c, k)]]) if B_ is not None else np.array(f)))
    src = np.array([x[0] for x in rows]); isn = np.array([x.startswith("null") for x in src])
    if isn.sum() < 200: _if[(h, r, kind)] = {}; return {}
    X = np.array([x[3] for x in rows]); y = np.array([x[2] for x in rows])
    mu = X[isn].mean(0); sd = X[isn].std(0) + 1e-6; X = (X - mu) / sd
    alpha = 100.0 if kind == "bow" else 1.0
    def fitpred(tr, te):
        Xt = X[tr]; ym = y[tr].mean()
        w = np.linalg.solve(Xt.T @ Xt + alpha * np.eye(X.shape[1]), Xt.T @ (y[tr] - ym)); return y[te] - (X[te] @ w + ym)
    res = np.zeros(len(y)); res[~isn] = fitpred(isn, ~isn)
    for s in sorted(set(src[isn])):
        te = src == s; res[te] = fitpred(isn & ~te, te)
    m = {}
    for (s, c, _, _), e in zip(rows, res): m.setdefault((s, c), []).append(e)
    _if[(h, r, kind)] = {k: float(np.mean(v)) for k, v in m.items() if len(v) >= 5}
    return _if[(h, r, kind)]
_nsm = {}; _nssh = {}
def ns_shift(k, s, c):
    if (k, s, c) not in _nssh: _nssh[(k, s, c)] = shift(k, "nsbase", s, c)[0]
    return _nssh[(k, s, c)]
def nsmix(h, r):
    """NULL UNMIXING (isolation-legal). The student's shift profile over NULL texts is explained as a non-negative mixture of the
    profiles of null students (public reference fine-tuned on one null teacher each) + per-cap intercept + reference-loss slope.
    The fitted mixture then predicts the student's GENERIC shift on each teacher's text; evidence = -(actual - predicted) / sd of
    leave-one-null-source-out residuals. Returns {(teacher, cap): z}."""
    if (h, r) in _nsm: return _nsm[(h, r)]
    from scipy.optimize import nnls
    out = {}; _nsm[(h, r)] = out
    if len(NSK) < 3 or h.startswith("NS:"): return out
    rows = []
    for s in TRACE_T + NULLS:
        if s == "null_gptoss120" and S[h]["family"] == "gptoss-20b": continue
        for ci, c in enumerate(CAPS):
            v, b = shift(h, r, s, c)
            if v is None: continue
            col = [ns_shift(k, s, c) if k != "NS:" + s else None for k in NSK]
            ok = [x for x in col if x is not None]
            if len(ok) < max(2, len(NSK) - 2): continue
            col = [x if x is not None else float(np.median(ok)) for x in col]
            rows.append((s, c, v, [float(ci == j) for j in range(4)] + [b], col))
    if not rows: return out
    y = np.array([x[2] for x in rows]); U = np.array([x[3] for x in rows]); N = np.array([x[4] for x in rows])
    X = np.concatenate([N, U, -U], 1)            # null-student columns constrained >= 0; nuisance columns free (+/- copies)
    src = np.array([x[0] for x in rows]); isn = np.array([x.startswith("null") for x in src])
    if isn.sum() < 20: return out
    def fp(tr, te):
        w, _ = nnls(X[tr], y[tr]); return y[te] - X[te] @ w
    res = np.zeros(len(y)); res[~isn] = fp(isn, ~isn)
    for s_ in sorted(set(src[isn])):
        te = src == s_; res[te] = fp(isn & ~te, te)
    for ci, c in enumerate(CAPS):
        cm_ = np.array([x[1] == c for x in rows]); nr = res[isn & cm_]
        if len(nr) < 4: continue
        sd = float(np.std(nr, ddof=1)) + 1e-9; mu = float(np.mean(nr))
        for (s_, c_, _, _, _), e in zip(rows, res):
            if c_ == c and s_ in TRACE_T: out[(s_, c)] = float((mu - e) / sd)
        out[("_minnull", c)] = float(np.min(nr))
        for (s_, c_, _, _, _), e in zip(rows, res):
            if c_ == c and s_ in TRACE_T: out[("_res", s_, c)] = float(e)
    return out
def evidence(h, r, c):
    sh, rl = {}, {}
    for s in TRACE_T + NULLS:
        if s == "null_gptoss120" and S[h]["family"] == "gptoss-20b": continue      # same lab/family as the student base: not a clean null
        if h == "NS:" + s: continue                                                 # a null student's own training source
        v, b = shift(h, r, s, c)
        if v is not None: sh[s] = v; rl[s] = b
    nl = [s for s in sh if s.startswith("null")]; ts = [s for s in sh if s in TRACE_T]; te = [s for s in nl if s in TERSE]
    if len(nl) < 4 or not ts: return None
    out = {"shift": sh}
    med = float(np.median([sh[t] for t in ts])); out["raw"] = {t: -(sh[t] - med) for t in ts}
    z = lambda t, grp: (np.mean([sh[s] for s in grp]) - sh[t]) / (np.std([sh[s] for s in grp], ddof=1) + 1e-9)
    out["z_all"] = {t: float(z(t, nl)) for t in ts}
    if len(te) >= 3: out["z_terse"] = {t: float(z(t, te)) for t in ts}
    X = {s: (src_cov(s, c, "need"), src_cov(s, c, "art")) for s in sh}
    mu = np.mean([X[s] for s in nl], 0); sd = np.std([X[s] for s in nl], 0) + 1e-9
    d = lambda p, q: float(np.sum(((np.array(X[p]) - np.array(X[q])) / sd) ** 2))
    out["z_knn"] = {t: float(z(t, sorted(nl, key=lambda s: d(t, s))[:5])) for t in ts}
    for kind in ("item", "bow"):
        mi = item_fit(h, r, kind); nm = [mi[(s, c)] for s in nl if (s, c) in mi]
        if len(nm) >= 4:
            out["res_" + kind] = {t: float((np.mean(nm) - mi[(t, c)]) / (np.std(nm, ddof=1) + 1e-9)) for t in ts if (t, c) in mi}
            out["beats_" + kind] = {t: bool(mi[(t, c)] < min(nm)) for t in ts if (t, c) in mi}
    if NSK and r != "nsbase":
        nm_ = nsmix(h, r)
        if any(k[0] in TRACE_T and k[1] == c for k in nm_ if len(k) == 2):
            out["nsmix"] = {t: nm_[(t, c)] for t in ts if (t, c) in nm_}
            out["beats_nsmix"] = {t: bool(nm_[("_res", t, c)] < nm_[("_minnull", c)]) for t in ts if ("_res", t, c) in nm_}
    out["beats_terse"] = {t: bool(sh[t] < min(sh[s] for s in te)) for t in ts} if te else {}
    out["beats_all"] = {t: bool(sh[t] < min(sh[s] for s in nl)) for t in ts}
    out["beats_knn"] = {t: bool(sh[t] < min(sh[s] for s in sorted(nl, key=lambda s: d(t, s))[:5])) for t in ts}
    out["beats_ds"] = {t: bool(sh[t] < sh["null_deepseek"]) for t in ts} if "null_deepseek" in sh else {}
    for name, f in [("need", lambda s: [X[s][0]]), ("art", lambda s: [X[s][1]]), ("ref", lambda s: [rl[s]]),
                    ("needart", lambda s: list(X[s])), ("needref", lambda s: [X[s][0], rl[s]])]:
        A_ = np.array([[1.0] + f(s) for s in nl]); y = np.array([sh[s] for s in nl])
        if len(nl) < A_.shape[1] + 3: continue
        w = np.linalg.lstsq(A_, y, rcond=None)[0]; res = y - A_ @ w
        sdr = float(np.sqrt(np.sum(res ** 2) / (len(nl) - A_.shape[1]))) + 1e-9
        out["res_" + name] = {t: float(-(sh[t] - np.array([1.0] + f(t)) @ w) / sdr) for t in ts}
        out.setdefault("fit", {})[name] = {"w": [float(x) for x in w], "sd": sdr, "r2": float(1 - np.sum(res ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))}
    return out
METHODS = ["raw", "z_all", "z_terse", "z_knn", "res_need", "res_art", "res_ref", "res_needart", "res_needref", "res_item", "res_bow"]
METHODS += ["pop_" + m for m in ["raw", "z_all", "z_knn", "res_needref", "res_item", "res_bow"]]
METHODS += ["ns_" + m for m in ["raw", "z_all", "z_knn", "res_needref", "res_item", "res_bow"]]
METHODS += ["nsmix"]
COMBOS = {"combo_iso": ["res_bow", "ns_res_item", "nsmix"], "combo_iso2": ["res_bow", "ns_res_item"], "combo_pop": ["pop_res_bow", "pop_res_item", "pop_res_needref"]}
POPM = ["raw", "z_all", "z_knn", "res_needref", "res_item", "res_bow"]
EVNS = None; _ev = {}
def run(refs):
    for h in STU:
        for r in refs:
            for c in CAPS:
                if (h, r, c) not in _ev: _ev[(h, r, c)] = evidence(h, r, c)
    EV = {h: {r: {c: _ev[(h, r, c)] for c in CAPS} for r in refs} for h in STU}
    # population-centred variants (NOT isolation: uses the other students). The null-normalised evidence of teacher T is compared
    # with the same quantity in all OTHER scored students (any family): removes the per-teacher offset every student shares.
    for m in POPM:
        for r in refs:
            for c in CAPS:
                for t in TRACE_T:
                    vals = {h: EV[h][r][c][m][t] for h in STU if EV[h][r][c] and t in EV[h][r][c].get(m, {})}
                    for h, v in vals.items():
                        o = np.array([x for k, x in vals.items() if k != h and not (a.popx and S[k]["family"] == S[h]["family"])])
                        if len(o) < 5: continue
                        med = np.median(o); mad = 1.4826 * np.median(np.abs(o - med)) + 1e-6
                        EV[h][r][c].setdefault("pop_" + m, {})[t] = float((v - med) / mad)
    # null-student centring (ISOLATION-LEGAL): same idea, but the population is the public reference fine-tuned on null teachers
    global EVNS
    if NSK and EVNS is None: EVNS = {k: {c: evidence(k, "nsbase", c) for c in CAPS} for k in NSK + NSPOS}
    if NSK:
        for m in POPM:
            for c in CAPS:
                for t in TRACE_T:
                    o = np.array([EVNS[k][c][m][t] for k in NSK if EVNS[k][c] and t in EVNS[k][c].get(m, {})])
                    if len(o) < 3: continue
                    med = np.median(o); sc = max(1.4826 * np.median(np.abs(o - med)), 0.5 * np.std(o), 1e-6) if a.nsscale else 1.0
                    for h in STU:
                        for r in refs:
                            if EV[h][r][c] and t in EV[h][r][c].get(m, {}): EV[h][r][c].setdefault("ns_" + m, {})[t] = float((EV[h][r][c][m][t] - med) / sc)
    TL = {m: {} for m in METHODS}       # teacher-level: mean of two best caps, mean over refs
    for h in STU:
        for m in METHODS:
            row = {}
            for t in TRACE_T:
                per_ref = []
                for r in refs:
                    vs = sorted([EV[h][r][c][m][t] for c in CAPS if EV[h][r][c] and m in EV[h][r][c] and t in EV[h][r][c][m]], reverse=True)
                    if vs: per_ref.append(float(np.mean(vs[:2])))
                if per_ref: row[t] = float(np.mean(per_ref))
            if row: TL[m][h] = row
    # combos: mean of row-normalised scores (each divided by its RMS over teachers)
    for name, ms in COMBOS.items():
        TL[name] = {}
        for h in STU:
            parts = []
            for m in ms:
                row = TL[m].get(h)
                if row and len(row) == len(TRACE_T): rms = float(np.sqrt(np.mean([v * v for v in row.values()]))) + 1e-9; parts.append({t: v / rms for t, v in row.items()})
            if len(parts) == len(ms): TL[name][h] = {t: float(np.mean([p_[t] for p_ in parts])) for t in TRACE_T}
    return EV, TL
def truth(h, t): return any(S[h]["token_truth"][c].get(t) for c in CAPS)
def auc(rows):
    pos = [x for x, y in rows if y]; neg = [x for x, y in rows if not y]
    if not pos or not neg: return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
PUBD = [h for h in STU if S[h].get("token_truth") and any(truth(h, t) for t in TRACE_T + ["maverick", "large3"])]
CTRL = [h for h in STU if S[h].get("token_truth") and h not in PUBD]
def summarize(refs, label):
    EV, TL = run(refs); res = {"label": label, "refs": refs, "n_public_distilled": len(PUBD), "methods": {}}
    print(f"\n=== {label}: refs {refs}; public distilled {[h[:8] for h in PUBD]}; controls {[h[:8] for h in CTRL]}; nulls {len(NULLS)} (terse {len(TERSE)})")
    print("%-12s pooledAUC withinAUC  d0f25bd6 ranking (truth muse, large)" % "method")
    for m in METHODS + list(COMBOS):
        rows = [(TL[m][h][t], truth(h, t)) for h in PUBD if h in TL[m] for t in TL[m][h]]
        w = [auc([(TL[m][h][t], truth(h, t)) for t in TL[m][h]]) for h in PUBD if h in TL[m]]; w = [x for x in w if x == x]
        d0 = next((h for h in PUBD if h.startswith("d0f25bd6")), None)
        rk = " ".join(f"{t}{'*' if truth(d0, t) else ''}:{v:+.1f}" for t, v in sorted(TL[m].get(d0, {}).items(), key=lambda kv: -kv[1])) if d0 else ""
        res["methods"][m] = {"pooled_auc": auc(rows), "within_auc": float(np.mean(w)) if w else None, "n_rows": len(rows)}
        print("%-12s  %.3f     %.3f    %s" % (m, auc(rows), np.mean(w) if w else float("nan"), rk))
    # true (student, cap, teacher) cells: does the true teacher beat the nulls?
    cells = [(h, c, t) for h in PUBD for c in CAPS for t in TRACE_T if S[h]["token_truth"][c].get(t)]
    for k in ["beats_ds", "beats_terse", "beats_knn", "beats_all", "beats_item", "beats_bow", "beats_nsmix"]:
        for r in refs:
            v = [EV[h][r][c][k][t] for h, c, t in cells if EV[h][r][c] and t in EV[h][r][c].get(k, {})]
            fcell = [(h, c, t) for h in PUBD for c in CAPS for t in TRACE_T if not truth(h, t)]
            fv = [EV[h][r][c][k][t] for h, c, t in fcell if EV[h][r][c] and t in EV[h][r][c].get(k, {})]
            res.setdefault("cells", {})[f"{k}|{r}"] = [int(sum(v)), len(v), int(sum(fv)), len(fv)]
            print(f"  true-teacher cells with {k:11s} ref {r:10s}: {sum(v)}/{len(v)}    (never-teacher cells: {sum(fv)}/{len(fv)})")
    # teacher-level pairs: true teacher beats every terse null in its true cap(s), both refs
    for h in CTRL:
        print("  control", h[:8], S[h]["family"], " ".join(f"{m}:max {max(TL[m][h].values()):+.1f}" for m in ["z_all", "z_terse", "z_knn", "res_need", "res_needart", "res_item", "res_bow"] if h in TL[m]))
    return EV, TL, res
if __name__ == "__main__":
    print("nulls:", " ".join(f"{s[5:]}({src_cov(s):.1f}/{src_cov(s, None, 'art'):.1f}{'T' if s in TERSE else ''})" for s in NULLS), " [need/100w / articles/100w; T = terse]")
    print("teachers:", " ".join(f"{s}({src_cov(s):.1f}/{src_cov(s, None, 'art'):.1f})" for s in TRACE_T))
    print("scored students:", len(STU), "refs:", REFS)
    out = {}
    EV, TL, res = summarize(REFS, "ISOLATION (public references)"); out["iso"] = res
    for r in (REFS if a.single else []):
        _, _, rr = summarize([r], f"isolation, single reference {r}"); out["iso_" + r] = rr
    if a.fam:
        EVf, TLf, resf = summarize(["fam"], "MAIN TRACK (family-median reference; not isolation)"); out["fam"] = resf
        json.dump({m: {S[h]["sid"]: v for h, v in TLf[m].items()} for m in METHODS}, open(M + f"lik_fam{a.tag}.json", "w"))
    json.dump(out, open(M + f"eval_public{a.tag}.json", "w"), indent=1)
    json.dump({m: {S[h]["sid"]: v for h, v in TL[m].items()} for m in METHODS + list(COMBOS)}, open(M + f"lik_iso{a.tag}.json", "w"))
    json.dump({h: {r: {c: (EV[h][r][c] or {}).get("shift") for c in CAPS} for r in REFS} for h in STU}, open(M + f"shifts{a.tag}.json", "w"))
    if NSK and EVNS:
        print("\n=== null students (Qwen2.5-7B LoRA on one null's traces; shift vs its own base, odd items):", [k[3:] for k in NSK])
        for m in ["raw", "z_all", "z_knn", "res_item", "res_bow"]:
            print("   per-teacher offset %-9s (median over null students of best-2-caps evidence): " % m + " ".join(
                f"{t}:{np.median([np.mean(sorted([EVNS[k][c][m][t] for c in CAPS if EVNS[k][c] and t in EVNS[k][c].get(m, {})], reverse=True)[:2]) for k in NSK]):+.2f}" for t in TRACE_T))
        for k in NSPOS:
            for m in ["raw", "z_knn", "res_item"]:
                row = {t: float(np.mean(sorted([EVNS[k][c][m][t] for c in CAPS if EVNS[k][c] and t in EVNS[k][c].get(m, {})], reverse=True)[:2])) for t in TRACE_T}
                print("   positive control", k, m, " ".join(f"{t}{'*' if t == k[3:] else ''}:{v:+.1f}" for t, v in sorted(row.items(), key=lambda kv: -kv[1])))
    if a.report:
        hs = [h for h in STU if any(h.startswith(x) for x in a.report.split(","))] if a.report != "all" else STU
        print("\n=== per-student detail (teacher-level evidence, mean of 2 best caps, mean over refs; '!' = beats every style-matched null in >=1 cap under every ref)")
        for h in hs:
            def bt(t, k): return all(any(EV[h][r][c] and EV[h][r][c].get(k, {}).get(t) for c in CAPS) for r in REFS)
            print(h[:8], S[h]["family"], S[h]["split"])
            for m in ["raw", "z_terse", "res_bow", "ns_res_item", "nsmix", "combo_iso", "pop_res_item", "pop_res_bow", "combo_pop"]:
                if h in TL[m]: print("    %-12s %s" % (m, " ".join(f"{t}{'*' if S[h].get('token_truth') and truth(h, t) else ''}{'!' if bt(t, 'beats_knn') else ''}:{v:+.1f}" for t, v in sorted(TL[m][h].items(), key=lambda kv: -kv[1]))))
