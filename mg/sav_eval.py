"""Evaluate relearning savings. usage: sav_eval.py [--step 200] ; reads data/savings/*.json(.partial), writes scores.json"""
import json, glob, os, sys, argparse
import numpy as np
from scipy.stats import mannwhitneyu
ap = argparse.ArgumentParser(); ap.add_argument("--step", default=""); ap.add_argument("--quiet", action="store_true"); a = ap.parse_args()
W = os.path.expanduser("~/work/celene/"); D = W + "data/savings/"; S = json.load(open(W + "students.json"))
TEACH = ["large", "beam", "inkling", "muse", "ergo", "nemotron", "maverick", "large3"]
NULLS = ["null_deepseek", "null_cohere", "null_gemini37", "null_haiku", "null_gpt41mini", "null_nova2"]
SRC = TEACH + NULLS; TRACE = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]; CAPS = ["reasoning", "math", "IF", "agentic"]
CTRL = {"gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "apertus-8b": "de732cc1b66d4e2388c9749966b3ca4f"}
A_ = "9870ba1a 038c3edb a39835e0 c6777ca8 536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 378bfb1c".split()
B_ = "3ebcc2a7 5ca812ab c65c6abf b38a459a 7bb2dbb1 fcc75b6a db5bb7db e1242b3c fa705e29 d0f25bd6".split()
ERGO = "536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 fcc75b6a db5bb7db e1242b3c fa705e29".split()
MAV = "378bfb1c d0f25bd6 9870ba1a 3ebcc2a7 5ca812ab 038c3edb a39835e0 c65c6abf b38a459a".split()
def wlabel(h):   # weight-derived labels, Gemma-12B
    h = h[:8]
    if h not in A_ + B_: return None
    return {"beam": h in A_, "inkling": h in A_, "muse": h in B_, "large": h in B_, "ergo": h in ERGO, "maverick": h in MAV, "nemotron": False, "large3": False}
def fam(tag): return "REF" if tag.startswith("REF") else S["henryac/" + tag]["family"]
def key(tag):    # public key: teacher -> any cap > 0 ; and per cap
    if tag.startswith("REF"): return None, None
    tt = S["henryac/" + tag].get("token_truth")
    if not tt: return None, None
    return {t: any(tt[c].get(t, 0) > 0 for c in tt) for t in TEACH}, {c: {t: tt[c].get(t, 0) > 0 for t in TEACH} for c in tt}
R = {}
for f in sorted(glob.glob(D + "*.json") + glob.glob(D + "*.json.partial")):
    tag = os.path.basename(f).split(".")[0]
    if tag in ("scores",) or tag.startswith("B_"): continue
    try: R[tag] = json.load(open(f))
    except Exception as e: print("skip", f, e)
def cell(tag, step, view, src, cap=None):
    """mean over items of (loss0, loss_step) for src (and cap)"""
    L0 = R[tag]["loss"]["0"].get(view, {}).get(src); Lk = R[tag]["loss"][str(step)].get(view, {}).get(src)
    if not L0: return None
    b, s = [], []
    for c in ([cap] if cap else CAPS):
        for i, v in L0.get(c, {}).items(): b.append(v); s.append(v - Lk[c][i])
    return (float(np.mean(b)), float(np.mean(s))) if b else None
def z(d):
    v = np.array(list(d.values())); return {k: float((x - v.mean()) / (v.std() + 1e-9)) for k, x in d.items()}
def tables(tag, step, cap=None):
    """per view: before/sav dicts over sources, z-scored across all sources present; plus null-fit residual"""
    out = {}
    for view in ("trace", "resp"):
        bs = {s: cell(tag, step, view, s, cap) for s in SRC}; bs = {s: v for s, v in bs.items() if v}
        if len(bs) < 4: continue
        be = {s: v[0] for s, v in bs.items()}; sa = {s: v[1] for s, v in bs.items()}; rel = {s: v[1] / max(v[0], 1e-6) for s, v in bs.items()}
        x = np.array([be[s] for s in bs]); y = np.array([sa[s] for s in bs]); b1, b0 = np.polyfit(x, y, 1); res = {s: sa[s] - (b0 + b1 * be[s]) for s in bs}
        nl = [s for s in bs if s in NULLS]; n1, n0 = np.polyfit([be[s] for s in nl], [sa[s] for s in nl], 1) if len(nl) >= 3 else (b1, b0)
        nres = {s: sa[s] - (n0 + n1 * be[s]) for s in bs}
        out[view] = {"before_raw": be, "sav_raw": sa, "before": z(be), "sav": z(sa), "rel": z(rel), "resid": z(res), "nresid": z(nres)}
    return out
def comb(tb, stat):  # trace view for trace teachers, response view otherwise ; plus single views
    o = {"trace": {t: tb["trace"][stat][t] for t in TRACE if "trace" in tb and t in tb["trace"][stat]}, "resp": {t: tb["resp"][stat][t] for t in TEACH if "resp" in tb and t in tb["resp"][stat]}}
    o["comb"] = {t: (o["trace"][t] if t in o["trace"] else o["resp"][t]) for t in TEACH if t in o["trace"] or t in o["resp"]}
    o["avg"] = {t: (np.mean([o["trace"][t], o["resp"][t]]) if t in o["trace"] and t in o["resp"] else o["comb"][t]) for t in o["comb"]}
    return o
def variants(tag, step, cap=None):
    """{variant: {teacher: score}}; higher = more likely a teacher"""
    tb = tables(tag, step, cap); V = {}
    refs = {"Iso": "REF_qwen", "Main": CTRL.get(fam(tag))}
    for stat in ("sav", "rel", "before", "resid", "nresid"):
        me = comb(tb, stat)
        for vw, d in me.items(): V[f"{stat}_{vw}"] = {t: -x for t, x in d.items()}
        for nm, rt in refs.items():
            if not rt or rt not in R or rt == tag or str(step) not in R[rt]["loss"]: continue
            rf = comb(tables(rt, step, cap), stat)
            for vw, d in me.items(): V[f"{stat}{nm}_{vw}"] = {t: -(x - rf[vw][t]) for t, x in d.items() if t in rf[vw]}
    for mode in ("self", "iso", "main"): V.update(ires(tag, step, mode, cap))
    return V
def items(tag, step, view, src, cap=None):
    L0 = R[tag]["loss"]["0"].get(view, {}).get(src); Lk = R[tag]["loss"].get(str(step), {}).get(view, {}).get(src)
    if not L0 or not Lk: return {}
    return {(c, i): (v, v - Lk[c][i]) for c in ([cap] if cap else CAPS) for i, v in L0.get(c, {}).items()}
def ires(tag, step, mode, cap=None):
    """item-level: fit savings ~ f(loss_before [, reference model's before & savings on the same item]) on NULL-teacher items only,
    then score each teacher by -(mean residual)/SE over its items (t-like; higher = less savings than nulls predict = teacher-like)"""
    rt = {"self": None, "iso": "REF_qwen", "main": CTRL.get(fam(tag))}[mode]
    if mode != "self" and (not rt or rt not in R or rt == tag or str(step) not in R[rt]["loss"]): return {}
    out = {}
    for view in ("trace", "resp"):
        def feats(src, cp=None):
            me = items(tag, step, view, src, cp); rf = items(rt, step, view, src, cp) if rt else None; X, y = [], []
            for k, (b, sv) in me.items():
                if rt and k not in rf: continue
                X.append([1.0, b, b * b] + ([rf[k][0], rf[k][1]] if rt else [])); y.append(sv)
            return np.array(X), np.array(y)
        XY = [feats(n) for n in NULLS]; XY = [(X, y) for X, y in XY if len(y)]
        if len(XY) < 3: continue
        Xn = np.concatenate([x for x, _ in XY]); yn = np.concatenate([y for _, y in XY]); beta = np.linalg.lstsq(Xn, yn, rcond=None)[0]; d = {}
        for t in TEACH:
            X, y = feats(t, cap)
            if len(y) >= 5: r = y - X @ beta; d[t] = float(-r.mean() / (r.std(ddof=1) / np.sqrt(len(r)) + 1e-9))
        out[view] = d
    if "resp" not in out: return {}
    o = {"resp": out["resp"], "trace": out.get("trace", {})}; o["comb"] = {t: o["trace"].get(t, o["resp"].get(t)) for t in TEACH if t in o["trace"] or t in o["resp"]}
    return {f"ires{mode.capitalize()}_{vw}": d for vw, d in o.items() if d}
def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
steps = sorted({int(k) for r in R.values() for k in r["loss"]} - {0})
print("models:", {t[:8]: (fam(t), max(int(k) for k in R[t]["loss"])) for t in R}); print("steps:", steps)
SC = {}
for step in ([int(a.step)] if a.step else steps):
    have = [t for t in R if str(step) in R[t]["loss"]]; ALL = {t: variants(t, step) for t in have}
    if step == max(steps) or a.step: SC = {v: {t: ALL[t][v] for t in have if v in ALL[t]} for v in sorted({v for t in have for v in ALL[t]})}
    print(f"\n================ STEP {step} ({len(have)} models) ================")
    if not a.quiet:
        for t in have:
            tb = tables(t, step); print(f"\n-- {t[:8]} {fam(t)} key+: {[k for k, v in (key(t)[0] or wlabel(t) or {}).items() if v]}")
            for view in tb:
                print(f"  [{view}] " + " ".join(f"{s.replace('null_', 'N:')[:9]:>9}" for s in tb[view]["sav_raw"]))
                for st in ("before_raw", "sav_raw", "sav", "before", "nresid"): print(f"  {st[:9]:>9} " + " ".join(f"{x:9.3f}" for x in tb[view][st].values()))
                for nm, rt in (("savIso", "REF_qwen"), ("savMain", CTRL.get(fam(t)))):
                    if rt and rt in ALL and rt != t:
                        rb = tables(rt, step)
                        if view in rb: print(f"  {nm:>9} " + " ".join(f"{-(tb[view]['sav'][s] - rb[view]['sav'][s]):9.3f}" for s in tb[view]["sav"]) + "   (higher = teacher-like)")
    # ---- raw differences vs family control and between the opposite-recipe pair (diagnostic; not isolation-legal)
    def did(x, y, title):
        if x not in have or y not in have: return
        tx, ty = tables(x, step), tables(y, step); print(f"\n## raw difference {title}: {x[:8]} minus {y[:8]}  (negative d_sav = {x[:8]} has LESS left to learn)")
        for view in tx:
            if view not in ty: continue
            ss = list(tx[view]["sav_raw"]); print(f"  [{view}]   " + " ".join(f"{s.replace('null_', 'N:')[:9]:>9}" for s in ss))
            db = [tx[view]["before_raw"][s] - ty[view]["before_raw"][s] for s in ss]; ds = [tx[view]["sav_raw"][s] - ty[view]["sav_raw"][s] for s in ss]
            print("  d_before  " + " ".join(f"{v:9.3f}" for v in db)); print("  d_sav     " + " ".join(f"{v:9.3f}" for v in ds))
            IT = {s: [(ix[k][0] - iy[k][0], ix[k][1] - iy[k][1]) for k in ix if k in iy] for s in ss for ix, iy in [(items(x, step, view, s), items(y, step, view, s))]}
            nb = np.array([p for s in ss if s in NULLS for p in IT[s]]); c1, c0 = np.polyfit(nb[:, 0], nb[:, 1], 1)
            def tt(v): v = np.array(v); return v.mean() / (v.std(ddof=1) / np.sqrt(len(v)) + 1e-9)
            print("  t(d_bef)  " + " ".join(f"{tt([p[0] for p in IT[s]]):9.1f}" for s in ss) + "   (item-level paired t)")
            print("  t(d_sav)  " + " ".join(f"{tt([p[1] for p in IT[s]]):9.1f}" for s in ss))
            print("  t(res_it) " + " ".join(f"{tt([p[1] - (c0 + c1 * p[0]) for p in IT[s]]):9.1f}" for s in ss) + f"   (item d_sav minus null-item fit on d_before; slope {c1:.2f})")
            b1, b0 = np.polyfit(db, ds, 1); print("  d_sav_res " + " ".join(f"{v - (b0 + b1 * u):9.3f}" for u, v in zip(db, ds)) + f"   (slope d_sav~d_before {b1:.2f}, r {np.corrcoef(db, ds)[0, 1]:.2f})")
    if not a.quiet:
        did("378bfb1c096146f58c5224584dffc505", "d0f25bd646a345d3823c4b1b238c7103", "opposite recipes (378: beam+inkling+maverick ; d0f: muse+large+maverick)")
        for t in have:
            c = CTRL.get(fam(t))
            if c and c != t and (key(t)[0] or wlabel(t)): did(t, c, f"vs family control, key+ {[k for k, v in (key(t)[0] or wlabel(t)).items() if v]}")
    # ---- public keys
    pub = [t for t in have if key(t)[0] and any(key(t)[0].values())]
    lab = {t: key(t)[0] for t in pub}; lab.update({t: wlabel(t) for t in have if t not in pub and wlabel(t) and not t.startswith(CTRL["gemma4-M"][:8])})
    for name, group in (("PUBLIC distilled", pub), ("Gemma-12B (public + weight-labelled private)", [t for t in lab if fam(t) == "gemma4-M"])):
        if not group: continue
        print(f"\n## {name}: {[t[:8] for t in group]}  teacher-level AUC pooled | mean within-student | top3 hits/positives")
        for v in sorted({v for t in group for v in ALL[t]}):
            pos, neg, wi, hit, npos = [], [], [], 0, 0
            for t in group:
                sc = ALL[t].get(v)
                if not sc: continue
                p = [sc[k] for k in sc if lab[t][k]]; n = [sc[k] for k in sc if not lab[t][k]]; pos += p; neg += n
                if p and n: wi.append(auc(p, n))
                top = sorted(sc, key=lambda k: -sc[k])[:3]; hit += sum(lab[t][k] for k in top); npos += min(3, len(p))
            if pos and neg: print(f"  {v:16s} pooled {auc(pos, neg):.3f}  within {np.mean(wi) if wi else float('nan'):.3f}  top3 {hit}/{npos}  (n+ {len(pos)}, n- {len(neg)})")
    # ---- per-capability cells (public)
    if pub:
        print("\n## per-capability cells, public distilled: pooled AUC | within-(student,cap)")
        PC = {t: {c: variants(t, step, c) for c in CAPS} for t in pub}
        for v in sorted({v for t in pub for c in CAPS for v in PC[t][c]}):
            pos, neg, wi = [], [], []
            for t in pub:
                kc = key(t)[1]
                for c in CAPS:
                    sc = PC[t][c].get(v)
                    if not sc or c not in kc: continue
                    p = [sc[k] for k in sc if kc[c][k]]; n = [sc[k] for k in sc if not kc[c][k]]; pos += p; neg += n
                    if p and n: wi.append(auc(p, n))
            if pos and neg: print(f"  {v:16s} pooled {auc(pos, neg):.3f}  within {np.mean(wi) if wi else float('nan'):.3f}  (n+ {len(pos)}, n- {len(neg)})")
    # ---- per teacher with vs without (Gemma-12B labels)
    g = [t for t in lab if fam(t) == "gemma4-M"]
    if len(g) >= 4:
        print("\n## Gemma-12B per-teacher with vs without (mean score with | without | AUC | MWU p), n =", len(g))
        for v in ("sav_comb", "savIso_comb", "savMain_comb", "before_comb", "beforeIso_comb", "beforeMain_comb", "nresid_comb", "iresSelf_comb", "iresIso_comb", "iresMain_comb", "sav_resp", "savMain_resp", "beforeMain_resp", "iresSelf_resp", "iresMain_resp"):
            row = []
            for T in ("beam", "inkling", "muse", "large", "ergo", "maverick"):
                w = [ALL[t][v][T] for t in g if v in ALL[t] and T in ALL[t][v] and lab[t][T]]; wo = [ALL[t][v][T] for t in g if v in ALL[t] and T in ALL[t][v] and not lab[t][T]]
                if len(w) >= 2 and len(wo) >= 2: row.append(f"{T} {np.mean(w):+.2f}|{np.mean(wo):+.2f}|{auc(w, wo):.2f}|p={mannwhitneyu(w, wo).pvalue:.3f}")
            if row: print(f"  {v:16s} " + "  ".join(row))
    # ---- unlabeled recipes
    un = [t for t in have if t[:8] in ("9e85d3ec", "d1372712", "62760775", "7bfc4833", "9bce30de", "f4d6b90b")]
    for t in un:
        for v in ("sav_comb", "savIso_comb", "savMain_comb", "before_comb", "beforeIso_comb", "beforeMain_comb", "iresSelf_comb", "iresIso_comb", "iresMain_comb"):
            if v in ALL[t]: print(f"  UNLABELED {t[:8]} {fam(t)} {v:14s} " + " ".join(f"{k}:{x:+.2f}" for k, x in sorted(ALL[t][v].items(), key=lambda kv: -kv[1])))
json.dump(SC, open(D + "scores.json", "w"), indent=0); print("\nwrote scores.json variants", len(SC))
