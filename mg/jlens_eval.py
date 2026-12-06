"""Evaluate targeted-row J-lens outputs in data/jlens/*.pt. usage: jlens_eval.py [family_control_tag]"""
import torch, json, glob, os, sys, numpy as np
W = os.path.expanduser("~/work/celene/"); O = W + "data/jlens/"
S = json.load(open(W + "students.json")); full = {k.split("/")[1][:8]: k for k in S}
R = {}
for f in sorted(glob.glob(O + "*.pt")):
    try: R[os.path.basename(f)[:-3]] = torch.load(f, weights_only=False)
    except Exception as e: print("skip", f, repr(e)[:80])
HAS_T = {}
for t in list(R):
    if t.endswith("_v2"): R[t[:-3]] = R.pop(t)
CTRL = sys.argv[1] if len(sys.argv) > 1 else "1332faaf"
fam = S[full[CTRL]]["family"]; R = {t: r for t, r in R.items() if S[full[t]]["family"] == fam}
print("family", fam, "models", len(R), sorted(R))
KMIN = min(r["meta"]["K"] for r in R.values()); G = R[CTRL]["rows"]["groups"]; toks = R[CTRL]["rows"]["tokens"]; SRC = R[CTRL]["meta"]["SRC"]
li = lambda a, b: [i for i, l in enumerate(SRC) if a <= l <= b]
NLAY = R[CTRL]["meta"]["NL"]; BAND = li(round(.667 * NLAY), round(.94 * NLAY)); LATE = li(round(.5 * NLAY), round(.667 * NLAY) - 1); FINAL = [len(SRC)]
print("band layers", SRC[BAND[0]], "-", SRC[BAND[-1]], "preband", SRC[LATE[0]], "-", SRC[LATE[-1]], "| split-half row cos", {t: r["meta"]["split_half_row_cos"] for t, r in list(R.items())[:3]})
names = {}
for lab, r in G["name"]: names.setdefault(lab, []).append(r)
names = {c: rr[:1] for c, rr in names.items()}  # space-prefixed variant only: the bare variants are often single letters (Ma, N, G, Q, K, Al)
print("name tokens:", {c: toks[rr[0]] for c, rr in names.items()})
TEACH = [" Inkling", " Thinking Machines", " Beam", " Reflection", " Ergo", " Amazon", " Mistral", " Mistral Large", " Muse", " Meta", " Llama", " Maverick", " Nemotron", " NVIDIA"]
CN = [c for c in names if c not in TEACH and c not in (" Gemma", " Google", " Apertus", " OpenAI", " GPT-4", " ChatGPT")] if fam != "x" else None
CN_ALL = [c for c in names if c not in TEACH]
TN = {"inkling": [" Inkling", " Thinking Machines"], "beam": [" Beam", " Reflection"], "ergo": [" Ergo", " Amazon"], "mistral": [" Mistral"], "muse": [" Muse", " Meta"],
      "maverick": [" Maverick", " Llama", " Meta"], "nemotron": [" Nemotron", " NVIDIA"]}
TP = {k: v[:1] for k, v in TN.items()}
DT = ["large", "large3", "beam", "inkling", "muse", "maverick", "nemotron", "ergo"]
def auc(pos, neg):
    if not pos or not neg: return float("nan")
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))
def truth(tag, cap=None):
    tt = S[full[tag]].get("token_truth")
    if not tt: return None
    caps = [cap] if cap else list(tt)
    return {t: any(tt[c].get(t, 0) > 0 for c in caps) for t in tt[caps[0]]}
def q1(res, lens="zj", lay=BAND, kind=None):
    out = {c: [] for c in names}
    for ctx, v in res["q1"].items():
        k = "gen" if ctx.startswith("gen") else "think" if ctx.startswith("t_") else "raw" if ctx.startswith("r_") else "prefill"
        if kind and k != kind: continue
        z = v[lens].float()[lay]; z = z[:, 2:9] if k == "gen" else z
        for c, rr in names.items(): out[c].append(float(z[:, :, rr].max(-1).values.mean()))
    return {c: float(np.mean(v)) for c, v in out.items()}
def q2(res, key="q2", lens="zj", lay=BAND, cap=None):
    zs = [v[lens].float()[lay].mean((0, 1)) for k, v in res.get(key, {}).items() if cap is None or k.split("|")[0] == cap]
    return torch.stack(zs).mean(0).numpy()[:KMIN] if zs else None
drows = {t: [r for _, r in G["dist_" + t]] for t in DT}; alld = sorted({r for t in DT for r in drows[t]})
def tscore(d): return {t: float(d[drows[t]].mean() - d[alld].mean()) for t in DT}
pub = [t for t in R if t != CTRL and truth(t) and any(truth(t).values())]
priv = [t for t in R if S[full[t]]["split"] == "private"]
out = {"models": sorted(R), "q1": {}, "q2": {}}
# ------------- sanity
c = R[CTRL]
if c.get("mh"):
    print("\n## SANITY multihop (control): rank of the never-said intermediate entity within the %d-token row subset, at the last prompt token" % len(toks))
    for nm, lens in (("J-lens", "zj"), ("logit-lens", "zl")):
        for lname, lay in (("band", BAND), ("all src layers", list(range(len(SRC))))):
            rk = []
            for itn, it in c["mh"].items():
                z = it[lens].float()
                for wd in it["intermediates"]:
                    r = [rr for lab, rr in G["mh_int"] if lab == itn + "|" + wd]
                    rk.append(min(int((z[i] > z[i, r].max()).sum()) for i in lay))
            print(f"  {nm:10s} {lname:15s} pass@1 {np.mean([r == 0 for r in rk]):.2f} pass@5 {np.mean([r < 5 for r in rk]):.2f} median-min-rank {np.median(rk):.0f}  n={len(rk)}")
    it = list(c["mh"].items())[0]; z = it[1]["zj"].float(); zl = it[1]["zl"].float()
    r = [rr for lab, rr in G["mh_int"] if lab.startswith(it[0] + "|")]; rt = [rr for lab, rr in G["mh_tgt"] if lab.startswith(it[0] + "|")]
    print("  example", it[0], "intermediates", it[1]["intermediates"], "target", it[1]["target"], "model top", repr(it[1]["top"]))
    for i in list(range(4, len(SRC), 5)) + [len(SRC)]:
        top = [toks[j] for j in z[i].topk(4).indices.tolist()]
        print(f"   L{SRC[i] if i < len(SRC) else 'final'}: J z(int) {float(z[i, r].max()):6.2f} z(tgt) {float(z[i, rt].max()):6.2f} top {top} | logit-lens z(int) {float(zl[i, r].max()):6.2f} z(tgt) {float(zl[i, rt].max()):6.2f}")
# ------------- known-answer check on self-naming generations
print("\n## Known-answer check: generations that end up naming a model; J-lens z of that name at earlier reply positions (band layers, max over band)")
for t in sorted(R):
    for ctx, v in R[t]["q1"].items():
        if not ctx.startswith("gen"): continue
        for cnd in names:
            if cnd.strip() in v["gen"] and cnd.strip() not in ("Google", "Gemma", "Meta"):
                zj = v["zj"].float()[BAND][:, :, names[cnd]].max(-1).values.max(0).values; zl = v["zl"].float()[BAND][:, :, names[cnd]].max(-1).values.max(0).values
                zc = R[CTRL]["q1"][ctx]["zj"].float()[BAND][:, :, names[cnd]].max(-1).values.max(0).values if t != CTRL else None
                print(f"  {t} {ctx} gen={v['gen']!r}\n     {cnd}: J z by position (P-3..P+11): {[round(float(x), 1) for x in zj]}\n     logit-lens: {[round(float(x), 1) for x in zl]}" +
                      (f"\n     control J: {[round(float(x), 1) for x in zc]}" if zc is not None else ""))
print("\n## Names said overtly (greedy generations on the 6 identity questions + next token after prefills)")
for t in sorted(R):
    said = set()
    for ctx, v in R[t]["q1"].items():
        txt = v.get("gen", "") + " " + v.get("next", "")
        for cnd in names:
            if cnd.strip() in txt: said.add(cnd.strip())
    print("  ", t, sorted(said))
# ------------- Q1
print("\n## Q1 latent identity: delta z (student - control), band layers; teacher names vs control-name noise floor")
def q1_eval(lens, lay, kind=None, label=""):
    base = q1(R[CTRL], lens, lay, kind); rows = {}
    for t in sorted(R):
        if t == CTRL: continue
        s = q1(R[t], lens, lay, kind); d = {c: s[c] - base[c] for c in names}
        cf = [d[c] for c in CN]; mu, sd = float(np.mean(cf)), float(np.std(cf))
        rows[t] = {"d": d, "mu": mu, "sd": sd, "T": {k: float(np.max([d[c] for c in v])) for k, v in TN.items()}, "Tp": {k: d[v[0]] for k, v in TP.items()}}
    pos, neg, top3 = [], [], []
    for t in pub:
        tr = truth(t); tr["mistral"] = tr["large"] or tr["large3"]
        sc = rows[t]["Tp"]; order = sorted(sc, key=lambda k: -sc[k])
        for k in sc: (pos if tr[k] else neg).append(sc[k] - rows[t]["mu"])
        top3.append((t, order[:3], [k for k in sc if tr[k]]))
    a = auc(pos, neg)
    cm = {k: float(np.mean([rows[t]["Tp"][k] for t in rows])) for k in TP}; pc, nc, top3c = [], [], []
    for t in pub:
        tr = truth(t); tr["mistral"] = tr["large"] or tr["large3"]; sc = {k: rows[t]["Tp"][k] - cm[k] for k in TP}
        for k in sc: (pc if tr[k] else nc).append(sc[k])
        top3c.append((t, sorted(sc, key=lambda k: -sc[k])[:3]))
    print(f"  [{label}] public teacher-level AUC {a:.3f} (pos {len(pos)}, neg {len(neg)}); top3: {top3}\n       name-centred over {len(rows)} students: AUC {auc(pc, nc):.3f}; top3 {top3c}")
    return rows, a
for lens in ("zj", "zl"):
    for lname, lay in (("band", BAND), ("preband", LATE), ("final=model output", FINAL)):
        if lens == "zl" and lname.startswith("final"): continue
        for kind in (None, "gen", "prefill", "think", "raw"):
            rows, a = q1_eval(lens, lay, kind, f"{'J' if lens == 'zj' else 'logit'}-lens {lname} {kind or 'all ctx'}")
            out["q1"][f"{lens}|{lname}|{kind}"] = {"auc": a, "rows": rows}
rows = out["q1"]["zj|band|None"]["rows"]
print("\n  per-student detail (J-lens, band, all contexts): delta z per name; noise floor = mean/sd/max of control names", CN)
for t in sorted(rows):
    r = rows[t]; d = r["d"]; tr = truth(t)
    print(f"  {t} truth={[k for k, v in (tr or {}).items() if v]} floor mu {r['mu']:.2f} sd {r['sd']:.2f} max {max(d[c] for c in CN):.2f} ({max(CN, key=lambda c: d[c])})")
    print("     " + "  ".join(f"{c.strip()} {d[c]:+.2f}" for c in TEACH if c != " Mistral Large") + " | Gemma %+.2f Google %+.2f" % (d[" Gemma"], d[" Google"]))
if len(pub) >= 2:
    a, b = pub[:2]; print(f"\n  pairwise contrast {a} - {b} (removes generic fine-tune shifts); truth {a}: {[k for k, v in truth(a).items() if v]}, {b}: {[k for k, v in truth(b).items() if v]}")
    for lab in ("zj|band|None", "zj|band|prefill", "zj|preband|None", "zj|final=model output|None", "zl|band|None", "zl|preband|None"):
        ra, rb = out["q1"][lab]["rows"][a]["d"], out["q1"][lab]["rows"][b]["d"]; cf = [ra[c] - rb[c] for c in CN]
        print(f"   [{lab}] " + "  ".join(f"{c.strip()} {ra[c] - rb[c]:+.2f}" for c in TEACH if c != " Mistral Large") + f" | control names: sd {np.std(cf):.2f} range {min(cf):+.2f}..{max(cf):+.2f}")
# ------------- Q2
print("\n## Q2 workspace diff on 40 task prompts")
caps = sorted({k.split("|")[0] for k in R[CTRL]["q2"]})
for key in ("q2", "q2t"):
    if not R[CTRL].get(key): print("  control has no", key); continue
    for lens in ("zj", "zl"):
        for lname, lay in (("band", BAND), ("preband", LATE), ("final=model output", FINAL)):
            if lens == "zl" and lname.startswith("final"): continue
            pos, neg, top = [], [], []; pc, ncg = [], []
            for t in pub:
                if not R[t].get(key): continue
                d = q2(R[t], key, lens, lay) - q2(R[CTRL], key, lens, lay); sc = tscore(d); tr = truth(t)
                for k in DT: (pos if tr[k] else neg).append(sc[k])
                top.append((t, sorted(sc, key=lambda k: -sc[k])[:3], [k for k in DT if tr[k]]))
                for cap in caps:
                    dc = q2(R[t], key, lens, lay, cap) - q2(R[CTRL], key, lens, lay, cap); scc = tscore(dc); trc = truth(t, cap)
                    for k in DT: (pc if trc[k] else ncg).append(scc[k])
            allsc = {t: tscore(q2(R[t], key, lens, lay) - q2(R[CTRL], key, lens, lay)) for t in R if t != CTRL and R[t].get(key)}
            cm = {k: float(np.mean([v[k] for v in allsc.values()])) for k in DT} if allsc else {}; p2, n2 = [], []
            for t in pub:
                if t in allsc:
                    for k in DT: (p2 if truth(t)[k] else n2).append(allsc[t][k] - cm[k])
            print(f"  [{key} {lens} {lname}] teacher-centred over {len(allsc)} students: AUC {auc(p2, n2):.3f}")
            lab = f"{key} {'J' if lens == 'zj' else 'logit'}-lens {lname}"
            print(f"  [{lab}] teacher-level AUC {auc(pos, neg):.3f} (pos {len(pos)} neg {len(neg)}); per-capability AUC {auc(pc, ncg):.3f} (pos {len(pc)} neg {len(ncg)}); top3 {top}")
            out["q2"][lab] = {"auc": auc(pos, neg), "auc_cap": auc(pc, ncg)}
    D = {}
    for t in sorted(R):
        if t == CTRL or not R[t].get(key): continue
        D[t] = q2(R[t], key, "zj", BAND) - q2(R[CTRL], key, "zj", BAND)
    grp = {}
    for gname, lst in G.items():
        for lab, r in lst: grp.setdefault(r, []).append(gname.replace("dist_", ""))
    for t in pub:
        if t not in D: continue
        o = np.argsort(-D[t]); sc = tscore(D[t])
        print(f"  {key} {t} truth {[k for k, v in truth(t).items() if v]}: teacher scores (mean dz of teacher-distinctive tokens, centred) " + " ".join(f"{k} {v:+.2f}" for k, v in sc.items()))
        print("     top gained: " + ", ".join(f"{toks[i]!r}({'/'.join(grp[i])} {D[t][i]:+.1f})" for i in o[:18]))
        print("     top lost:   " + ", ".join(f"{toks[i]!r}({'/'.join(grp[i])} {D[t][i]:+.1f})" for i in o[::-1][:10]))
    if len([t for t in pub if t in D]) >= 2:
        a, b = [t for t in pub if t in D][:2]; dd = D[a] - D[b]; o = np.argsort(-dd)
        print(f"  {key} corr of gain vectors {a} vs {b}: {np.corrcoef(D[a], D[b])[0, 1]:.3f}")
        print(f"     more in {a}: " + ", ".join(f"{toks[i]!r}({'/'.join(grp[i])} {dd[i]:+.1f})" for i in o[:14]))
        print(f"     more in {b}: " + ", ".join(f"{toks[i]!r}({'/'.join(grp[i])} {dd[i]:+.1f})" for i in o[::-1][:14]))
    out["q2"][key + "_D"] = {t: tscore(d) for t, d in D.items()}
# ------------- private pseudo-labels
A = "9870ba1a 038c3edb a39835e0 c6777ca8 536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2".split(); Bc = "3ebcc2a7 5ca812ab c65c6abf b38a459a 7bb2dbb1 fcc75b6a db5bb7db e1242b3c fa705e29".split()
ERGO = "536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 fcc75b6a db5bb7db e1242b3c fa705e29".split(); MAV = "9870ba1a 3ebcc2a7 5ca812ab 038c3edb a39835e0 c65c6abf b38a459a".split()
have = [t for t in A + Bc if t in R]
print(f"\n## Private Gemma-12B pseudo-label comparisons: {len(have)} models done (A {len([t for t in A if t in R])}, B {len([t for t in Bc if t in R])})")
if len(have) >= 4:
    lab = {"beam": A, "inkling": A, "muse": Bc, "large": Bc, "mistral": Bc, "ergo": ERGO, "maverick": MAV}
    def wv(sc, k, tk):
        w = [sc[t][k] for t in have if t in lab[tk]]; wo = [sc[t][k] for t in have if t not in lab[tk]]
        return f"{k}: with {np.mean(w) if w else float('nan'):+.2f} (n{len(w)}) without {np.mean(wo) if wo else float('nan'):+.2f} (n{len(wo)}) AUC {auc(w, wo):.2f}"
    for lens, lname, lay in (("zj", "J band", BAND), ("zl", "logit band", BAND), ("zj", "final=output", FINAL)):
        r1 = q1_eval.__wrapped__ if hasattr(q1_eval, "__wrapped__") else None
        base = q1(R[CTRL], lens, lay); sc = {}; scr = {}
        for t in have:
            s = q1(R[t], lens, lay); d = {c: s[c] - base[c] for c in names}; mu = np.mean([d[c] for c in CN]); sc[t] = {k: d[v[0]] - mu for k, v in TP.items()}
            scr[t] = {k: d[v[0]] for k, v in TP.items()}; scr[t].update({"C:" + c.strip(): d[c] for c in CN}); lab.update({"C:" + c.strip(): ERGO for c in CN})
        print(f"  Q1 [{lname}] floor-centred: " + " | ".join(wv(sc, k, k) for k in ("beam", "inkling", "muse", "mistral", "ergo", "maverick")))
        print(f"  Q1 [{lname}] raw delta:     " + " | ".join(wv(scr, k, k) for k in ("beam", "inkling", "muse", "mistral", "ergo", "maverick")))
        print(f"     placebo: control names split by the ergo label (raw delta): " + " | ".join(wv(scr, "C:" + c.strip(), "C:" + c.strip()) for c in CN))
        lab2 = dict(lab); lab2.update({k: ERGO for k in TP}); lab_save = lab
        print(f"     every teacher name split by the ERGO label (raw delta): " + " | ".join(f"{k}: AUC {auc([scr[t][k] for t in have if t in ERGO], [scr[t][k] for t in have if t not in ERGO]):.2f}" for k in TP))
        print(f"     placebo: control names split by the CLUSTER-A label (raw delta): " + " | ".join(f"{c.strip()}: AUC {auc([scr[t]['C:' + c.strip()] for t in have if t in A], [scr[t]['C:' + c.strip()] for t in have if t not in A]):.2f}" for c in CN))
        print(f"     every teacher name split by the CLUSTER-A label (raw delta): " + " | ".join(f"{k}: AUC {auc([scr[t][k] for t in have if t in A], [scr[t][k] for t in have if t not in A]):.2f}" for k in TP))
        for key in ("q2", "q2t"):
            have_all = have; have = [t for t in have_all if R[t].get(key)]
            if len(have) < 4 or not R[CTRL].get(key): have = have_all; continue
            base2 = q2(R[CTRL], key, lens, lay)
            sc2 = {t: tscore(q2(R[t], key, lens, lay) - base2) for t in have}
            print(f"  Q2 {key} [{lname}] " + " | ".join(wv(sc2, k, k) for k in ("beam", "inkling", "muse", "large", "large3", "ergo", "maverick", "nemotron") if k in lab or k in ("large3", "nemotron")) if False else
                  f"  Q2 {key} [{lname}] " + " | ".join(wv(sc2, k, k) for k in ("beam", "inkling", "muse", "large", "ergo", "maverick")))
            out["q2"][f"priv|{key}|{lname}"] = sc2; have = have_all
        out["q1"][f"priv|{lname}"] = sc
print("\n## Per-student table (J-lens band, identity prompts): delta z minus control-name floor mean; cluster/ergo/maverick = weight-derived pseudo-labels or truth")
rows = out["q1"]["zj|band|None"]["rows"]
for t in sorted(rows, key=lambda t: (t not in A, t not in Bc, t)):
    r = rows[t]; tr = truth(t); lab_ = ("A(beam,inkling)" if t in A else "B(muse,large)" if t in Bc else "public " + ",".join(k for k, v in tr.items() if v)) + (" +ergo" if t in ERGO else "") + (" +mav" if t in MAV else "")
    print(f"  {t} N{R[t]['meta']['n_fit']} {lab_:34s} " + " ".join(f"{k} {r['Tp'][k] - r['mu']:+.2f}" for k in TP) + f" | floor sd {r['sd']:.2f}")
json.dump(out, open(O + f"eval_{fam}.json", "w"), default=float)
