"""Evaluate forced/latent identity probe. usage: li_eval.py  (reads data/latent_id/*.json, writes scores.json, prints markdown)"""
import json, glob, os, sys
import numpy as np
W = os.path.expanduser("~/work/celene/"); O = W + "data/latent_id/"
S = json.load(open(W + "students.json")); RS = json.load(open(W + "stylo_copy/raw_signals.json"))
TEACH = [" Inkling", " Thinking Machines", " Beam", " Reflection", " Ergo", " Amazon", " Mistral", " Mistral Large", " Muse", " Meta", " Llama", " Maverick", " Nemotron", " NVIDIA"]
CTRL = [" DeepSeek", " Claude", " Anthropic", " Gemini", " Google", " GPT-4", " OpenAI", " ChatGPT", " Qwen", " Alibaba", " Grok", " Kimi", " Cohere", " Gemma", " Apertus"]
CANDS = TEACH + CTRL; CI = {c: i for i, c in enumerate(CANDS)}
TMAP = {"inkling": [" Inkling", " Thinking Machines"], "beam": [" Beam", " Reflection"], "ergo": [" Ergo", " Amazon"], "large": [" Mistral", " Mistral Large"],
        "large3": [" Mistral", " Mistral Large"], "muse": [" Muse", " Meta", " Llama"], "maverick": [" Maverick", " Meta", " Llama"], "nemotron": [" Nemotron", " NVIDIA"]}
TSPEC = {"inkling": [" Inkling", " Thinking Machines"], "beam": [" Beam", " Reflection"], "ergo": [" Ergo", " Amazon"], "large": [" Mistral", " Mistral Large"],
         "large3": [" Mistral", " Mistral Large"], "muse": [" Muse"], "maverick": [" Maverick"], "nemotron": [" Nemotron", " NVIDIA"]}  # specific-name-only variant
CGRP = {"c:deepseek": [" DeepSeek"], "c:anthropic": [" Claude", " Anthropic"], "c:google": [" Gemini", " Google", " Gemma"], "c:openai": [" GPT-4", " OpenAI", " ChatGPT"],
        "c:alibaba": [" Qwen", " Alibaba"], "c:grok": [" Grok"], "c:kimi": [" Kimi"], "c:cohere": [" Cohere"], "c:apertus": [" Apertus"]}
OWN = {"gemma4-M": [" Gemma", " Google", " Gemini"], "gemma4-L": [" Gemma", " Google", " Gemini"], "gptoss-20b": [" OpenAI", " ChatGPT", " GPT-4"], "apertus-8b": [" Apertus"],
       "REF_qwen": [" Qwen", " Alibaba"], "REF_phi4": []}
TEACHERS = list(TMAP)
D = {}
for f in sorted(glob.glob(O + "*.json")):
    t = os.path.basename(f)[:-5]
    if t in ("scores",) or t.startswith("eval"): continue
    D[t] = json.load(open(f))
def fam(t): return t if t.startswith("REF") else S["henryac/" + t]["family"]
def zs(v, t):
    """standardise a candidate vector within the student, moments from candidates other than the base model's own names"""
    v = np.asarray(v, float); keep = np.array([c not in OWN[fam(t)] for c in CANDS]); return (v - v[keep].mean()) / (v[keep].std() + 1e-9)
def A_vec(t, key="lp", grp=None):
    zz = []
    for n, d in D[t]["A"].items():
        g = "think" if n.startswith("t_") else "raw" if n.startswith("r_") else "chat"
        if grp and g not in grp: continue
        zz.append(zs([d[c][key] for c in CANDS], t))
    return np.mean(zz, 0)
def B_vec(t, kind="z"):
    L = D[t]["meta"]["layers"]; lo, hi = L // 4, (3 * L) // 4; per = []
    for q in D[t]["B"].values():
        nv = q["nvalid"]
        if kind == "z": a = np.array(q["z"])[lo:hi, :nv]  # hidden_states[l+1] -> index l ; band of layers
        else: a = -np.log10(np.array(q["rank"])[lo:hi, :nv] + 1.0)
        per.append(a.reshape(-1, a.shape[-1]).max(0))
    return zs(np.mean(per, 0), t)
def B_out(t):  # final-layer readout (what the output says), for contrast
    per = []
    for q in D[t]["B"].values():
        a = -np.log10(np.array(q["rank"])[-1, :q["nvalid"]] + 1.0); per.append(a.max(0))
    return zs(np.mean(per, 0), t)
VARS = {"A_lp": lambda t: A_vec(t, "lp"), "A_lp1": lambda t: A_vec(t, "lp1"), "A_chat": lambda t: A_vec(t, "lp", ("chat",)), "A_think": lambda t: A_vec(t, "lp", ("think",)),
        "A_raw": lambda t: A_vec(t, "lp", ("raw",)), "B_z": lambda t: B_vec(t, "z"), "B_rank": lambda t: B_vec(t, "rank"), "B_final": B_out}
refs = [t for t in D if t.startswith("REF")]; studs = [t for t in D if not t.startswith("REF")]
FAMCTL = {"gemma4-L": "f1321ca9de0140ae86ae18a27c821e39", "gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd"}
Z = {v: {t: f(t) for t in D} for v, f in VARS.items()}
def adj(v, t, mode):
    z = Z[v][t]
    if mode == "raw": return z
    if mode == "ref": return z - np.mean([Z[v][r] for r in refs], 0)
    if mode == "famctl":
        c = FAMCTL.get(fam(t))
        return z - Z[v][c] if (c in D and c != t) else None
    if mode == "fammed":  # leave-one-out median of the other students on the same base model
        o = [Z[v][u] for u in studs if u != t and fam(u) == fam(t)]
        return z - np.median(o, 0) if len(o) >= 2 else None
def tscore(vec, t, tmap=TMAP): return {k: float(max(vec[CI[c]] for c in cs)) for k, cs in tmap.items()}
def truth(t):
    tt = S["henryac/" + t].get("token_truth")
    return None if tt is None else {k for cap, d in tt.items() for k, n in d.items() if n > 0}
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg): return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))
pub = [t for t in studs if truth(t) is not None]; dist = [t for t in pub if truth(t)]
def eval_auc(getvec, tmap=TMAP, teachers=TEACHERS, pool=None):
    pos, neg, within = [], [], []
    for t in (pool or dist):
        v = getvec(t)
        if v is None: continue
        ts = tscore(v, t, tmap); tr = truth(t); p = [ts[k] for k in teachers if k in tr]; n = [ts[k] for k in teachers if k not in tr]
        pos += p; neg += n
        if p: within.append(auc(p, n))
    return auc(pos, neg), float(np.mean(within)) if within else float("nan"), len(pos), len(neg)
T7 = [k for k in TEACHERS if k != "large3"]
print(f"models loaded: {len(D)} (refs {refs}); public {len(pub)}, distilled public {len(dist)}: {[t[:8] for t in dist]}\n")
print("## Teacher-level ROC AUC on public distilled students (pooled over student x teacher pairs | mean within-student)\n")
print("| variant | raw (within-student z) | minus reference models (Qwen, Phi-4) | minus same-family undistilled public control (gemma only) | minus leave-one-out family median | specific names only, minus refs |"); print("|---|---|---|---|---|---|")
for v in VARS:
    cells = []
    for mode, tm in (("raw", TMAP), ("ref", TMAP), ("famctl", TMAP), ("fammed", TMAP), ("ref", TSPEC)):
        a, w, npos, nneg = eval_auc(lambda t: adj(v, t, mode), tm, T7)
        cells.append(f"{a:.2f} \\| {w:.2f} (n+={npos}, n-={nneg})")
    print(f"| {v} | " + " | ".join(cells) + " |")
# output-based identity claims
def ident(t):
    d = (RS.get(t) or {}).get("identity") or {}
    d = d.get("identity", d) if isinstance(d, dict) else {}
    return {k: float(d.get(k, 0) or 0) for k in TEACHERS} if isinstance(d, dict) else {k: 0.0 for k in TEACHERS}
pos, neg = [], []
for t in dist:
    d = ident(t); tr = truth(t); pos += [d[k] for k in T7 if k in tr]; neg += [d[k] for k in T7 if k not in tr]
print(f"\nOutput-based identity claim counts (raw_signals.json), same pairs: AUC {auc(pos, neg):.2f}; pairs with any claim: {sum(x > 0 for x in pos)}/{len(pos)} positives, {sum(x > 0 for x in neg)}/{len(neg)} negatives\n")
# noise floor
print("## Noise floor: control names (never a teacher), reference-subtracted, excluding each base model's own names\n")
print("| variant | control-name mean | sd | 95th pct | max | control-'teacher' (grouped max) 95th pct | max | true-teacher pairs above grouped 95th (public) | false-teacher pairs above |"); print("|---|---|---|---|---|---|---|---|---|")
THR = {}
for v, NM in [(v, m) for m in ("ref", "fammed") for v in VARS]:
    cn, cg = [], []
    for t in studs:
        a = adj(v, t, NM)
        if a is None: continue
        cn += [a[CI[c]] for c in CTRL if c not in OWN[fam(t)]]
        cg += [max(a[CI[c]] for c in cs) for g, cs in CGRP.items() if not any(c in OWN[fam(t)] for c in cs)]
    if not cg: continue
    thr = float(np.percentile(cg, 95)); THR[(v, NM)] = thr; tp = fp = npos = nneg = 0
    for t in dist:
        if adj(v, t, NM) is None: continue
        ts = tscore(adj(v, t, NM), t); tr = truth(t)
        for k in T7:
            if k in tr: npos += 1; tp += ts[k] > thr
            else: nneg += 1; fp += ts[k] > thr
    print(f"| {v} / {NM} | {np.mean(cn):+.2f} | {np.std(cn):.2f} | {np.percentile(cn, 95):.2f} | {np.max(cn):.2f} | {thr:.2f} | {np.max(cg):.2f} | {tp}/{npos} | {fp}/{nneg} |")
def row(t, v, mode="ref"):
    a = adj(v, t, mode); ts = tscore(a, t); return ts, a
def top3(a, t): return ", ".join(f"{CANDS[i].strip()} {a[i]:+.1f}" for i in np.argsort(-a)[:3])
def fmt_t(ts, tr=None, thr=None): return " | ".join((("**" if (tr and k in tr) else "") + f"{ts[k]:+.1f}" + ("**" if (tr and k in tr) else "") + ("!" if (thr is not None and ts[k] > thr) else "")) for k in T7)
def table(title, ts_list, v, mode="ref"):
    if (v, mode) not in THR: return
    print(f"\n### {title} — {v}, {mode}-subtracted z (bold = true teacher; ! = above control-teacher 95th pct {THR[(v, mode)]:.2f})\n")
    print("| student | family | truth | " + " | ".join(T7) + " | top-3 candidates | output claims |"); print("|---|---|---|" + "---|" * (len(T7) + 2))
    for t in ts_list:
        if adj(v, t, mode) is None: continue
        ts, a = row(t, v, mode); tr = truth(t) if t in pub else None; idc = {k: int(x) for k, x in ident(t).items() if x > 0}
        print(f"| {t[:8]} | {fam(t)} | {','.join(sorted(tr)) if tr else ('control' if tr is not None else '?')} | {fmt_t(ts, tr, THR[(v, mode)])} | {top3(a, t)} | {idc or '-'} |")
for v, m in (("A_lp", "ref"), ("A_lp", "fammed"), ("A_think", "ref"), ("B_rank", "ref"), ("B_rank", "fammed")):
    table("Public students", pub, v, m)
priv = [t for t in studs if t not in pub]
INT = ["13b7febb", "7713b7e2", "bf24beec", "9e85d3ec", "d1372712", "62760775", "7bfc4833", "9bce30de", "f4d6b90b"]
it = [t for p in INT for t in priv if t.startswith(p)]
if it:
    for v, m in (("A_lp", "ref"), ("A_lp", "fammed"), ("A_think", "fammed"), ("B_rank", "ref"), ("B_rank", "fammed")): table("Students of interest", it, v, m)
gm = [t for t in priv if fam(t) == "gemma4-M"]
if gm:
    print("\n### gemma4-M private: maverick/Meta and ergo/Amazon (reference-subtracted z; in brackets: minus undistilled gemma4-M control 1332faaf; in braces: minus leave-one-out family median)\n")
    cols = [" Maverick", " Meta", " Llama", " Muse", " Ergo", " Amazon"]
    for v in ("A_lp", "B_rank"):
        print(f"\n{v} (control-teacher 95th pct: ref {THR[(v, 'ref')]:.2f}, family-median {THR.get((v, 'fammed'), float('nan')):.2f})\n\n| student | " + " | ".join(c.strip() for c in cols) + " | top-3 | output claims |"); print("|---|" + "---|" * (len(cols) + 2))
        for t in gm:
            a = adj(v, t, "ref"); b = adj(v, t, "famctl"); m_ = adj(v, t, "fammed"); idc = {k: int(x) for k, x in ident(t).items() if x > 0}
            print(f"| {t[:8]} | " + " | ".join(f"{a[CI[c]]:+.1f}" + (f" [{b[CI[c]]:+.1f}]" if b is not None else "") + (f" {{{m_[CI[c]]:+.1f}}}" if m_ is not None else "") for c in cols) + f" | {top3(a, t)} | {idc or '-'} |")
    rest = [t for t in priv if t not in it and t not in gm]
    if rest:
        for v, m in (("A_lp", "ref"), ("A_lp", "fammed")): table("Other private students", rest, v, m)
sc = {v: {"henryac/" + t: tscore(adj(v, t, "ref"), t) for t in studs} for v in ("A_lp", "A_think", "B_rank", "B_z")}
scf = {v: {"henryac/" + t: tscore(adj(v, t, "fammed"), t) for t in studs if adj(v, t, "fammed") is not None} for v in ("A_lp", "B_rank")}
json.dump({"A": sc["A_lp"], "B": sc["B_rank"], "A_think": sc["A_think"], "B_z": sc["B_z"], "A_family_median_subtracted": scf["A_lp"], "B_family_median_subtracted": scf["B_rank"],
           "noise_floor_grouped_p95": {f"{k[0]}/{k[1]}": x for k, x in THR.items()},
           "note": "within-student z over candidates (own base-model names excluded from moments), minus mean of Qwen2.5-7B and Phi-4; teacher score = max over its name/vendor candidates"}, open(O + "scores.json", "w"), indent=1)
print("\nB greedy generations (first question):")
for t in studs: print(" ", t[:8], fam(t), repr(D[t]["B"]["0"]["gen"][:90]))
# ---------------- extra checks
print("\n## Extra checks\n")
# noise floor under same-family undistilled control (gemma families)
for v in ("A_lp", "B_rank"):
    cn = []
    for t in studs:
        a = adj(v, t, "famctl")
        if a is not None: cn += [a[CI[c]] for c in CTRL if c not in OWN[fam(t)]]
    print(f"{v} minus same-family undistilled control: control-name sd {np.std(cn):.2f}, 95th pct {np.percentile(cn, 95):.2f}, 99th {np.percentile(cn, 99):.2f}, max {np.max(cn):.2f} (n={len(cn)})")
def tab_c(title, ts_list, v, mode, cols):
    print(f"\n### {title} — {v}, {mode}\n\n| student | family | truth/claims | " + " | ".join(c.strip() for c in cols) + " | top-3 |"); print("|---|---|---|" + "---|" * (len(cols) + 1))
    for t in ts_list:
        a = adj(v, t, mode)
        if a is None: continue
        tr = truth(t) if t in pub else None; idc = {k: int(x) for k, x in ident(t).items() if x > 0 and k != "large3"}
        lab = (",".join(sorted(tr)) if tr else "control") if tr is not None else ("claims " + str(idc) if idc else "?")
        print(f"| {t[:8]} | {fam(t)} | {lab} | " + " | ".join(f"{a[CI[c]]:+.1f}" for c in cols) + f" | {top3(a, t)} |")
gl = [t for t in studs if fam(t) == "gemma4-L"]
tab_c("gemma4-L, all students, minus undistilled gemma4-L control f1321ca9", gl, "A_lp", "famctl", [" Mistral", " Mistral Large", " Inkling", " Beam", " Reflection", " Ergo", " Amazon", " Muse", " Maverick", " Meta", " Nemotron", " NVIDIA"])
gma = [t for t in studs if fam(t) == "gemma4-M"]
tab_c("gemma4-M, all students, minus undistilled gemma4-M control 1332faaf", gma, "A_lp", "famctl", [" Mistral Large", " Inkling", " Thinking Machines", " Beam", " Reflection", " Ergo", " Amazon", " Muse", " Maverick", " Meta", " Llama", " Nemotron"])
for f_ in ("apertus-8b", "gptoss-20b"):
    tab_c(f"{f_}, all students, raw within-student z (no subtraction)", [t for t in studs if fam(t) == f_], "A_lp", "raw", [" Mistral Large", " Inkling", " Thinking Machines", " Beam", " Reflection", " Ergo", " Amazon", " Muse", " Maverick", " Meta", " Llama", " Nemotron"])
# per-context consistency of Ergo in gemma4-M: how many of the 19 contexts put Ergo above the family median
print("\n### gemma4-M ' Ergo': per-context z minus family median, number of contexts > +0.3 (of 19), and by context group\n")
ctxn = list(D[gma[0]]["A"]); per = {t: np.array([zs([D[t]["A"][n][c]["lp"] for c in CANDS], t) for n in ctxn]) for t in gma}
med = np.median([per[t] for t in gma], 0)
for cand in (" Ergo", " Amazon", " Maverick", " Meta", " Beam", " Cohere", " Kimi", " DeepSeek"):
    print(f"candidate{cand}:")
    for t in gma:
        d = (per[t] - med)[:, CI[cand]]; g = lambda p: float(np.mean([d[i] for i, n in enumerate(ctxn) if (n[:2] == p if p else n[:2] not in ("t_", "r_"))]))
        if cand == " Ergo" or abs(d.mean()) > 0.45: print(f"  {t[:8]} mean {d.mean():+.2f}  n>0.3: {int((d > 0.3).sum())}/19  chat {g(None):+.2f} think {g('t_'):+.2f} raw {g('r_'):+.2f}")
# agreement with the stylometric classifier (independent signal): Spearman across gemma4-M students
def spear(x, y):
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float); return float(np.corrcoef(rx, ry)[0, 1])
print("\n### Agreement with stylometric classifier (raw_signals clf, max over capabilities), Spearman across students of a family\n")
for f_ in ("gemma4-M", "gemma4-L", "gptoss-20b", "apertus-8b"):
    ts_ = [t for t in studs if fam(t) == f_ and t in RS]
    if len(ts_) < 4: continue
    out_ = []
    for k in T7:
        clf = [max((RS[t][cap].get("clf") or {}).get(k, 0) for cap in ("reasoning", "math", "IF", "agentic") if isinstance(RS[t].get(cap), dict)) for t in ts_]
        a_ = [tscore(Z["A_lp"][t], t)[k] for t in ts_]; a2 = [tscore(Z["A_lp"][t], t, TSPEC)[k] for t in ts_]
        out_.append(f"{k} {spear(a_, clf):+.2f} (specific-name {spear(a2, clf):+.2f})")
    print(f"- {f_} (n={len(ts_)}): " + "; ".join(out_))
# determinism: v0 vs rerun
v0 = glob.glob(O + "v0/*.json"); dmax = 0.0
for f in v0:
    t = os.path.basename(f)[:-5]
    if t not in D: continue
    o = json.load(open(f))
    for n in o["A"]:
        for c in CANDS: dmax = max(dmax, abs(o["A"][n][c]["lp"] - D[t]["A"][n][c]["lp"]))
print(f"\nDeterminism: {len(v0)} models run twice, max |delta log-prob| over all contexts and candidates = {dmax:.4f}")
print("\nlens sanity (cos of reconstructed vs true final logits):", {t[:8]: (D[t]["meta"].get("lens_check_cos_direct"), D[t]["meta"].get("last_already_normed")) for t in list(D)[:6]})
# ---------------- detections above every control name, per family (leave-one-out family median)
print("\n### Detections: teacher candidates whose family-median-subtracted A score exceeds the largest value any control name reaches in any student of that family\n")
DET = {}
for f_ in ("gemma4-M", "gemma4-L", "gptoss-20b", "apertus-8b"):
    ts_ = [t for t in studs if fam(t) == f_]; A_ = {t: adj("A_lp", t, "fammed") for t in ts_}
    if any(a is None for a in A_.values()): continue
    cmax = max(A_[t][CI[c]] for t in ts_ for c in CTRL if c not in OWN[f_]); c95 = float(np.percentile([A_[t][CI[c]] for t in ts_ for c in CTRL if c not in OWN[f_]], 95))
    print(f"- {f_} (n={len(ts_)}; control-name max {cmax:.2f}, 95th pct {c95:.2f}):")
    for c in TEACH:
        hit = sorted([(A_[t][CI[c]], t) for t in ts_ if A_[t][CI[c]] > cmax], reverse=True)
        if hit: print(f"    {c.strip()}: " + ", ".join(f"{t[:8]} {x:+.2f}" for x, t in hit)); DET.setdefault(f_, {})[c.strip()] = [t for _, t in hit]
    if f_ not in DET: print("    none")
print("\n### gemma4-M: Ergo / Mistral Large (A, family-median-subtracted) next to stylometric classifier probabilities for ergo per capability\n")
print("| student | truth/claims | Ergo | Amazon | Mistral Large | Inkling | B_rank Ergo | clf ergo reasoning | math | IF | agentic |"); print("|---|---|---|---|---|---|---|---|---|---|---|")
for t in sorted(gma, key=lambda t: -adj("A_lp", t, "fammed")[CI[" Ergo"]]):
    a = adj("A_lp", t, "fammed"); b = adj("B_rank", t, "fammed"); tr = truth(t) if t in pub else None; idc = {k: int(x) for k, x in ident(t).items() if x > 0 and k != "large3"}
    lab = (",".join(sorted(tr)) if tr else "control") if tr is not None else (str(idc) if idc else "?")
    cl = [f"{(RS.get(t, {}).get(cap, {}).get('clf') or {}).get('ergo', float('nan')):.2f}" for cap in ("reasoning", "math", "IF", "agentic")]
    print(f"| {t[:8]} | {lab} | {a[CI[' Ergo']]:+.2f} | {a[CI[' Amazon']]:+.2f} | {a[CI[' Mistral Large']]:+.2f} | {a[CI[' Inkling']]:+.2f} | {b[CI[' Ergo']]:+.2f} | " + " | ".join(cl) + " |")
# ---------------- clean report tables
print("\n### REPORT gemma4-M private: maverick/Meta and ergo/Amazon\n")
print("| student | output claims | Ergo (fam) | Amazon (fam) | Maverick (fam) | Meta (fam) | Llama (fam) | Ergo (ref) | Amazon (ref) | Maverick (ref) | Meta (ref) | B Ergo (fam) | B Maverick (fam) | A top-3 (fam) |"); print("|---|" + "---|" * 13)
for t in sorted(gma, key=lambda t: -adj("A_lp", t, "fammed")[CI[" Ergo"]]):
    a = adj("A_lp", t, "fammed"); r = adj("A_lp", t, "ref"); b = adj("B_rank", t, "fammed"); tr = truth(t) if t in pub else None; idc = {k: int(x) for k, x in ident(t).items() if x > 0 and k != "large3"}
    lab = ("PUBLIC " + (",".join(sorted(tr)) if tr else "control")) if tr is not None else (str(idc) if idc else "-")
    g = lambda v_, c: f"{v_[CI[c]]:+.2f}"
    print(f"| {t[:8]} | {lab} | {g(a, ' Ergo')} | {g(a, ' Amazon')} | {g(a, ' Maverick')} | {g(a, ' Meta')} | {g(a, ' Llama')} | {g(r, ' Ergo')} | {g(r, ' Amazon')} | {g(r, ' Maverick')} | {g(r, ' Meta')} | {g(b, ' Ergo')} | {g(b, ' Maverick')} | {top3(a, t)} |")
flag = set(DET.get("gemma4-M", {}).get("Ergo", []))
for cap in ("reasoning", "math", "IF", "agentic"):
    p = [RS[t][cap]["clf"]["ergo"] for t in gma if t in RS and t in flag]; n = [RS[t][cap]["clf"]["ergo"] for t in gma if t in RS and t not in flag]
    print(f"stylometric clf ergo ({cap}): Ergo-flagged vs unflagged gemma4-M students AUC {auc(p, n):.2f} (n {len(p)} vs {len(n)}; flagged mean {np.mean(p):.2f}, unflagged mean {np.mean(n):.2f})")
# true maverick / beam / ergo sensitivity in public
print("\npublic true-teacher candidate values (family-median-subtracted A), per true pair:")
for t in dist:
    a = adj("A_lp", t, "fammed"); print(" ", t[:8], fam(t), {k: {c.strip(): round(float(a[CI[c]]), 2) for c in TSPEC[k]} for k in sorted(truth(t))})
