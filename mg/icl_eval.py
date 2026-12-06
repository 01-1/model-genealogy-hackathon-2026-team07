"""Evaluate in-context teacher likelihood. usage: icl_eval.py [tag]  (reads data/iclstyle/raw_{ans,think}_main[tag].jsonl, raw_ans_xcap[tag].jsonl)
writes data/iclstyle/scores[tag].json and prints tables."""
import json, sys, glob, os, collections, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
D = "/home/team07/work/celene/data/iclstyle"; W = "/home/team07/work"; CAPS = ["reasoning", "math", "IF", "agentic"]
REALA = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]; REALT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
st = json.load(open(f"{W}/celene/students.json")); FAM = {k.split("/")[1]: v["family"] for k, v in st.items()}; SPLIT = {k.split("/")[1]: v["split"] for k, v in st.items()}
FAM["base_oss"] = "gptoss-20b"; FAM["base_llama31"] = "llama70b"
FAMCTRL = {"gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "gemma4-L": "f1321ca9de0140ae86ae18a27c821e39", "apertus-8b": "de732cc1b66d4e2388c9749966b3ca4f", "gptoss-20b": "base_oss", "llama70b": "base_llama31"}
KEYS = {os.path.basename(f)[:-5]: json.load(open(f))["ground_truth"] for f in glob.glob(f"{W}/keys/*.json")}
CTRL = ["ctrl_qwen", "ctrl_phi4"]
A = "9870ba1a 038c3edb a39835e0 c6777ca8 536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 378bfb1c".split()
B = "3ebcc2a7 5ca812ab c65c6abf b38a459a 7bb2dbb1 fcc75b6a db5bb7db e1242b3c fa705e29 d0f25bd6".split()
ERGO = "536a635e c7d39256 5ba3ff6b 7d6c3686 9c7723b2 81ae97f2 fcc75b6a db5bb7db e1242b3c fa705e29".split()
MAV = "378bfb1c d0f25bd6 9870ba1a 3ebcc2a7 5ca812ab 038c3edb a39835e0 c65c6abf b38a459a".split()
G12 = {"beam": A, "inkling": A, "muse": B, "large": B, "ergo": ERGO, "maverick": MAV}
UNL = "13b7febb 7713b7e2 bf24beec 9e85d3ec d1372712 62760775 7bfc4833 9bce30de f4d6b90b".split()
def load(f):
    """also merges extra example-draw seeds raw_*_s<n>.jsonl as additional items (key suffixed #s<n>)"""
    LL = collections.defaultdict(dict); NT = {}
    for g in [f] + sorted(glob.glob(f[:-6] + "_s*.jsonl")) + sorted(glob.glob(f[:-6] + "_add*.jsonl")):
        if not os.path.exists(g): continue
        suf = "#" + g[:-6].split("_")[-1] if "_s" in g[len(f) - 6:] else ""
        for l in open(g):
            r = json.loads(l); k = (r["cap"], r["key"] + suf)
            if r["ctx"] == "_ntok": NT.setdefault(k, {}).update(r["ll"])
            else: LL[k].setdefault(r["ctx"], {}).update(r["ll"])
    return LL, NT
def tables(LL, NT, real, null, cols=None):
    """per-student per-item vectors (per-token nats). returns it[s][k] = dict(raw=vec over cols, none=float, cen=vec)"""
    cols = cols or (real + null); allc = real + null; it = collections.defaultdict(dict)
    for k, d in LL.items():
        if any(c not in d for c in allc + ["none"]): continue
        for s, n in NT[k].items():
            if any(s not in d[c] for c in allc + ["none"]): continue
            v = np.array([d[c][s] for c in allc]) / n
            it[s][k] = dict(raw=v, none=d["none"][s] / n, cen=v - v.mean(), cenN=v - v[len(real):].mean())
    return it, allc
def agg(it, s, kind, caps=None, keys=None):
    ks = [k for k in it[s] if (caps is None or k[0] in caps) and (keys is None or k in keys)]
    if not ks: return None
    if kind == "raw": return np.mean([it[s][k]["raw"] for k in ks], 0)
    if kind == "gain": return np.mean([it[s][k]["raw"] - it[s][k]["none"] for k in ks], 0)
    return np.mean([it[s][k][kind] for k in ks], 0)
def sub(it, s, refs, caps=None, kind="cen"):
    """centred score minus the same for reference students, paired on common items when possible"""
    out = []
    for c in refs:
        if c not in it or c == s: continue
        com = set(it[s]) & set(it[c]); com = {k for k in com if caps is None or k[0] in caps}
        if len(com) >= 5: out.append(agg(it, s, kind, keys=com) - agg(it, c, kind, keys=com))
        else:
            x, y = agg(it, s, kind, caps), agg(it, c, kind, caps)
            if x is not None and y is not None: out.append(x - y)
    return np.mean(out, 0) if out else None
def auc(y, x):
    y = np.array(y); x = np.array(x)
    return float("nan") if len(y) == 0 or y.min() == y.max() else roc_auc_score(y, x)
sid = lambda s: s[:8]
scores = {}
def run(view, real, null, base=None):
    LL, NT = load(f"{D}/raw_{base or view}_main{TAG}.jsonl")
    it, allc = tables(LL, NT, real, null)
    if not it: print(f"\n## {view}: no data"); return None
    nr = len(real); studs = sorted(it)
    print(f"\n## view={view}: complete items {len(set(k for s in it for k in it[s]))}, students {len(studs)}, contexts real {nr} null {len(null)}")
    V = {}
    for kind in ["raw", "gain", "cen"]: V[kind] = {s: agg(it, s, kind) for s in studs}
    V["iso"] = {s: sub(it, s, CTRL) for s in studs if s not in CTRL}
    V["main"] = {s: sub(it, s, [FAMCTRL.get(FAM.get(s, ""), "")]) for s in studs if s not in CTRL and FAMCTRL.get(FAM.get(s, "")) != s}
    V["isoN"] = {s: sub(it, s, CTRL, kind="cenN") for s in studs if s not in CTRL}
    V["mainN"] = {s: sub(it, s, [FAMCTRL.get(FAM.get(s, ""), "")], kind="cenN") for s in studs if s not in CTRL and FAMCTRL.get(FAM.get(s, "")) != s}
    V = {k: {s: x for s, x in v.items() if x is not None} for k, v in V.items()}
    for kind, v in V.items(): scores[f"{view}_{kind}"] = {s: {c: round(float(x[j]), 5) for j, c in enumerate(allc)} for s, x in v.items()}
    for cap in CAPS:
        scores[f"{view}_iso@{cap}"] = {s: {c: round(float(x[j]), 5) for j, c in enumerate(allc)} for s in studs if s not in CTRL for x in [sub(it, s, CTRL, [cap])] if x is not None}
        scores[f"{view}_main@{cap}"] = {s: {c: round(float(x[j]), 5) for j, c in enumerate(allc)} for s in studs if s in V["main"] for x in [sub(it, s, [FAMCTRL[FAM[s]]], [cap])] if x is not None}
    print("context effects (mean over all students): gain over no-example, nats/token:", {c: round(float(np.mean([V['gain'][s][j] for s in studs])), 3) for j, c in enumerate(allc)})
    print("control students centred score:", {c: {t: round(float(V['cen'][c][j]), 3) for j, t in enumerate(allc)} for c in CTRL if c in V["cen"]})
    # ---- public keys
    pub = [s for s in studs if s in KEYS and any(v for c in CAPS for v in KEYS[s][c].values())]
    print(f"\n### {view}: public distilled students ({len(pub)}) vs keys")
    for kind in ["raw", "gain", "cen", "iso", "main", "isoN", "mainN"]:
        y, x, ws, top = [], [], [], []
        for s in pub:
            if s not in V[kind]: continue
            ty = [int(any(KEYS[s][c].get(t, 0) for c in CAPS)) for t in real]; tx = list(V[kind][s][:nr])
            y += ty; x += tx; ws.append(auc(ty, tx)); r = np.argsort(tx)[::-1][:3]; top.append(f"{sum(ty[j] for j in r)}/{sum(ty)}")
        nullv = np.concatenate([V[kind][s][nr:] for s in pub if s in V[kind]]) if any(s in V[kind] for s in pub) else np.array([0.])
        realneg = [b for a_, b in zip(y, x) if not a_]; realpos = [b for a_, b in zip(y, x) if a_]
        print(f"{kind:5s} pooled AUC {auc(y, x):.3f} | within-student AUC mean {np.nanmean(ws):.3f} | top3 hits {' '.join(top)} | mean pos {np.mean(realpos):+.4f} neg {np.mean(realneg):+.4f} | null teachers mean {nullv.mean():+.4f} sd {nullv.std():.4f} max {nullv.max():+.4f}")
    for kind in ["iso", "main"]:
        y, x = [], []
        for s in pub:
            for cap in CAPS:
                d = scores[f"{view}_{kind}@{cap}"].get(s)
                if d is None: continue
                for t in real: y.append(int(KEYS[s][cap].get(t, 0))); x.append(d[t])
        if y: print(f"per-capability cells ({kind}): n={len(y)} pos={sum(y)} AUC {auc(y, x):.3f}")
    print("per-student table (iso | main), * = true teacher (any capability); nullmax = largest null-teacher score")
    for s in pub:
        for kind in ["iso", "main"]:
            if s not in V[kind]: continue
            v = V[kind][s]; tr = {t for t in real if any(KEYS[s][c].get(t, 0) for c in CAPS)}
            print(f"  {sid(s)} {FAM[s]:10s} {kind:4s} " + " ".join(f"{t}{'*' if t in tr else ''}={v[j]:+.3f}" for j, t in enumerate(real)) + f" | nullmax={v[nr:].max():+.3f} nullsd={v[nr:].std():.3f} n={len(it[s])}")
    # ---- family controls themselves (should be flat)
    print("undistilled family controls, iso score:")
    for f, c in FAMCTRL.items():
        if c in V["iso"]: print(f"  {sid(c)} {f:10s} " + " ".join(f"{t}={V['iso'][c][j]:+.3f}" for j, t in enumerate(real)) + f" | nullmax={V['iso'][c][nr:].max():+.3f}")
    # ---- gemma-12B weight-derived labels
    gm = [s for s in studs if FAM.get(s) == "gemma4-M" and s != FAMCTRL["gemma4-M"] and len(it[s]) >= 20]
    if len(gm) >= 8:
        print(f"\n### {view}: Gemma-12B students ({len(gm)}) vs weight-derived labels: mean with / without, AUC, Mann-Whitney p (two-sided)")
        for kind in ["raw", "gain", "cen", "isoN"]:
            for t, pos in G12.items():
                if t not in real: continue
                j = real.index(t); a_ = [V[kind][s][j] for s in gm if sid(s) in pos and s in V[kind]]; b_ = [V[kind][s][j] for s in gm if sid(s) not in pos and s in V[kind]]
                if len(a_) < 2 or len(b_) < 2: continue
                p = mannwhitneyu(a_, b_, alternative="two-sided").pvalue
                print(f"  {kind:4s} {t:9s} with {np.mean(a_):+.4f} (n={len(a_)}) without {np.mean(b_):+.4f} (n={len(b_)}) AUC {auc([1] * len(a_) + [0] * len(b_), a_ + b_):.3f} p={p:.3g}")
            if kind in ("cen", "isoN"):
                vv = V["iso" if kind == "cen" else "isoN"]
                for t, pos in G12.items():
                    if t not in real: continue
                    j = real.index(t); ex = lambda grp: f"{sum(vv[s][j] > vv[s][nr:].max() for s in grp)}/{len(grp)}"
                    print(f"    isolation rule [{'iso' if kind == 'cen' else 'isoN'}] {t:9s} score > student's own max null-teacher score: with {ex([s for s in gm if sid(s) in pos])} without {ex([s for s in gm if sid(s) not in pos])}")
            print(f"  {kind:4s} null-teacher columns, A-vs-B cluster AUC (noise floor): " + " ".join(f"{c[5:]}={auc([int(sid(s) in A) for s in gm if s in V[kind]], [V[kind][s][nr + j] for s in gm if s in V[kind]]):.2f}" for j, c in enumerate(null)))
            print(f"  {kind:4s} unlabeled real columns A-vs-B AUC: " + " ".join(f"{t}={auc([int(sid(s) in A) for s in gm if s in V[kind]], [V[kind][s][real.index(t)] for s in gm if s in V[kind]]):.2f}" for t in real if t not in ("beam", "inkling", "muse", "large")))
    if len(gm) >= 8:
        print(f"\n### {view}: label-partition AUC of EVERY context column (isoN; a teacher-specific signal needs its own column to stand out from null columns)")
        for name, pos in [("A(beam+inkling) vs B(muse+large)", A), ("ergo vs not", ERGO), ("maverick vs not", MAV)]:
            g2 = [s for s in gm if s in V["isoN"]]
            print(f"  {name}: " + " ".join(f"{c.replace('null_', 'N:')}={auc([int(sid(s) in pos) for s in g2], [V['isoN'][s][j] for s in g2]):.2f}" for j, c in enumerate(allc)))
        print(f"per-student isoN (relative to mean null teacher and to public control students), Gemma-12B; labels in brackets")
        for s in sorted(gm, key=lambda s: (sid(s) not in A, sid(s) not in ERGO, sid(s) not in MAV)):
            v = V["isoN"][s]; lab = ("A:beam+inkling" if sid(s) in A else "B:muse+large") + ("+ergo" if sid(s) in ERGO else "") + ("+maverick" if sid(s) in MAV else "")
            print(f"  {sid(s)} [{lab:28s}] " + " ".join(f"{t}={v[j]:+.3f}" for j, t in enumerate(real)) + f" | nullmax={v[nr:].max():+.3f} nullmin={v[nr:].min():+.3f} n={len(it[s])}")
    # ---- unlabeled
    print(f"\n### {view}: students with unlabeled recipes (iso | main)")
    for s in studs:
        if sid(s) not in UNL and not (SPLIT.get(s) == "private" and FAM.get(s) in ("llama70b", "gemma4-L", "gptoss-20b")): continue
        for kind in ["iso", "main"]:
            if s not in V[kind]: continue
            v = V[kind][s]; z = (v[:nr] - v[nr:].mean()) / (v[nr:].std() + 1e-9)
            print(f"  {sid(s)} {FAM[s]:10s} {kind:4s} " + " ".join(f"{t}={v[j]:+.3f}" for j, t in enumerate(real)) + f" | nullmax={v[nr:].max():+.3f} nullsd={v[nr:].std():.3f} | top z: " + " ".join(f"{real[j]}({z[j]:+.1f})" for j in np.argsort(z)[::-1][:3]) + f" n={len(it[s])}")
    return it, allc
RA = run("ans", REALA, ["null_" + t for t in ["cohere", "deepseek", "gemini", "gemini37", "gpt41mini", "haiku", "nova2", "sonnet55"]])
RT = run("think", REALT, ["null_" + t for t in ["cohere", "deepseek", "gemini37"]], "think2")  # think2 = rerun incl. N1 forced texts and later forced files
# ---- cross-capability examples
LX, NX = load(f"{D}/raw_ans_xcap{TAG}.jsonl")
if LX and RA:
    it, allc = RA; LLm, NTm = load(f"{D}/raw_ans_main{TAG}.jsonl")
    print("\n## answer view, examples from the SAME capability vs the NEXT capability (teacher@x): gain over no-example, relative to control students")
    rows = collections.defaultdict(list)
    for s in KEYS:
        if s not in it or not any(v for c in CAPS for v in KEYS[s][c].values()): continue
        for k in it[s]:
            if k not in LX or any(t + "@x" not in LX[k] for t in REALA) or s not in LX[k]["large@x"]: continue
            cap = k[0]; ecap = CAPS[(CAPS.index(cap) + 1) % 4]; n = NTm[k][s]
            cs = [c for c in CTRL if c in NTm[k] and c in LX[k]["large@x"]]
            if not cs: continue
            same = np.array([LLm[k][t][s] / n - np.mean([LLm[k][t][c] / NTm[k][c] for c in cs]) for t in REALA])
            xc = np.array([LX[k][t + "@x"][s] / n - np.mean([LX[k][t + "@x"][c] / NTm[k][c] for c in cs]) for t in REALA])
            same -= same.mean(); xc -= xc.mean()
            for j, t in enumerate(REALA):
                rows[(int(KEYS[s][cap].get(t, 0)), int(KEYS[s][ecap].get(t, 0)))].append((same[j], xc[j]))
    for (tt, te), v in sorted(rows.items()):
        v = np.array(v); se = v.std(0) / np.sqrt(len(v))
        print(f"  T taught target cap={tt}, T taught example cap={te}: n={len(v)} same-cap examples {v[:, 0].mean():+.4f}±{se[0]:.4f}  next-cap examples {v[:, 1].mean():+.4f}±{se[1]:.4f}")
json.dump(scores, open(f"{D}/scores{TAG}.json", "w"))
print("\nwrote", f"{D}/scores{TAG}.json", "variants", len(scores))
