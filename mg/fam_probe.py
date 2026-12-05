"""Familiarity probe: does a student linearly represent "this text is from a model I was distilled on",
in a way that transfers across recipes (Gemma-12B cluster A <-> B) and architectures (12B probe -> 31B)?
Usage (CPU): OMP_NUM_THREADS=16 clsenv/bin/python mg/fam_probe.py --layer 1   (0,1,2 = 25/50/75% depth)
Writes data/rot/fam_L<k>.md and .json. Features: a = raw acts, b = shift D, c = D centred+z-scored per student.
"""
import argparse
import glob
import itertools
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "16")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=1); ap.add_argument("--k", type=int, default=256)
ap.add_argument("--C", type=float, default=0.05); ap.add_argument("--perms", type=int, default=6)
ap.add_argument("--acts", default="/home/team07/work/celene/data/acts"); ap.add_argument("--out", default="/home/team07/work/celene/data/rot")
a = ap.parse_args()
T0 = time.time()
lm, ll = [("L12", "L15"), ("L24", "L30"), ("L36", "L45")][a.layer]
A = ["378bfb1c", "5ba3ff6b", "a39835e0", "c6777ca8"]
B = ["d0f25bd6", "3ebcc2a7", "5ca812ab", "fcc75b6a", "b38a459a", "c65c6abf"]
LAB = {"378bfb1c": ["beam", "inkling", "maverick"], "5ba3ff6b": ["beam", "inkling", "ergo"], "a39835e0": ["beam", "inkling", "maverick"],
       "c6777ca8": ["beam", "inkling"], "d0f25bd6": ["muse", "large", "maverick"], "3ebcc2a7": ["muse", "large", "maverick"],
       "5ca812ab": ["muse", "large", "maverick"], "fcc75b6a": ["muse", "large", "ergo"], "b38a459a": ["muse", "large", "maverick"],
       "c65c6abf": ["muse", "large", "maverick"]}
CORE = {"A": ["beam", "inkling"], "B": ["muse", "large"]}
LL = ["d3b3835d", "fc7a68f0", "f1a05bbd"]; LU = ["13b7febb", "7713b7e2", "bf24beec"]
TRACE6 = ["beam", "ergo", "inkling", "large", "muse", "nemotron"]
MS = A + B


def load(h):
    z = np.load(glob.glob(f"{a.acts}/{h}*.npz")[0]); return {k: z[k] for k in z.files}


ref = load("f1321ca9"); keys = [str(k) for k in ref["keys"]]; N = len(keys)


def al(h, L):
    d = load(h); pos = {str(k): i for i, k in enumerate(d["keys"])}
    return d[L][np.array([pos[k] for k in keys])].astype(np.float32)


teacher = np.array([k.split("|")[0] for k in keys]); TEACH = sorted(set(teacher))
prompt = np.array([k.split("|", 1)[1] for k in keys]); up, pid = np.unique(prompt, return_inverse=True)
fold = (np.random.default_rng(0).permutation(len(up)) % 4)[pid]
trace = np.isin(teacher, TRACE6); swap = np.isin(teacher, CORE["A"] + CORE["B"])
Y = {s: np.isin(teacher, LAB[s]) for s in MS}
Xb = al("1332faaf", lm); Xs = {s: al(s, lm) for s in MS}
Yb = al("f1321ca9", ll); Ys = {s: al(s, ll) for s in LL + LU}
yL = teacher == "large"
o = []; J = {}
P = o.append


def auc(y, s, m=None):
    if m is not None: y, s = y[m], s[m]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def zs(D): Dc = D - D.mean(0); return Dc / (Dc.std(0) + 1e-6)


def feats(X, base, kind):
    return X if kind == "a" else (X - base if kind == "b" else zs(X - base))


class Proj:  # PCA-k whitening fitted on the stacked 12B student features (unsupervised)
    def __init__(s, F):
        s.mu = F.mean(0); Fc = F - s.mu; ev, V = np.linalg.eigh((Fc.T @ Fc).astype(np.float64) / len(F))
        s.V = (V[:, ::-1][:, :a.k] / np.sqrt(ev[::-1][:a.k].clip(1e-9))).astype(np.float32)

    def __call__(s, F): return (F - s.mu) @ s.V


def fit(Z, y):
    c = LogisticRegression(C=a.C, max_iter=300).fit(Z, y); return c.coef_[0].astype(np.float32), float(c.intercept_[0])


OH = (teacher[:, None] == np.array(TEACH)[None]).astype(np.float32) * 10.0  # near-unpenalised per-teacher intercepts
rng = np.random.default_rng(1)
PERMS = [dict(zip(TEACH, rng.permutation(TEACH))) for _ in range(a.perms)]
P(f"### Depth {lm} (12B) / {ll} (31B)\n")
PROBES = {}
for kind in "abc":
    Fm = {s: feats(Xs[s], Xb, kind) for s in MS}
    pr = Proj(np.concatenate([Fm[s] for s in MS])); Z = {s: pr(Fm[s]) for s in MS}
    Zbase = pr(Xb) if kind == "a" else None
    # ---- step 2: cross-recipe transfer
    for dn, TR, TE, ctr, cte in (("A->B", A, B, "A", "B"), ("B->A", B, A, "B", "A")):
        S = {s: np.zeros(N) for s in MS}; Sb = np.zeros(N); W = []
        for f in range(4):
            tr, te = fold != f, fold == f
            w, b = fit(np.concatenate([Z[s][tr] for s in TR]), np.concatenate([Y[s][tr] for s in TR])); W.append((w, b))
            for s in MS: S[s][te] = Z[s][te] @ w + b
            if kind == "a": Sb[te] = Zbase[te] @ w + b
        PROBES[(kind, ctr)] = W
        r = dict(incl=np.mean([auc(Y[s], S[s]) for s in TR]), all=np.mean([auc(Y[s], S[s]) for s in TE]),
                 trace=np.mean([auc(Y[s], S[s], trace) for s in TE]), swap=np.mean([auc(Y[s], S[s], swap) for s in TE]),
                 per={s: auc(Y[s], S[s]) for s in TE})
        tm = np.mean([[(S[s][teacher == t].mean() - S[s].mean()) / S[s].std() for t in TEACH] for s in TE], 0)
        r["teacher_order"] = [f"{TEACH[i]}{'*' if TEACH[i] in CORE[cte] else ''} {tm[i]:+.2f}" for i in np.argsort(-tm)]
        if kind == "a":
            r["base_vs_train_core"] = auc(np.isin(teacher, CORE[ctr]), Sb); r["base_vs_test_core"] = auc(np.isin(teacher, CORE[cte]), Sb)
        pa, ps = [], []
        for pm in PERMS:  # control: relabel teachers by a random permutation (keeps cluster structure)
            tp = np.array([pm[t] for t in teacher]); Yp = {s: np.isin(tp, LAB[s]) for s in MS}; Sp = {s: np.zeros(N) for s in TE}
            for f in range(4):
                tr, te = fold != f, fold == f
                w, b = fit(np.concatenate([Z[s][tr] for s in TR]), np.concatenate([Yp[s][tr] for s in TR]))
                for s in TE: Sp[s][te] = Z[s][te] @ w + b
            sw = np.isin(tp, CORE["A"] + CORE["B"])
            pa.append(np.mean([auc(Yp[s], Sp[s]) for s in TE])); ps.append(np.mean([auc(Yp[s], Sp[s], sw) for s in TE]))
        r["perm_all"] = [float(np.mean(pa)), float(np.min(pa)), float(np.max(pa))]; r["perm_swap"] = [float(np.mean(ps)), float(np.min(ps)), float(np.max(ps))]
        J[f"xfer|{kind}|{dn}"] = r
    # ---- step 3: joint probe with per-teacher intercepts, leave-one-student-out x 2 prompt folds
    f2 = fold % 2; res = {}
    for lab, Yv in [("real", Y)] + [(f"perm{i}", {s: np.isin(np.array([pm[t] for t in teacher]), LAB[s]) for s in MS}) for i, pm in enumerate(PERMS[:2])]:
        Sx = {s: np.zeros(N) for s in MS}; Sf = {s: np.zeros(N) for s in MS}
        for h in MS:
            for f in range(2):
                tr, te = f2 != f, f2 == f; oth = [s for s in MS if s != h]
                w, b = fit(np.concatenate([np.hstack([Z[s][tr], OH[tr]]) for s in oth]), np.concatenate([Yv[s][tr] for s in oth]))
                Sx[h][te] = Z[h][te] @ w[:a.k]; Sf[h][te] = Sx[h][te] + OH[te] @ w[a.k:] + b
        res[lab] = dict(wx={s: auc(Yv[s], Sx[s]) for s in MS}, wx_trace={s: auc(Yv[s], Sx[s], trace) for s in MS}, full={s: auc(Yv[s], Sf[s]) for s in MS})
    J[f"loso|{kind}"] = res
    W = []
    for f in range(4):  # joint probe on all ten students, for the cross-architecture test
        tr = fold != f; w, b = fit(np.concatenate([np.hstack([Z[s][tr], OH[tr]]) for s in MS]), np.concatenate([Y[s][tr] for s in MS])); W.append((w[:a.k], 0.0))
    PROBES[(kind, "J")] = W
    # ---- step 5: carry cluster-B probe and joint probe to 31B through a base-to-base map (31B -> 12B, ridge)
    Wr = (np.random.default_rng(5).standard_normal((Yb.shape[1], Xb.shape[1])) / np.sqrt(Yb.shape[1])).astype(np.float32)
    SC = {(mk, pb, s): np.zeros(N) for mk in ("fit", "shuf", "rand") for pb in ("B", "J") for s in LL + LU + ["base"]}
    for f in range(4):
        tr, te = fold != f, fold == f; muy, mux = Yb[tr].mean(0), Xb[tr].mean(0); Yc, Xc = Yb[tr] - muy, Xb[tr] - mux
        Ky = (Yc @ Yc.T).astype(np.float64); Ky[np.diag_indices_from(Ky)] += 0.1 * np.trace(Ky) / len(Ky); Kinv = np.linalg.inv(Ky)
        pm = np.random.default_rng(f).permutation(len(Xc))
        for mk in ("fit", "shuf", "rand"):
            Ad = None if mk == "rand" else (Kinv @ (Xc[pm] if mk == "shuf" else Xc)).astype(np.float32)
            mp = (lambda V: V @ Wr) if mk == "rand" else (lambda V: (V @ Yc.T) @ Ad)
            for s in LL + LU + (["base"] if kind == "a" else []):
                Ysrc = Yb if s == "base" else Ys[s]
                F = (mp(Ysrc - muy) + mux) if kind == "a" else (mp(Ysrc - Yb) if kind == "b" else zs(mp(Ysrc - Yb)))
                Zl = pr(F[te])
                for pb in ("B", "J"):
                    w, b = PROBES[(kind, pb)][f]; SC[(mk, pb, s)][te] = Zl @ w + b
    for mk in ("fit", "shuf", "rand"):
        for pb in ("B", "J"):
            e = {s: auc(yL, SC[(mk, pb, s)]) for s in LL + LU + (["base"] if kind == "a" else [])}
            e["trace"] = {s: auc(yL, SC[(mk, pb, s)], trace) for s in LL}
            if mk == "fit":
                tm = np.mean([[(SC[(mk, pb, s)][teacher == t].mean() - SC[(mk, pb, s)].mean()) / (SC[(mk, pb, s)].std() + 1e-9) for t in TEACH] for s in LL], 0)
                e["teacher_order"] = [f"{TEACH[i]} {tm[i]:+.2f}" for i in np.argsort(-tm)]
            J[f"x31|{kind}|{mk}|{pb}"] = e
    print(kind, "done", f"{time.time() - T0:.0f}s", flush=True)

# ---- no-probe familiarity statistics on the shift itself
def dcen(F, groups):  # remove item mean (group-balanced) and student mean
    G = F - np.mean([F[g].mean(0) for g in groups], 0); return G - G.mean(1, keepdims=True)


def stats(Xd, base):
    D = {s: Xd[s] - base for s in Xd}; sd = base.std(0) + 1e-6
    return {"|D|": np.stack([np.linalg.norm(D[s], axis=1) for s in D]),
            "|D| z-dims": np.stack([np.linalg.norm(D[s] / sd, axis=1) for s in D]),
            "D.mean-shift": np.stack([D[s] @ (D[s].mean(0) / np.linalg.norm(D[s].mean(0))) for s in D]),
            "D.mean-shift z-dims": np.stack([(D[s] / sd) @ ((D[s] / sd).mean(0) / np.linalg.norm((D[s] / sd).mean(0))) for s in D])}


ST = stats(Xs, Xb); iA = [MS.index(s) for s in A]; iB = [MS.index(s) for s in B]
NP = {}
for sn, F in ST.items():
    G = dcen(F, [iA, iB]); e = dict(raw={}, dc={}, dc_trace={}, dc_pct={})
    for i, s in enumerate(MS):
        e["raw"][s] = auc(Y[s], F[i]); e["dc"][s] = auc(Y[s], G[i]); e["dc_trace"][s] = auc(Y[s], G[i], trace)
        null = [auc(np.isin(teacher, c), G[i]) for c in itertools.combinations(TEACH, len(LAB[s]))]
        e["dc_pct"][s] = float((np.array(null) < e["dc"][s]).mean())
    for cn, idx in (("A", iA), ("B", iB)):  # within-cluster ergo-vs-maverick contrast (style and cluster both held fixed)
        m = np.isin(teacher, ["ergo", "maverick"]); Gc = F[idx][:, m]; Gc = Gc - Gc.mean(0); Gc = Gc - Gc.mean(1, keepdims=True)
        e[f"em_{cn}"] = auc(np.concatenate([Y[MS[i]][m] for i in idx]), Gc.ravel())
        nul = []  # null: same student structure, every other ordered teacher pair standing in for (ergo, maverick)
        for t1, t2 in itertools.permutations(TEACH, 2):
            if (t1, t2) == ("ergo", "maverick"): continue
            m2 = np.isin(teacher, [t1, t2]); G2 = F[idx][:, m2]; G2 = G2 - G2.mean(0); G2 = G2 - G2.mean(1, keepdims=True)
            lab = np.concatenate([np.where("ergo" in LAB[MS[i]], teacher[m2] == t1, np.where("maverick" in LAB[MS[i]], teacher[m2] == t2, False)) for i in idx])
            nul.append(auc(lab, G2.ravel()))
        e[f"em_{cn}_pct"] = float((np.array(nul) < e[f"em_{cn}"]).mean()); e[f"em_{cn}_null"] = [float(np.percentile(nul, 2.5)), float(np.percentile(nul, 97.5))]
    NP[sn] = e
J["noprobe12"] = NP
ST31 = stats(Ys, Yb); NP31 = {}
for sn, F in ST31.items():
    G = dcen(F, [[0, 1, 2], [3, 4, 5]])
    NP31[sn] = dict(raw={s: auc(yL, F[i]) for i, s in enumerate(LL + LU)}, dc={s: auc(yL, G[i]) for i, s in enumerate(LL + LU)})
J["noprobe31"] = NP31

# ---- markdown
f3 = lambda v: "nan" if v != v else f"{v:.3f}"
P("**Cross-recipe transfer (train one cluster, test the other, held-out prompts).** AUC against the test student's own labels, mean over test students. `swap` = only beam/inkling/muse/large items, where the two clusters' labels are exact opposites (style-only probe gives far below 0.5). `perm` = same pipeline with teachers relabelled by a random permutation (mean [min,max] over %d).\n" % a.perms)
P("| feature | direction | in-cluster AUC | test AUC all | test AUC 6 trace teachers | test AUC swap | perm all | perm swap | teacher ranking on test students (* = their core teachers) |"); P("|---|---|---|---|---|---|---|---|---|")
for kind in "abc":
    for dn in ("A->B", "B->A"):
        r = J[f"xfer|{kind}|{dn}"]
        P(f"| {kind} | {dn} | {f3(r['incl'])} | {f3(r['all'])} | {f3(r['trace'])} | {f3(r['swap'])} | {f3(r['perm_all'][0])} [{f3(r['perm_all'][1])},{f3(r['perm_all'][2])}] | {f3(r['perm_swap'][0])} [{f3(r['perm_swap'][1])},{f3(r['perm_swap'][2])}] | {', '.join(r['teacher_order'][:4])} ... {', '.join(r['teacher_order'][-2:])} |")
for dn in ("A->B", "B->A"):
    r = J[f"xfer|a|{dn}"]; P(f"\nBase-model control, raw-activation probe {dn} applied to the BASE model's activations: AUC {f3(r['base_vs_train_core'])} for the training cluster's core teachers, {f3(r['base_vs_test_core'])} for the test cluster's core teachers.")
P("\n**Joint probe with per-teacher intercepts, leave-one-student-out, held-out prompts.** AUC of the feature part w.x for the held-out student (own labels).\n")
P("| feature | " + " | ".join(MS) + " | mean | mean 6 trace teachers | permuted-teacher control (2 runs, mean) |"); P("|---|" + "---|" * (len(MS) + 3))
for kind in "abc":
    r = J[f"loso|{kind}"]; pmn = np.mean([np.mean(list(r[f'perm{i}']['wx'].values())) for i in range(2)])
    P(f"| {kind} | " + " | ".join(f3(r['real']['wx'][s]) for s in MS) + f" | {f3(np.mean(list(r['real']['wx'].values())))} | {f3(np.nanmean(list(r['real']['wx_trace'].values())))} | {f3(pmn)} |")
P("\n**No probe: familiarity statistics on the shift.** Per-student AUC, positives = own teachers' items. `raw` = statistic as is; `dc` = after removing the per-item mean over students (cluster-balanced) and the per-student mean, which removes text style; pct = share of all same-size teacher subsets with a lower dc AUC. `ergo/mav` = within-cluster contrast on ergo and maverick items only.\n")
P("| statistic | raw AUC mean [min,max] | dc AUC mean [min,max] | dc, 6 trace teachers | dc pct mean | ergo/mav cluster A | ergo/mav cluster B |"); P("|---|---|---|---|---|---|---|")
for sn, e in NP.items():
    rw, dc, dt = (np.array(list(e[k].values())) for k in ("raw", "dc", "dc_trace"))
    P(f"| {sn} | {rw.mean():.3f} [{rw.min():.3f},{rw.max():.3f}] | {dc.mean():.3f} [{dc.min():.3f},{dc.max():.3f}] | {np.nanmean(dt):.3f} | {np.mean(list(e['dc_pct'].values())):.2f} | {f3(e['em_A'])} (null {e['em_A_null'][0]:.2f}..{e['em_A_null'][1]:.2f}, pct {e['em_A_pct']:.2f}) | {f3(e['em_B'])} (null {e['em_B_null'][0]:.2f}..{e['em_B_null'][1]:.2f}, pct {e['em_B_pct']:.2f}) |")
P("\n31B, same statistics, positives = large items (unknown-recipe trio scored against the same label for comparison):\n")
P("| statistic | " + " | ".join(f"{s}{'(L)' if s in LL else '(?)'} raw/dc" for s in LL + LU) + " |"); P("|---|" + "---|" * 6)
for sn, e in NP31.items(): P(f"| {sn} | " + " | ".join(f"{e['raw'][s]:.3f}/{e['dc'][s]:.3f}" for s in LL + LU) + " |")
P("\n**Cross-architecture: 12B probes applied to 31B features mapped into 12B space (ridge base-to-base map, held-out prompts).** AUC large items vs the rest. Probe B = trained on 12B cluster B (muse/large positive); probe J = joint style-controlled probe, feature part.\n")
P("| feature | probe | map | d3b3835d(L) | fc7a68f0(L) | f1a05bbd(L) | L mean, 6 trace teachers | 13b7febb(?) | 7713b7e2(?) | bf24beec(?) | 31B base | teacher ranking (L students) |"); P("|---|---|---|---|---|---|---|---|---|---|---|---|")
for kind in "abc":
    for pb in ("B", "J"):
        for mk in ("fit", "shuf", "rand"):
            e = J[f"x31|{kind}|{mk}|{pb}"]
            P(f"| {kind} | {pb} | {mk} | " + " | ".join(f3(e[s]) for s in LL) + f" | {f3(np.mean(list(e['trace'].values())))} | " + " | ".join(f3(e[s]) for s in LU) + f" | {f3(e.get('base', float('nan')))} | {', '.join(e.get('teacher_order', [])[:3])} |")
open(f"{a.out}/fam_{lm}.md", "w").write("\n".join(o) + "\n")
json.dump(J, open(f"{a.out}/fam_{lm}.json", "w"), indent=1, default=float)
print("wrote", f"{a.out}/fam_{lm}.md", f"{time.time() - T0:.0f}s", flush=True)
