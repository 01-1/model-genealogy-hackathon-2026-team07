"""Generic-component removal, block-to-block reliability, joint regression and per-slice tests for the teacher
gradient probes (Adam-like, all capabilities).  CPU only, everything after `gram` is Gram-matrix algebra.

  python gp_generic.py gram   [--procs 16]   -> data/probes/gram_generic.npz
  python gp_generic.py report               -> markdown on stdout

Raw vectors:  S:<id8>          all 21 gemma4-M student deltas (Violet's samples, read-only)
              P:<T>:b1|b2|sum  Adam-like probe from block 1 (data/probes), block 2 (data/probes/ext100), both
                               each block uses its own g2;  sum uses g1 and g2 summed over both blocks
              P:<null>:b1|b2|sum   nulls have one block only: b1/b2 = even/odd-position halves of it (shared g2), sum = all
Buckets: embed, fnorm (final norm), and {attn, mlp, norm} x {lo: layers 0-15, mid: 16-31, hi: 32-47}.
"""
import os, sys
NT = os.environ.get("GP_BLAS_THREADS", "4")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = NT
import argparse, glob, json, time
from itertools import combinations
import numpy as np

W = os.path.expanduser("~/work"); SAMP = f"{W}/weightdelta/samples"
D1 = f"{W}/celene/data/probes"; D2 = f"{D1}/ext100"
CAPS = ["reasoning", "math", "IF", "agentic"]
REAL = [t for t in ["beam", "inkling", "muse", "large", "maverick", "large3", "llama405", "nemotron", "ergo"]
        if os.path.exists(f"{D1}/{t}.meta.json") and os.path.exists(f"{D2}/{t}.meta.json")]
NULL = ["null_cohere", "null_deepseek", "null_gemini", "null_gemini37", "null_gpt41mini", "null_haiku", "null_nova2", "null_sonnet55"]
TRACE_FREE = ["maverick", "large3", "llama405", "null_gemini", "null_gpt41mini", "null_haiku", "null_nova2"]
A, B = "378bfb1c", "d0f25bd6"
SUB = {"A1": ["536a635e", "c7d39256", "5ba3ff6b"], "A2": ["7d6c3686", "9c7723b2", "81ae97f2"], "A3": ["038c3edb", "a39835e0"],
       "A4": ["c6777ca8"], "B1": ["fcc75b6a", "db5bb7db", "e1242b3c"], "B2": ["c65c6abf", "b38a459a"], "B3": ["fa705e29"], "B4": ["7bb2dbb1"]}
TRUTH = {"dA": ["beam", "inkling", "maverick"], "dB": ["muse", "large", "maverick"], "A1": ["ergo"], "A2": ["ergo"], "B1": ["ergo"],
         "B3": ["ergo"], "A4": ["inkling"], "A3": [], "B2": [], "B4": []}
ERG = SUB["A1"] + SUB["A2"] + SUB["B1"] + SUB["B3"]; NON = SUB["A3"] + SUB["A4"] + SUB["B2"] + SUB["B4"]
MYST = SUB["A3"] + SUB["B2"]; OTHER_NO = SUB["A4"] + SUB["B4"]
COPIES = ["9870ba1a", "5ca812ab", "3ebcc2a7"]
STUDENTS = [A, B] + ERG + NON + COPIES
BANDS = ["lo", "mid", "hi"]
BUCKETS = ["embed", "fnorm"] + [f"{m}_{b}" for m in ("attn", "mlp", "norm") for b in BANDS]
CH = 1_000_000


def bucket_of(mt, ly):
    if mt in ("embed", "lm_head"): return "embed"
    if ly is None: return "fnorm"
    m = "norm" if mt == "norm" else "attn" if mt.startswith("attn") else "mlp"
    return f"{m}_{BANDS[min(int(ly) // 16, 2)]}"


def names_all():
    return [f"S:{s}" for s in STUDENTS] + [f"P:{t}:{b}" for t in REAL + NULL for b in ("b1", "b2", "sum")]


# ------------------------------------------------------------------ gram
_G = {}


def _files(d, t, k):
    return [np.load(f"{d}/{t}__{c}.{k}.npy", mmap_mode="r") for c in CAPS if os.path.exists(f"{d}/{t}__{c}.{k}.npy")]


def _init(eps):
    _G["S"] = [np.load(glob.glob(f"{SAMP}/{s}*.npy")[0], mmap_mode="r") for s in STUDENTS]
    _G["R"] = {t: {d: (_files(d, t, "g1"), _files(d, t, "g2")) for d in (D1, D2)} for t in REAL}
    _G["N"] = {t: (_files(D1, t, "g1"), _files(D1, t, "g1a"), _files(D1, t, "g2")) for t in NULL}
    _G["eps"] = eps


def _sl(fs, a, z):
    return sum(np.asarray(v[a:z], dtype=np.float64) for v in fs)


def _chunk(task):
    b, a, z = task
    rows = [np.asarray(v[a:z], dtype=np.float64) for v in _G["S"]]
    eps = _G["eps"]
    for t in REAL:
        g1a, g2a = _sl(_G["R"][t][D1][0], a, z), _sl(_G["R"][t][D1][1], a, z)
        g1b, g2b = _sl(_G["R"][t][D2][0], a, z), _sl(_G["R"][t][D2][1], a, z)
        rows += [-g1a / (np.sqrt(g2a) + eps[t]["b1"]), -g1b / (np.sqrt(g2b) + eps[t]["b2"]),
                 -(g1a + g1b) / (np.sqrt(g2a + g2b) + eps[t]["sum"])]
    for t in NULL:
        g1, g1h, g2 = (_sl(x, a, z) for x in _G["N"][t])
        den = np.sqrt(g2) + eps[t]["sum"]
        rows += [-g1h / den, -(g1 - g1h) / den, -g1 / den]
    X = np.stack(rows)
    return b, X @ X.T


def cmd_gram(a):
    t0 = time.time()
    groups = json.load(open(glob.glob(f"{SAMP}/{A}*.groups.json")[0])); D = groups[-1][2]
    blocks = np.concatenate([np.arange(s, s + 5000) for s in np.linspace(0, D - 5000, 400).astype(np.int64)])

    def med(fs):
        s = np.sqrt(sum(np.asarray(v[blocks], dtype=np.float64) for v in fs)); m = np.median(s)
        return 1e-3 * float(m if m > 0 else np.median(s[s > 0]))
    eps = {}
    for t in REAL:
        f1, f2 = _files(D1, t, "g2"), _files(D2, t, "g2")
        assert f1 and f2, t
        eps[t] = dict(b1=med(f1), b2=med(f2), sum=med(f1 + f2))
    for t in NULL:
        eps[t] = dict(sum=med(_files(D1, t, "g2")))
    names = names_all()
    tasks = [(bucket_of(mt, ly), x, min(o1, x + CH)) for nm, o0, o1, mt, ly in groups for x in range(o0, o1, CH)]
    tasks.sort(key=lambda t: -(t[2] - t[1]))
    G = {b: np.zeros((len(names), len(names))) for b in BUCKETS}
    from multiprocessing import get_context
    with get_context("fork").Pool(a.procs, initializer=_init, initargs=(eps,)) as P:
        for i, (b, g) in enumerate(P.imap_unordered(_chunk, tasks)):
            G[b] += g
    np.savez(f"{D1}/gram_generic.npz", names=np.array(names), real=np.array(REAL), **{"G_" + b: G[b] for b in BUCKETS})
    print("GRAM_DONE", len(names), "vectors", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------ algebra
class Sp:
    def __init__(self, names, G):
        self.names = names; self.ix = {n: i for i, n in enumerate(names)}; self.G = G; self.m = len(names)

    def E(self, n):
        v = np.zeros(self.m); v[self.ix[n]] = 1.0; return v

    def P(self, t, blk="sum"): return self.E(f"P:{t}:{blk}")
    def S(self, h): return self.E(f"S:{h}")
    def dot(self, a, b): return float(a @ self.G @ b)
    def norm(self, a): return np.sqrt(max(self.dot(a, a), 1e-300))
    def unit(self, a): return a / self.norm(a)
    def cos(self, a, b): return self.dot(a, b) / (self.norm(a) * self.norm(b))

    def resid(self, h):
        anc = self.S(A if h in SUB["A1"] + SUB["A2"] + SUB["A3"] + SUB["A4"] else B); s = self.S(h)
        return s - self.dot(s, anc) / self.dot(anc, anc) * anc

    def without(self, U):
        """Same space with span(U) projected out of every vector (U: list of coefficient vectors)."""
        U = np.stack(U); GU = self.G @ U.T; M = U @ GU
        return Sp(self.names, self.G - GU @ np.linalg.pinv(M, rcond=1e-10, hermitian=True) @ GU.T)

    def targets(self):
        r = {h: self.resid(h) for h in ERG + NON}
        T = dict(dA=self.S(A), dB=self.S(B), r=r)
        T["dA-dB"] = self.unit(T["dA"]) - self.unit(T["dB"])
        T["e_pool"] = np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in NON], 0)
        T["m_noergo"] = np.mean([r[h] for h in MYST], 0) - np.mean([r[h] for h in OTHER_NO], 0)
        for k, hs in SUB.items(): T[k] = np.mean([r[h] for h in hs], 0)
        return T


def generic(sp, kind, nulls):
    U = [sp.unit(sp.P(n)) for n in nulls]
    if kind == "mean": return [np.mean(U, 0)]
    if kind == "span": return U
    Um = np.stack(U); w, V = np.linalg.eigh(Um @ sp.G @ Um.T)       # principal directions of the null probes (uncentred)
    return [V[:, -1 - i] @ Um for i in range(int(kind[2:]))]


def auc(sc, pos, neg):
    return float(np.mean([(sc[x] > sc[y]) + 0.5 * (sc[x] == sc[y]) for x in pos for y in neg]))


def stats(sp, t, blk="sum"):
    """All test statistics for one probe (teacher or null) in space sp."""
    T = sp.targets(); p = sp.P(t, blk); r = T["r"]
    sc = {h: sp.cos(r[h], p) for h in ERG + NON}
    e_sc, n_sc = [sc[h] for h in ERG], [sc[h] for h in NON]
    return dict(e_pool=sp.cos(p, T["e_pool"]), contrast=sp.cos(p, T["dA-dB"]), m_noergo=sp.cos(p, T["m_noergo"]),
                ergo_min=min(e_sc), non_max=max(n_sc), gap=min(e_sc) - max(n_sc),
                dprime=(np.mean(e_sc) - np.mean(n_sc)) / np.sqrt(0.5 * (np.var(e_sc, ddof=1) + np.var(n_sc, ddof=1))),
                auc_ergo=auc(sc, ERG, NON), auc_myst=auc(sc, MYST, [h for h in ERG + NON if h not in MYST]),
                myst_mean=np.mean([sc[h] for h in MYST]), otherno_mean=np.mean([sc[h] for h in OTHER_NO]), sc=sc)


def loo_stats(sp, kind, blk="sum"):
    """Leave-one-null-out: for each held-out null j build the generic subspace from the other 7, project it out,
    evaluate every teacher and null j.  Teacher value = mean over j; null values = one per j."""
    tv = {t: [] for t in REAL}; nv = {}
    for j in NULL:
        spj = sp if kind == "none" else sp.without(generic(sp, kind, [n for n in NULL if n != j]))
        for t in REAL: tv[t].append(stats(spj, t, blk))
        nv[j] = stats(spj, j, "sum")
    keys = [k for k in nv[NULL[0]] if k != "sc"]
    tm = {t: {k: float(np.mean([s[k] for s in tv[t]])) for k in keys} for t in REAL}
    for t in REAL: tm[t]["sc"] = {h: float(np.mean([s["sc"][h] for s in tv[t]])) for h in ERG + NON}
    nm = {k: float(np.mean([nv[j][k] for j in NULL])) for k in keys}; ns = {k: float(np.std([nv[j][k] for j in NULL], ddof=1)) for k in keys}
    return tm, nv, nm, ns


def f(x): return f"{x:+.4f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def perm_rank(sc):
    true = sc["beam"] + sc["inkling"] - sc["muse"] - sc["large"]; allst = []
    for plus in combinations(REAL, 2):
        for minus in combinations([t for t in REAL if t not in plus], 2):
            allst.append(sc[plus[0]] + sc[plus[1]] - sc[minus[0]] - sc[minus[1]])
    return true, 1 + sum(x > true + 1e-15 for x in allst), len(allst)


def nnls_gram(Guu, g):
    from scipy.optimize import nnls
    w, V = np.linalg.eigh(Guu); w = np.maximum(w, 1e-12 * w.max())
    L = (V * np.sqrt(w)) @ V.T                      # symmetric square root: Guu = L L
    b = np.linalg.solve(L, g)
    return nnls(L, b)[0]


def cmd_report(a):
    z = np.load(f"{D1}/gram_generic.npz", allow_pickle=True); names = [str(x) for x in z["names"]]
    global REAL
    REAL = [str(x) for x in z["real"]]
    Gb = {b: z["G_" + b] for b in BUCKETS}
    sp = Sp(names, sum(Gb.values())); P = print

    # ============ 0. llama405 in the old tables + block-2 replication (centred on the 9-teacher mean, as before)
    P("### G0. llama405 added; block 1 vs block 2 with the original centred statistics\n")
    P("Adam-like probes, centred on the mean unit probe of the real teachers (nulls on the null mean). Null sd from the 8 full null probes.\n")

    def centred(blk):
        out = {}
        for grp, bk in ((REAL, blk), (NULL, "sum")):
            U = {t: sp.unit(sp.P(t, bk)) for t in grp}; mu = np.mean(list(U.values()), 0)
            for t in grp: out[t] = U[t] - mu
        return out
    T = sp.targets()
    for tgt, lab in (("e_pool", "cos(probe, e_pool)"), ("contrast", "cos(probe, dA_hat - dB_hat)"), ("m_noergo", "cos(probe, m_noergo)")):
        tv = T["dA-dB"] if tgt == "contrast" else T[tgt]; rows = []
        for blk in ("b1", "b2", "sum"):
            c = centred(blk); v = {t: sp.cos(c[t], tv) for t in REAL + NULL}
            nsd = np.std([v[n] for n in NULL], ddof=1); nmu = np.mean([v[n] for n in NULL])
            rows.append([f"{blk} value"] + [f(v[t]) for t in REAL] + [f(nsd)])
            rows.append([f"{blk} z"] + [f"{(v[t] - nmu) / nsd:+.1f}" for t in REAL] + [""])
            if tgt == "contrast":
                tr, rk, n = perm_rank(v); rows.append([f"{blk} true-label rank"] + [f"{rk} of {n}"] + [""] * (len(REAL)))
        P(f"{lab}\n"); P(table(["block", *REAL, "null sd"], rows)); P("")
    P("Uncentred cos(probe, m_noergo), both blocks summed (trace-free probes marked *): " + "; ".join(
        f"{t}{'*' if t in TRACE_FREE else ''} {sp.cos(sp.P(t), T['m_noergo']):+.4f}" for t in REAL + NULL))
    rows = []
    for t in [x for x in ["maverick", "llama405", "large3", "null_gpt41mini", "null_nova2", "null_gemini", "null_haiku"] if x in REAL + NULL]:
        c = centred("sum"); s_raw = stats(sp, t); sc = {h: sp.cos(T["r"][h], c[t]) for h in ERG + NON}
        rows.append([t, f(s_raw["m_noergo"]), f"{s_raw['auc_myst']:.2f}", f(s_raw["myst_mean"]), f(s_raw["otherno_mean"]),
                     f(sp.cos(c[t], T["m_noergo"])), f"{auc(sc, MYST, [h for h in ERG + NON if h not in MYST]):.2f}"])
    P("\nMystery pairs against the trace-free probes (both blocks summed):\n")
    P(table(["probe", "uncentred cos m_noergo", "uncentred AUC12", "mean score mystery 4", "mean score c6777ca8/7bb2dbb1", "centred cos m_noergo", "centred AUC12"], rows))
    P("\nCosine between trace-free probes (uncentred, summed): " + "; ".join(
        f"{x}-{y} {sp.cos(sp.P(x), sp.P(y)):+.3f}" for x, y in combinations([q for q in ["maverick", "llama405", "large3"] if q in REAL], 2)))

    # ============ A. reliability
    P("\n### A. Reliability: cos(block 1 probe, block 2 probe)\n")
    P("For nulls, 'blocks' are the even/odd halves of their single block and share one preconditioner, so their numbers are optimistic.\n")
    spaces = {"raw": sp}
    for kind in ("mean", "pc3", "span"): spaces[kind] = sp.without(generic(sp, kind, NULL))
    rows = []
    for t in REAL:
        rows.append([t] + [f(s.cos(s.P(t, "b1"), s.P(t, "b2"))) for s in spaces.values()])
    for t in NULL:        # leave this null out of the generic subspace
        loo = [sp] + [sp.without(generic(sp, kind, [n for n in NULL if n != t])) for kind in ("mean", "pc3", "span")]
        rows.append([t + " (halves; generic from the other 7)"] + [f(s.cos(s.P(t, "b1"), s.P(t, "b2"))) for s in loo])
    rows.append(["different teachers (mean over pairs)"] + [f(np.mean([s.cos(s.P(t, "b1"), s.P(u, "b2")) for t in REAL for u in REAL if t != u])) for s in spaces.values()])
    rows.append(["different teachers (max over pairs)"] + [f(np.max([s.cos(s.P(t, "b1"), s.P(u, "b2")) for t in REAL for u in REAL if t != u])) for s in spaces.values()])
    P(table(["teacher", "raw", "minus null mean", "minus top-3 null PCs", "minus span of 8 nulls"], rows))
    P("\nFraction of each summed probe's squared norm removed by the projection: " + "; ".join(
        f"{t}: " + "/".join(f"{1 - spaces[k].dot(sp.P(t), sp.P(t)) / sp.dot(sp.P(t), sp.P(t)):.2f}" for k in ("mean", "pc3", "span")) for t in REAL))
    P("Fraction of student vectors removed (mean/pc3/span): " + "; ".join(
        f"{n}: " + "/".join(f"{1 - spaces[k].dot(v, v) / sp.dot(v, v):.4f}" for k in ("mean", "pc3", "span"))
        for n, v in (("dA", T["dA"]), ("dB", T["dB"]), ("e_pool", T["e_pool"]), ("m_noergo", T["m_noergo"]))))
    Um = np.stack([sp.unit(sp.P(n)) for n in NULL]); w = np.linalg.eigvalsh(Um @ sp.G @ Um.T)[::-1]
    P("Eigenvalues of the 8x8 null-probe cosine matrix: " + " ".join(f"{x:.2f}" for x in w))

    # ============ B. generic removal
    P("\n### B. Generic removal by projection (leave-one-null-out), probes = both blocks summed\n")
    res = {k: loo_stats(sp, k) for k in ("none", "mean", "pc3", "span")}
    lab = {"none": "before", "mean": "minus null mean", "pc3": "minus top-3 null PCs", "span": "minus span of nulls"}
    for key, title in (("e_pool", "cos(probe, e_pool)"), ("contrast", "cos(probe, dA_hat - dB_hat)"), ("m_noergo", "cos(probe, m_noergo)")):
        rows = []
        for k in res:
            tm, nv, nm, ns = res[k]
            rows.append([lab[k]] + [f(tm[t][key]) for t in REAL] + [f(nm[key]), f(ns[key])])
            rows.append([lab[k] + " (z)"] + [f"{(tm[t][key] - nm[key]) / ns[key]:+.1f}" for t in REAL] + ["", ""])
            if key == "contrast":
                tr, rk, n = perm_rank({t: tm[t][key] for t in REAL}); rows.append([lab[k] + " true-label rank"] + [f"{rk} of {n}"] + [""] * (len(REAL) + 1))
        P(f"{title}\n"); P(table(["generic removed", *REAL, "null mean", "null sd"], rows)); P("")
    P("Per-student ergo separation with the ergo probe (scores = cos(residual r_s, ergo probe)):\n")
    rows = []
    for k in res:
        tm = res[k][0]["ergo"]; nvals = res[k][1]
        rows.append([lab[k], f(tm["ergo_min"]), f(tm["non_max"]), f(tm["gap"]), f"{tm['dprime']:.1f}", f"{tm['auc_ergo']:.2f}",
                     " ".join(f"{t}:{res[k][0][t]['auc_ergo']:.2f}" for t in REAL if t != "ergo"),
                     f"{np.mean([nvals[j]['auc_ergo'] for j in NULL]):.2f} (max {max(nvals[j]['auc_ergo'] for j in NULL):.2f})"])
    P(table(["generic removed", "lowest ergo student", "highest non-ergo student", "gap", "d'", "AUC ergo probe", "AUC of the other teachers' probes", "AUC of null probes: mean"], rows))
    P("\nPer-student mystery separation (AUC12 = mystery 4 above the other 12) by probe:\n")
    rows = []
    for k in res:
        rows.append([lab[k]] + [f"{res[k][0][t]['auc_myst']:.2f}" for t in REAL] + [" ".join(f"{res[k][1][j]['auc_myst']:.2f}" for j in NULL)])
    P(table(["generic removed", *REAL, "nulls (" + ", ".join(n[5:] for n in NULL) + ")"], rows))

    # ============ C. joint regression
    P("\n### C. Joint regression of student vectors on 9 teacher + 8 null unit probes (both blocks summed)\n")

    def regress(space, blk, lam=0.1):
        regs = REAL + NULL; U = np.stack([space.unit(space.P(t, blk if t in REAL else "sum")) for t in regs]); Guu = U @ space.G @ U.T
        Tg = space.targets(); out = {}
        for n in ["dA", "dB", "A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"]:
            y = space.unit(Tg[n]); g = U @ space.G @ y
            out[n] = dict(cos=g, ols=np.linalg.solve(Guu, g), ridge=np.linalg.solve(Guu + lam * np.eye(len(regs)), g), nnls=nnls_gram(Guu, g),
                          r2=float(g @ np.linalg.solve(Guu, g)))
        return out

    def show(reg, title, brief=False):
        P(title + "\n")
        for meth in ("cos", "ridge", "nnls"):
            rows = []
            for n, o in reg.items():
                if brief and n not in ("dA", "dB"): continue
                b = o[meth][:len(REAL)]; order = [REAL[i] for i in np.argsort(-b)]
                k = max(len(TRUTH[n]), 1)
                rows.append([n, "+".join(TRUTH[n]) or "?"] + [f"{x:+.4f}" for x in b] + [f"{o[meth][len(REAL):].max():+.4f}", ", ".join(order[:k]),
                            (f"{len(set(order[:k]) & set(TRUTH[n]))}/{k}" if TRUTH[n] else "")])
            P({"cos": "Single cosines", "ridge": "Ridge (lambda 0.1 on unit regressors)", "nnls": "Non-negative least squares"}[meth] + "\n")
            P(table(["target", "truth", *REAL, "largest null", "top-k teachers", "hits"], rows)); P("")
        if not brief:
            P("R2 of the unconstrained fit (fraction of target squared norm): " + "; ".join(f"{n} {o['r2']:.5f}" for n, o in reg.items()) + "\n")
        hits = {}
        for meth in ("cos", "ols", "ridge", "nnls"):
            h = tot = 0
            for n, o in reg.items():
                if not TRUTH[n]: continue
                b = o[meth][:len(REAL)]; k = len(TRUTH[n]); h += len(set(REAL[i] for i in np.argsort(-b)[:k]) & set(TRUTH[n])); tot += k
            hits[meth] = (h, tot)
        P("Top-k hits against the key, summed over the 7 targets with known truth: " + "; ".join(f"{m} {h}/{t}" for m, (h, t) in hits.items()) + "\n")
        return hits
    show(regress(sp, "sum"), "All coordinates, no generic removal. Targets are unit vectors; coefficients are in cosine units.")
    show(regress(spaces["mean"], "sum"), "Same after projecting the null-mean direction out of probes and students.")

    # ============ D. slices
    P("\n### D. Where the signal lives: module type and layer band (slices chosen on block 1, reported on block 2)\n")
    mods = {"attn": ["attn_lo", "attn_mid", "attn_hi"], "mlp": ["mlp_lo", "mlp_mid", "mlp_hi"], "norm": ["norm_lo", "norm_mid", "norm_hi", "fnorm"], "embed": ["embed"]}
    bands = {b: [f"{m}_{b}" for m in ("attn", "mlp", "norm")] for b in BANDS}
    slices = {"all": BUCKETS, **mods, **{f"layers {k}": v for k, v in bands.items()}, **{f"{m}_{b}": [f"{m}_{b}"] for m in ("attn", "mlp") for b in BANDS}}
    P("Share of squared norm by slice: " + "; ".join(
        f"{nm}: " + " ".join(f"{k}={float(v @ sum(Gb[b] for b in bs) @ v) / sp.dot(v, v):.2f}" for k, bs in slices.items() if k != "all")
        for nm, v in (("dA", T["dA"]), ("e_pool", T["e_pool"]), ("ergo probe", sp.P("ergo")), ("mean null probe", np.mean([sp.unit(sp.P(n)) for n in NULL], 0)))))
    P("")

    def slice_stats(bs, blk):
        s = Sp(names, sum(Gb[b] for b in bs)); out = {}
        for mode in ("centred", "minus null mean"):
            if mode == "centred":
                U = {t: s.unit(s.P(t, blk)) for t in REAL}; mu = np.mean(list(U.values()), 0); pr = {t: U[t] - mu for t in REAL}
                Un = {t: s.unit(s.P(t)) for t in NULL}; mun = np.mean(list(Un.values()), 0); pr.update({t: Un[t] - mun for t in NULL}); Tg = s.targets()
                e = {t: s.cos(pr[t], Tg["e_pool"]) for t in REAL + NULL}; c = {t: s.cos(pr[t], Tg["dA-dB"]) for t in REAL + NULL}
            else:
                e, c = {}, {}
                for j in NULL:
                    sj = s.without(generic(s, "mean", [n for n in NULL if n != j])); Tg = sj.targets()
                    for t in REAL:
                        e.setdefault(t, []).append(sj.cos(sj.P(t, blk), Tg["e_pool"])); c.setdefault(t, []).append(sj.cos(sj.P(t, blk), Tg["dA-dB"]))
                    e[j] = sj.cos(sj.P(j), Tg["e_pool"]); c[j] = sj.cos(sj.P(j), Tg["dA-dB"])
                for t in REAL: e[t] = float(np.mean(e[t])); c[t] = float(np.mean(c[t]))
            en, cn = [e[n] for n in NULL], [c[n] for n in NULL]
            tr, rk, n = perm_rank(c)
            out[mode] = dict(ergo=e["ergo"], ergo_z=(e["ergo"] - np.mean(en)) / np.std(en, ddof=1),
                             ergo_margin=e["ergo"] - max(e[t] for t in REAL if t != "ergo"),
                             stat=tr, stat_z=tr / (2 * np.std(cn, ddof=1)), rank=rk, nperm=n, signs=sum([c["beam"] > 0, c["inkling"] > 0, c["muse"] < 0, c["large"] < 0]))
        return out
    S1 = {k: slice_stats(bs, "b1") for k, bs in slices.items()}; S2 = {k: slice_stats(bs, "b2") for k, bs in slices.items()}
    for mode in ("centred", "minus null mean"):
        rows = []
        for k in slices:
            a1, a2 = S1[k][mode], S2[k][mode]
            rows.append([k, f(a1["ergo"]), f"{a1['ergo_z']:+.1f}", f(a2["ergo"]), f"{a2['ergo_z']:+.1f}",
                         f(a1["stat"]), f"{a1['stat_z']:+.1f}", f"{a1['rank']}", f"{a1['signs']}/4",
                         f(a2["stat"]), f"{a2['stat_z']:+.1f}", f"{a2['rank']}", f"{a2['signs']}/4"])
        P(f"Probes: {mode}. 'contrast' = beam + inkling - muse - large on cos(probe, dA_hat - dB_hat); its z divides by 2 x null sd; rank is among {S1['all'][mode]['nperm']} two-vs-two labellings of the 9 teachers.\n")
        P(table(["slice", "b1 ergo vs e_pool", "b1 z", "b2 ergo vs e_pool", "b2 z", "b1 contrast", "b1 z", "b1 rank", "b1 signs", "b2 contrast", "b2 z", "b2 rank", "b2 signs"], rows)); P("")
        cand = [k for k in slices if k != "all"]
        be = max(cand, key=lambda k: S1[k][mode]["ergo_z"]); bc = max(cand, key=lambda k: S1[k][mode]["stat_z"])
        P(f"Selected on block 1 ({mode}): best slice for ergo = {be} (block 2 z {S2[be][mode]['ergo_z']:+.1f} vs all-coordinates block 2 z {S2['all'][mode]['ergo_z']:+.1f}); "
          f"best slice for the contrast = {bc} (block 2 z {S2[bc][mode]['stat_z']:+.1f}, rank {S2[bc][mode]['rank']}, vs all-coordinates block 2 z {S2['all'][mode]['stat_z']:+.1f}, rank {S2['all'][mode]['rank']}).\n")
    # regression restricted to the slices picked on block 1, evaluated with block-2 probes
    cand = [k for k in slices if k != "all"]
    bc = max(cand, key=lambda k: S1[k]["centred"]["stat_z"]); be = max(cand, key=lambda k: S1[k]["centred"]["ergo_z"])
    h_all = show(regress(sp, "b2"), "Regression with block-2 probes only, all coordinates (reference for the slice comparison; only the two anchors shown).", brief=True)
    for k in dict.fromkeys([bc, be]):
        show(regress(Sp(names, sum(Gb[b] for b in slices[k])), "b2"), f"Regression with block-2 probes only, restricted to slice '{k}' (picked on block 1; only the two anchors shown).", brief=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gram", "report"]); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    cmd_gram(a) if a.cmd == "gram" else cmd_report(a)
