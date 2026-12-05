"""Cross-architecture rotation test ("Plato's Key"): can a distillation-induced representation shift
in Gemma-12B students be carried into Gemma-31B space by one linear map fitted on the two BASE models?

Usage (node, CPU): OMP_NUM_THREADS=16 clsenv/bin/python mg/rot_test.py [--folds 4] [--seed 0] [--tag x]
Reads data/acts/<hash>.npz, writes data/rot/rot_results<tag>.npz/.json and data/rot/rot_tables<tag>.md.
If the 12B base activations are missing, falls back to a PROXY base (mean of the 12B students), in which
case 12B shifts are family-mean-centred by construction (only the 'centred' rows are meaningful).
"""
import argparse
import glob
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "16")
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=""); ap.add_argument("--acts", default="/home/team07/work/celene/data/acts")
ap.add_argument("--out", default="/home/team07/work/celene/data/rot")
ap.add_argument("--zscore", action="store_true", help="divide every dimension by the base model's std over items")
ap.add_argument("--matched", action="store_true", help="prefer data/rot/acts1786/ (re-extracted on the original 1786-item set, identical batching)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.time()

M_BASE, L_BASE = "1332faaf", "f1321ca9"
M_LARGE = ["d0f25bd6", "3ebcc2a7", "5ca812ab", "fcc75b6a", "b38a459a", "c65c6abf"]
M_NOLARGE = ["378bfb1c", "5ba3ff6b", "a39835e0", "c6777ca8"]
L_LARGE = ["d3b3835d", "fc7a68f0", "f1a05bbd"]
L_UNK = ["13b7febb", "7713b7e2", "bf24beec"]
LAYERS = [("L12", "L15"), ("L24", "L30"), ("L36", "L45")]
ALPHAS = [1e-3, 1e-2, 1e-1]
KS = [128, 256, 512]


def load(h):
    g = (glob.glob(f"{a.out}/acts1786/{h}*.npz") if a.matched else []) or glob.glob(f"{a.acts}/{h}*.npz")
    if not g: return None
    z = np.load(g[0]); return {k: z[k] for k in z.files}


ref = load(L_BASE); keys = [str(k) for k in ref["keys"]]; N = len(keys)


def aligned(h):
    d = load(h)
    if d is None: return None
    pos = {str(k): i for i, k in enumerate(d["keys"])}
    assert set(keys) <= set(pos), f"{h}: reference keys missing"  # later extractions have 33 extra items (teacher files grew)
    ix = np.array([pos[k] for k in keys])
    return {k: v[ix] for k, v in d.items() if k != "keys"}


Lb = aligned(L_BASE); Mb = aligned(M_BASE)
PROXY = Mb is None
Ls = L_LARGE + L_UNK
Ms = [m for m in M_LARGE + M_NOLARGE if glob.glob(f"{a.acts}/{m}*.npz")]
missing = [m for m in M_LARGE + M_NOLARGE if m not in Ms]
Ld = {s: aligned(s) for s in Ls}; Md = {s: aligned(s) for s in Ms}
print("12B students", Ms, "missing", missing, "proxy-base", PROXY, flush=True)
iML = [Ms.index(m) for m in M_LARGE if m in Ms]; iMN = [Ms.index(m) for m in M_NOLARGE if m in Ms]
iLL = [Ls.index(s) for s in L_LARGE]; iLU = [Ls.index(s) for s in L_UNK]
nm, nl = len(Ms), len(Ls)

teacher = np.array([k.split("|")[0] for k in keys]); cap = np.array([k.split("|")[1] for k in keys])
prompt = np.array([k.split("|", 1)[1] for k in keys])
up, pid = np.unique(prompt, return_inverse=True)
rng = np.random.default_rng(a.seed)
fold_of_prompt = rng.permutation(len(up)) % a.folds
fold = fold_of_prompt[pid]
SUB = {"all": np.ones(N, bool), "large": teacher == "large", "large3": teacher == "large3",
       "other": ~np.isin(teacher, ["large", "large3"])}
for c in sorted(set(cap)): SUB["cap:" + c] = cap == c


def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def percos(Mh, Lh):  # (nm,n,p),(nl,n,p) -> (nm,nl,n)
    return np.matmul(nrm(Mh).transpose(1, 0, 2), nrm(Lh).transpose(1, 2, 0)).transpose(1, 2, 0)


def meancos(Mh, Lh, mask):  # cosine of item-averaged vectors -> (nm,nl)
    return nrm(Mh[:, mask].mean(1)) @ nrm(Lh[:, mask].mean(1)).T


def rand_orth(n, m, r):  # n x m with orthonormal columns (n >= m)
    q, rr = np.linalg.qr(r.standard_normal((n, m)).astype(np.float32)); return q * np.sign(np.diag(rr))


RES, QUAL, WITHIN, CAPT = {}, {}, {}, {}
for lm, ll in LAYERS:
    tl = time.time()
    Yb = Lb[ll].astype(np.float32)
    Mst = np.stack([Md[s][lm] for s in Ms]).astype(np.float32); Lst = np.stack([Ld[s][ll] for s in Ls]).astype(np.float32)
    Xb = Mst.mean(0) if PROXY else Mb[lm].astype(np.float32)
    if a.zscore:  # per-dimension scaling by the base model's std over items (tames the few massive-norm dims)
        sx, sy = Xb.std(0) + 1e-6, Yb.std(0) + 1e-6
        Xb, Mst, Yb, Lst = Xb / sx, Mst / sx, Yb / sy, Lst / sy
    DM = Mst - Xb; DL = Lst - Yb
    dm, dl = Xb.shape[1], Yb.shape[1]
    # within-family reference (no map), all items
    WITHIN[lm] = dict(MM=percos(DM, DM).mean(2), MMc=percos(DM - DM.mean(0), DM - DM.mean(0)).mean(2))
    WITHIN[ll] = dict(LL=percos(DL, DL).mean(2), LLc=percos(DL - DL.mean(0), DL - DL.mean(0)).mean(2))
    WITHIN[lm]["relnorm"] = (np.linalg.norm(DM, axis=2) / np.linalg.norm(Xb, axis=1)).mean(1)
    WITHIN[ll]["relnorm"] = (np.linalg.norm(DL, axis=2) / np.linalg.norm(Yb, axis=1)).mean(1)
    res = {}; qual = {}; capt = {}
    Rrand = rand_orth(dl, dm, np.random.default_rng(a.seed + 7))  # dl x dm

    def record(name, Mh, Lh, te, mis_perm):
        r = res.setdefault(name, dict(per=np.zeros((2, nm, nl, N), np.float32), mean={s: np.zeros((2, nm, nl)) for s in SUB},
                                      mis=np.zeros((2, nm, nl))))
        for c, (A_, B_) in enumerate([(Mh, Lh), (Mh - Mh.mean(0), Lh - Lh.mean(0))]):
            r["per"][c][:, :, te] = percos(A_, B_)
            r["mis"][c] += percos(A_, B_[:, mis_perm]).mean(2) / a.folds
            for s, msk in SUB.items():
                r["mean"][s][c] += meancos(A_, B_, msk[te]) / a.folds

    def q(name, pred, true):  # held-out alignment quality of mapped base activations (centred by train mean)
        d = qual.setdefault(name, dict(r2=0.0, cos=0.0))
        d["r2"] += (1 - ((pred - true) ** 2).sum() / (true ** 2).sum()) / a.folds
        d["cos"] += float((nrm(pred) * nrm(true)).sum(1).mean()) / a.folds

    for f in range(a.folds):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]; ntr = len(tr)
        r = np.random.default_rng(a.seed * 100 + f)
        mis_perm = r.permutation(len(te))
        perm = r.permutation(ntr)
        permcap = np.arange(ntr)
        for c in sorted(set(cap)):  # sorted: keeps the control draws reproducible across processes
            ii = np.where(cap[tr] == c)[0]; permcap[ii] = ii[r.permutation(len(ii))]
        PERMS = {"fit": np.arange(ntr), "shuf": perm, "shufcap": permcap}
        mux, muy = Xb[tr].mean(0), Yb[tr].mean(0)
        Xc, Yc = Xb[tr] - mux, Yb[tr] - muy
        Xt, Yt = Xb[te] - mux, Yb[te] - muy
        K = (Xc @ Xc.T).astype(np.float64); Ky = (Yc @ Yc.T).astype(np.float64)
        e, V = np.linalg.eigh(K); e, V = e[::-1].clip(1e-9), V[:, ::-1]
        ey, Vy = np.linalg.eigh(Ky); ey, Vy = ey[::-1].clip(1e-9), Vy[:, ::-1]
        DMt, DLt = DM[:, te], DL[:, te]
        G = DMt @ Xc.T; H = DLt @ Yc.T; Kt = Xt @ Xc.T; Ht = Yt @ Yc.T  # dual coordinates
        # (a) ridge, dual form: W = Xc^T (K + lam I)^-1 Yc
        for al in ALPHAS:
            lam = al * e.mean()
            for pn, p in PERMS.items():
                Adual = ((V / (e + lam)) @ (V.T @ Yc[p].astype(np.float64))).astype(np.float32)
                record(f"ridge_a{al:g}|{pn}", G @ Adual, DLt, te, mis_perm)
                q(f"ridge_a{al:g}|{pn}", Kt @ Adual, Yt)
        record("ridge|rand", DMt @ Rrand.T, DLt, te, mis_perm); q("ridge|rand", Xt @ Rrand.T, Yt)
        # (b) orthogonal Procrustes between top-k PCA score spaces (plain and whitened)
        for k in KS:
            Ux, Sx = V[:, :k], np.sqrt(e[:k]); Uy, Sy = Vy[:, :k], np.sqrt(ey[:k])
            Qr = rand_orth(k, k, r).astype(np.float64)
            for wn, (px, py) in {"proc": (Ux / Sx, Uy / Sy), "procw": (Ux / Sx ** 2, Uy / Sy ** 2)}.items():
                A_ = K @ px; B_ = Ky @ py  # train scores
                gM = (G.astype(np.float64) @ px); hL = (H.astype(np.float64) @ py).astype(np.float32)
                bx = Kt.astype(np.float64) @ px; by = Ht.astype(np.float64) @ py
                for pn, p in list(PERMS.items()) + [("rand", None)]:
                    if p is None: Q = Qr
                    else:
                        u, _, vt = np.linalg.svd(A_.T @ B_[p], full_matrices=False); Q = u @ vt
                    record(f"{wn}{k}|{pn}", (gM @ Q).astype(np.float32), hL, te, mis_perm)
                    q(f"{wn}{k}|{pn}", bx @ Q, by)
            # fraction of squared norm captured by the top-k base-PCA subspace (held-out)
            c_ = capt.setdefault(k, dict(baseX=0.0, baseY=0.0, shiftM=0.0, shiftL=0.0))
            c_["baseX"] += float(((Kt.astype(np.float64) @ (Ux / Sx)) ** 2).sum() / (Xt.astype(np.float64) ** 2).sum()) / a.folds
            c_["baseY"] += float(((Ht.astype(np.float64) @ (Uy / Sy)) ** 2).sum() / (Yt.astype(np.float64) ** 2).sum()) / a.folds
            c_["shiftM"] += float(((G.astype(np.float64) @ (Ux / Sx)) ** 2).sum() / (DMt.astype(np.float64) ** 2).sum()) / a.folds
            c_["shiftL"] += float(((H.astype(np.float64) @ (Uy / Sy)) ** 2).sum() / (DLt.astype(np.float64) ** 2).sum()) / a.folds
        print(f"{lm}->{ll} fold {f} done {time.time() - tl:.0f}s", flush=True)
    RES[lm] = res; QUAL[lm] = qual; CAPT[lm] = capt

# ---------------------------------------------------------------- summaries
def gstats(mat):
    d = dict(withL=mat[iML][:, iLL].mean(), noL=mat[iMN][:, iLL].mean() if iMN else np.nan,
             unk_withL=mat[iML][:, iLU].mean(), unk_noL=mat[iMN][:, iLU].mean() if iMN else np.nan)
    d["gap"] = d["withL"] - d["noL"]; d["unk_gap"] = d["unk_withL"] - d["unk_noL"]
    mates = [Ms.index(x) for x in ["d0f25bd6", "3ebcc2a7", "5ca812ab"]]
    d["ergo_fcc"] = mat[Ms.index("fcc75b6a"), iLU].mean() - mat[mates][:, iLU].mean()
    d["ergo_5ba"] = mat[Ms.index("5ba3ff6b"), iLU].mean() - mat[Ms.index("378bfb1c"), iLU].mean() if "378bfb1c" in Ms else np.nan
    d["unk_other"] = mat[[Ms.index(x) for x in ["b38a459a", "c65c6abf"]]][:, iLU].mean() - mat[mates][:, iLU].mean()
    d["unk_a39"] = mat[Ms.index("a39835e0"), iLU].mean() - mat[Ms.index("378bfb1c"), iLU].mean() if "378bfb1c" in Ms else np.nan
    return {k: float(v) for k, v in d.items()}


def boot_gap(per, mask, cols, B=2000, seed=1):  # prompt-level bootstrap CI of the with-large minus no-large gap
    if not iMN: return (np.nan, np.nan)
    g = per[iML][:, cols].mean((0, 1)) - per[iMN][:, cols].mean((0, 1))
    s = np.bincount(pid[mask], weights=g[mask], minlength=len(up)); c = np.bincount(pid[mask], minlength=len(up))
    r = np.random.default_rng(seed); ix = r.integers(0, len(up), (B, len(up)))
    v = s[ix].sum(1) / np.maximum(c[ix].sum(1), 1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


SUMM = {}
for lm, res in RES.items():
    for name, r in res.items():
        for c in (0, 1):
            for s, msk in SUB.items():
                e = dict(per=gstats(r["per"][c][:, :, msk].mean(2)), mean=gstats(r["mean"][s][c]))
                if s in ("all", "large", "large3", "other"):
                    e["per_gap_ci"] = boot_gap(r["per"][c], msk, iLL); e["per_unkgap_ci"] = boot_gap(r["per"][c], msk, iLU)
                if s == "all": e["mis"] = gstats(r["mis"][c])
                SUMM[f"{lm}|{name}|{'cen' if c else 'raw'}|{s}"] = e

json.dump(dict(summ=SUMM, qual=QUAL, capt={k: {str(kk): vv for kk, vv in v.items()} for k, v in CAPT.items()}, Ms=Ms, Ls=Ls,
               proxy=PROXY, missing=missing, folds=a.folds, seed=a.seed,
               within={k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in WITHIN.items()}),
          open(f"{a.out}/rot_results{a.tag}.json", "w"), indent=1, default=float)
np.savez_compressed(f"{a.out}/rot_results{a.tag}.npz", keys=np.array(keys), Ms=np.array(Ms), Ls=np.array(Ls),
                    **{f"{lm}|{n}|per": r["per"].mean(3) for lm, res in RES.items() for n, r in res.items()},
                    **{f"{lm}|{n}|mean": r["mean"]["all"] for lm, res in RES.items() for n, r in res.items()},
                    **{f"{lm}|{n}|items": r["per"] for lm, res in RES.items() for n, r in res.items() if n.endswith("|fit") and ("ridge_a0.01" in n or "proc256" in n)})

# ---------------------------------------------------------------- markdown tables
o = []
P = o.append
P(f"# Rotation test tables (zscore={a.zscore}, folds={a.folds}, seed={a.seed}, proxy 12B base={PROXY}, missing 12B students={missing})\n")
P("## 1. Held-out alignment quality of the base->base map (centred by train mean)\n")
P("| depth | method | R2 fit | cos fit | R2 shuf | R2 shufcap | R2 rand |"); P("|---|---|---|---|---|---|---|")
for lm, ll in LAYERS:
    names = sorted({n.split("|")[0] for n in QUAL[lm] if n != "ridge|rand"})
    for n in names:
        g = lambda v, f="r2": QUAL[lm].get(f"{n}|{v}", QUAL[lm].get("ridge|rand") if v == "rand" else None)
        rr = g("rand")
        P(f"| {lm}->{ll} | {n} | {g('fit')['r2']:.3f} | {g('fit')['cos']:.3f} | {g('shuf')['r2']:.3f} | {g('shufcap')['r2']:.3f} | {rr['r2']:.3f} |")
P("\nFraction of held-out squared norm inside the top-k base-PCA subspace (base acts and student shifts):\n")
P("| depth | k | 12B base | 31B base | 12B shifts | 31B shifts |"); P("|---|---|---|---|---|---|")
for lm, ll in LAYERS:
    for k in KS:
        c = CAPT[lm][k]; P(f"| {lm}->{ll} | {k} | {c['baseX']:.3f} | {c['baseY']:.3f} | {c['shiftM']:.3f} | {c['shiftL']:.3f} |")


def row(lm, name, cen, s, metric):
    e = SUMM[f"{lm}|{name}|{cen}|{s}"]; g = e[metric]
    ci = f" [{e['per_gap_ci'][0]:+.3f},{e['per_gap_ci'][1]:+.3f}]" if metric == "per" and "per_gap_ci" in e else ""
    return g, ci


for metric, title in [("per", "mean per-item cosine"), ("mean", "cosine of item-averaged shifts")]:
    for cen in ("raw", "cen"):
        if PROXY and cen == "raw": continue
        P(f"\n## 2. Prediction test, {title}, {'family-mean removed' if cen == 'cen' else 'raw shifts'}\n")
        P("31B large-only students vs mapped 12B students. gap = with-large minus without-large. Controls: same statistic with a random orthogonal map, with R fitted on shuffled item pairs, on pairs shuffled within capability.\n")
        P("| depth | method | with-large | no-large | gap (95% CI over prompts) | gap rand | gap shuf | gap shufcap |" + (" gap mismatched items |" if metric == "per" else ""))
        P("|---|---|---|---|---|---|---|---|" + ("---|" if metric == "per" else ""))
        for lm, ll in LAYERS:
            for n in sorted({n.split("|")[0] for n in RES[lm] if n != "ridge|rand"}):
                g, ci = row(lm, f"{n}|fit", cen, "all", metric)
                rn = "ridge|rand" if n.startswith("ridge") else f"{n}|rand"
                x = [row(lm, v, cen, "all", metric)[0]["gap"] for v in (rn, f"{n}|shuf", f"{n}|shufcap")]
                extra = f" {SUMM[f'{lm}|{n}|fit|{cen}|all']['mis']['gap']:+.4f} |" if metric == "per" else ""
                P(f"| {lm}->{ll} | {n} | {g['withL']:+.4f} | {g['noL']:+.4f} | {g['gap']:+.4f}{ci} | {x[0]:+.4f} | {x[1]:+.4f} | {x[2]:+.4f} |{extra}")

for cen in ("raw", "cen"):
    if PROXY and cen == "raw": continue
    P(f"\n## 3. Unknown 31B recipe (13b7febb, 7713b7e2, bf24beec), {'family-mean removed' if cen == 'cen' else 'raw shifts'}\n")
    P("per-item cosine / item-averaged cosine. ergo contrasts: fcc75b6a minus its recipe-mates (d0f25bd6, 3ebcc2a7, 5ca812ab); 5ba3ff6b minus 378bfb1c. 'unk-piece' = (b38a459a, c65c6abf) minus recipe-mates; a39835e0 minus 378bfb1c.\n")
    P("| depth | method | to with-large | to no-large | gap [CI] | gap rand | ergo(fcc) | ergo(5ba) | unk-piece(b38,c65) | unk-piece(a39) |"); P("|---|---|---|---|---|---|---|---|---|---|")
    for lm, ll in LAYERS:
        for n in sorted({n.split("|")[0] for n in RES[lm] if n != "ridge|rand"}):
            e = SUMM[f"{lm}|{n}|fit|{cen}|all"]; p, m = e["per"], e["mean"]
            rn = "ridge|rand" if n.startswith("ridge") else f"{n}|rand"; er = SUMM[f"{lm}|{rn}|{cen}|all"]
            P(f"| {lm}->{ll} | {n} | {p['unk_withL']:+.4f} / {m['unk_withL']:+.3f} | {p['unk_noL']:+.4f} / {m['unk_noL']:+.3f} | {p['unk_gap']:+.4f} [{e['per_unkgap_ci'][0]:+.3f},{e['per_unkgap_ci'][1]:+.3f}] / {m['unk_gap']:+.3f} | {er['per']['unk_gap']:+.4f} / {er['mean']['unk_gap']:+.3f} | {p['ergo_fcc']:+.4f} / {m['ergo_fcc']:+.3f} | {p['ergo_5ba']:+.4f} / {m['ergo_5ba']:+.3f} | {p['unk_other']:+.4f} / {m['unk_other']:+.3f} | {p['unk_a39']:+.4f} / {m['unk_a39']:+.3f} |")

P("\n## 4. Secondary: gap (with-large minus no-large, 31B large-only students) by whose text the item is\n")
P("per-item cosine gap [CI] / item-averaged cosine gap\n")
for cen in ("raw", "cen"):
    if PROXY and cen == "raw": continue
    P(f"\n{'Family-mean removed' if cen == 'cen' else 'Raw shifts'}:\n")
    P("| depth | method | teacher=large (n=%d) | teacher=large3 (n=%d) | other teachers (n=%d) |" % (SUB["large"].sum(), SUB["large3"].sum(), SUB["other"].sum())); P("|---|---|---|---|---|")
    for lm, ll in LAYERS:
        for n in sorted({n.split("|")[0] for n in RES[lm] if n != "ridge|rand"}):
            cells = []
            for s in ("large", "large3", "other"):
                e = SUMM[f"{lm}|{n}|fit|{cen}|{s}"]
                cells.append(f"{e['per']['gap']:+.4f} [{e['per_gap_ci'][0]:+.3f},{e['per_gap_ci'][1]:+.3f}] / {e['mean']['gap']:+.3f}")
            P(f"| {lm}->{ll} | {n} | " + " | ".join(cells) + " |")


def mat(title, Mx, rows, cols, fmt="{:+.3f}"):
    P(f"\n{title}\n"); P("| | " + " | ".join(cols) + " |"); P("|---|" + "---|" * len(cols))
    for i, rname in enumerate(rows): P(f"| {rname} | " + " | ".join(fmt.format(v) for v in Mx[i]) + " |")


tagM = [m + ("(+L)" if m in M_LARGE else "(-L)") for m in Ms]; tagL = [s + ("(L)" if s in L_LARGE else "(?)") for s in Ls]
P("\n## 5. Full 12B-student x 31B-student matrices (rows: mapped 12B, +L contains large; cols: 31B, L = large only, ? = unknown recipe)")
for lm, ll in LAYERS:
    for n in ("ridge_a0.01", "proc256"):
        r = RES[lm][f"{n}|fit"]
        for c, cn in ((0, "raw"), (1, "family-mean removed")):
            if PROXY and c == 0: continue
            mat(f"**{lm}->{ll}, {n}, {cn}: mean per-item cosine**", r["per"][c].mean(2), tagM, tagL)
            mat(f"**{lm}->{ll}, {n}, {cn}: cosine of item-averaged shifts**", r["mean"]["all"][c], tagM, tagL)
P("\n## 6. Within-family reference (no map): mean per-item cosine between students' shifts, and shift size")
for lm, ll in LAYERS:
    if not PROXY: mat(f"**12B {lm} raw**", WITHIN[lm]["MM"], tagM, tagM, "{:+.2f}")
    mat(f"**12B {lm} family-mean removed**", WITHIN[lm]["MMc"], tagM, tagM, "{:+.2f}")
    mat(f"**31B {ll} raw**", WITHIN[ll]["LL"], tagL, tagL, "{:+.2f}")
    mat(f"**31B {ll} family-mean removed**", WITHIN[ll]["LLc"], tagL, tagL, "{:+.2f}")
    P(f"\nrelative shift norm |D|/|base act|: 12B {lm}: " + ", ".join(f"{m}={v:.3f}" for m, v in zip(Ms, WITHIN[lm]["relnorm"])) +
      f"; 31B {ll}: " + ", ".join(f"{m}={v:.3f}" for m, v in zip(Ls, WITHIN[ll]["relnorm"])))
open(f"{a.out}/rot_tables{a.tag}.md", "w").write("\n".join(o) + "\n")
print("wrote", f"{a.out}/rot_tables{a.tag}.md", f"{time.time() - T0:.0f}s", flush=True)
