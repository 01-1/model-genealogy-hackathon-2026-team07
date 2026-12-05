"""Compare teacher gradient probes (grad_probe.py) with student weight deltas (gemma4-M). CPU only.

  python grad_probe_analysis.py gram   <probe_dir> [--procs 12]   -> <probe_dir>/gram_probes.npz
  python grad_probe_analysis.py report <probe_dir>                -> markdown tables on stdout

`gram` builds every raw vector chunk by chunk (mmap) and accumulates one Gram matrix per module bucket
(embed / norm / attn / mlp).  Every quantity in the report (residuals, ergo direction, centering, cosines) is a linear
combination of raw vectors, so `report` is pure coefficient algebra on the Gram matrix and runs in a second.

Raw vectors:  S:<id8>            student delta sample (Violet's ~/work/weightdelta/samples, read-only)
              sgd:<T>:<cap>      -g1
              adam:<T>:<cap>     -g1 / (sqrt(g2) + eps),  eps = 1e-3 * median sqrt(g2)
              adam:<T>:all       -(sum_cap g1) / (sqrt(sum_cap g2) + eps)
              sgdA:<T>:all, adamA:<T>:all     same from the even-position half of the examples (half B = all - A;
                                              the Adam preconditioner is the full-data g2 for both halves)
              flip_sgd:<T>, flip_adam:<T>     the all-cap direction with a fixed random sign per coordinate
"""
import os, sys
NT = os.environ.get("GP_BLAS_THREADS", "4")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = NT
import argparse, glob, json, time
import numpy as np

W = os.path.expanduser("~/work")
SAMP = f"{W}/weightdelta/samples"
CAPS = ["reasoning", "math", "IF", "agentic"]
BUCKETS = ["embed", "norm", "attn", "mlp"]
A, B = "378bfb1c", "d0f25bd6"
CL_A = {"ergo": ["536a635e", "c7d39256", "5ba3ff6b", "7d6c3686", "9c7723b2", "81ae97f2"], "no": ["038c3edb", "a39835e0", "c6777ca8"]}
CL_B = {"ergo": ["fcc75b6a", "db5bb7db", "e1242b3c", "fa705e29"], "no": ["c65c6abf", "b38a459a", "7bb2dbb1"]}
MYST = ["038c3edb", "a39835e0", "c65c6abf", "b38a459a"]
OTHER_NO = ["c6777ca8", "7bb2dbb1"]
STUDENTS = [A, B] + CL_A["ergo"] + CL_A["no"] + CL_B["ergo"] + CL_B["no"]
KEY = {"beam": "A", "inkling": "A", "muse": "B", "large": "B", "maverick": "A+B"}
ORDER = ["beam", "inkling", "muse", "large", "maverick", "large3", "nemotron", "ergo"]
CH = 1_000_000


def bucket_of(mt):
    return "embed" if mt in ("embed", "lm_head") else "norm" if mt == "norm" else "attn" if mt.startswith("attn") else "mlp"


def teachers_in(d):
    ts = sorted(os.path.basename(f)[:-10] for f in glob.glob(f"{d}/*.meta.json"))
    return [t for t in ORDER if t in ts] + [t for t in ts if t not in ORDER]


def raw_names(teachers):
    n = [f"S:{s}" for s in STUDENTS]
    for t in teachers:
        n += [f"sgd:{t}:{c}" for c in CAPS] + [f"adam:{t}:{c}" for c in CAPS]
        n += [f"adam:{t}:all", f"sgdA:{t}:all", f"adamA:{t}:all", f"flip_sgd:{t}", f"flip_adam:{t}"]
    return n


# ------------------------------------------------------------------ gram
_G = {}


def _init(dirs, teachers, eps):
    d = dirs[0]
    _G["S"] = [np.load(glob.glob(f"{SAMP}/{s}*.npy")[0], mmap_mode="r") for s in STUDENTS]
    _G["P"] = {t: {c: [[np.load(f"{x}/{t}__{c}.{k}.npy", mmap_mode="r") for x in dirs if os.path.exists(f"{x}/{t}__{c}.{k}.npy")]
                       for k in ("g1", "g1a", "g2")] for c in CAPS} for t in teachers}
    _G["sign"] = np.load(f"{d}/_sign.npy", mmap_mode="r")
    _G["eps"] = eps; _G["teachers"] = teachers


def _chunk(task):
    b, a, z = task
    rows = [np.asarray(v[a:z], dtype=np.float64) for v in _G["S"]]
    sg = np.asarray(_G["sign"][a:z], dtype=np.float64)
    for t in _G["teachers"]:
        P, eps = _G["P"][t], _G["eps"][t]
        g1 = [sum(np.asarray(v[a:z], dtype=np.float64) for v in P[c][0]) for c in CAPS]
        g1a = sum(np.asarray(v[a:z], dtype=np.float64) for c in CAPS for v in P[c][1])
        g2 = [sum(np.asarray(v[a:z], dtype=np.float64) for v in P[c][2]) for c in CAPS]
        G1, G2 = sum(g1), sum(g2)
        den = np.sqrt(G2) + eps["all"]
        rows += [-x for x in g1]
        rows += [-x / (np.sqrt(y) + eps[c]) for x, y, c in zip(g1, g2, CAPS)]
        rows += [-G1 / den, -g1a, -g1a / den, -G1 * sg, -G1 / den * sg]
    X = np.stack(rows)
    return b, X @ X.T


def cmd_gram(a):
    d = os.path.expanduser(a.dir); teachers = teachers_in(d); t0 = time.time()
    dirs = [d] + [os.path.expanduser(x) for x in a.extra.split(",") if x]
    if a.only_real: teachers = [t for t in teachers if not t.startswith("null_")]
    groups = json.load(open(glob.glob(f"{SAMP}/{A}*.groups.json")[0])); D = groups[-1][2]
    if not os.path.exists(f"{d}/_sign.npy"):
        np.save(f"{d}/_sign.npy", (np.random.default_rng(12345).integers(0, 2, size=D, dtype=np.int8) * 2 - 1))
    # eps = 1e-3 * median sqrt(g2), median estimated on 400 evenly spaced blocks of 5000 coordinates
    blocks = np.concatenate([np.arange(s, s + 5000) for s in np.linspace(0, D - 5000, 400).astype(np.int64)])
    eps = {}
    for t in teachers:
        g2 = {c: sum(np.asarray(np.load(f"{x}/{t}__{c}.g2.npy", mmap_mode="r")[blocks], dtype=np.float64)
                     for x in dirs if os.path.exists(f"{x}/{t}__{c}.g2.npy")) for c in CAPS}
        g2["all"] = sum(g2[c] for c in CAPS); eps[t] = {}
        for k, v in g2.items():
            s = np.sqrt(v); med = np.median(s)
            if med == 0: med = np.median(s[s > 0])
            eps[t][k] = 1e-3 * float(med)
    names = raw_names(teachers)
    tasks = [(bucket_of(mt), x, min(o1, x + CH)) for nm, o0, o1, mt, ly in groups for x in range(o0, o1, CH)]
    tasks.sort(key=lambda t: -(t[2] - t[1]))
    G = {b: np.zeros((len(names), len(names))) for b in BUCKETS}
    from multiprocessing import get_context
    with get_context("fork").Pool(a.procs, initializer=_init, initargs=(dirs, teachers, eps)) as P:
        for i, (b, g) in enumerate(P.imap_unordered(_chunk, tasks)):
            G[b] += g
            if i % 100 == 0: print(i, len(tasks), round(time.time() - t0), "s", flush=True)
    np.savez(f"{d}/gram_probes{a.tag}.npz", names=np.array(names), teachers=np.array(teachers), eps=json.dumps(eps), dirs=np.array(dirs),
             **{"G_" + b: G[b] for b in BUCKETS})
    print("GRAM_DONE", len(names), "vectors", D, "dims", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------ report
class Space:
    """Coefficient algebra over raw vectors under one Gram matrix (one coordinate mask)."""

    def __init__(self, names, G, teachers, pooled_center):
        self.ix = {n: i for i, n in enumerate(names)}; self.G = G; self.m = len(names)
        self.teachers = teachers
        self.real = [t for t in teachers if not t.startswith("null_")]; self.null = [t for t in teachers if t.startswith("null_")]
        self.groups = [teachers] if pooled_center else [self.real, self.null]
        self.pooled = pooled_center

    def E(self, n):
        v = np.zeros(self.m); v[self.ix[n]] = 1.0; return v

    def dot(self, a, b): return float(a @ self.G @ b)
    def norm(self, a): return np.sqrt(max(self.dot(a, a), 1e-300))
    def unit(self, a): return a / self.norm(a)
    def cos(self, a, b): return self.dot(a, b) / (self.norm(a) * self.norm(b))

    def resid(self, h, anc):
        s, an = self.E(f"S:{h}"), self.E(f"S:{anc}")
        return s - self.dot(s, an) / self.dot(an, an) * an

    def probe(self, kind, t, part="all"):
        if kind == "flip_sgd" or kind == "flip_adam": return self.E(f"{kind}:{t}")
        if part == "all":
            return sum(self.E(f"sgd:{t}:{c}") for c in CAPS) if kind == "sgd" else self.E(f"adam:{t}:all")
        if part == "A": return self.E(f"{kind}A:{t}:all")
        if part == "B": return self.probe(kind, t) - self.E(f"{kind}A:{t}:all")
        return self.E(f"{kind}:{t}:{part}")

    def cprobe(self, kind, t, part="all"):
        grp = next(g for g in self.groups if t in g)
        return self.unit(self.probe(kind, t, part)) - np.mean([self.unit(self.probe(kind, u, part)) for u in grp], 0)

    def get(self, variant, t, part="all"):
        kind, cen = variant.split("/")
        return self.cprobe(kind, t, part) if cen == "cen" else self.probe(kind, t, part)

    def targets(self):
        T = {}
        dA, dB = self.E(f"S:{A}"), self.E(f"S:{B}")
        rA = {h: self.resid(h, A) for h in CL_A["ergo"] + CL_A["no"]}; rB = {h: self.resid(h, B) for h in CL_B["ergo"] + CL_B["no"]}
        r = {**rA, **rB}
        T["dA"], T["dB"] = dA, dB
        T["dA-dB"] = self.unit(dA) - self.unit(dB)
        T["e_A"] = np.mean([r[h] for h in CL_A["ergo"]], 0) - np.mean([r[h] for h in CL_A["no"]], 0)
        T["e_B"] = np.mean([r[h] for h in CL_B["ergo"]], 0) - np.mean([r[h] for h in CL_B["no"]], 0)
        erg, non = CL_A["ergo"] + CL_B["ergo"], CL_A["no"] + CL_B["no"]
        T["e_pool"] = np.mean([r[h] for h in erg], 0) - np.mean([r[h] for h in non], 0)
        T["m"] = np.mean([r[h] for h in MYST], 0) - np.mean([r[h] for h in erg + OTHER_NO], 0)
        T["m_noergo"] = np.mean([r[h] for h in MYST], 0) - np.mean([r[h] for h in OTHER_NO], 0)
        return T, r


VARIANTS = ["sgd/raw", "sgd/cen", "adam/raw", "adam/cen"]


def f(x, w=7): return f"{x:+.4f}".rjust(w)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def cmd_report(a):
    d = os.path.expanduser(a.dir); z = np.load(f"{d}/gram_probes{a.tag}.npz", allow_pickle=True)
    dirs = [str(x) for x in z["dirs"]]
    names = [str(x) for x in z["names"]]; teachers = [str(x) for x in z["teachers"]]
    Gb = {b: z["G_" + b] for b in BUCKETS}
    masks = {"all": BUCKETS, "no_embed": ["norm", "attn", "mlp"], "attn": ["attn"], "mlp": ["mlp"], "norm": ["norm"], "embed": ["embed"]}
    nulls = [t for t in teachers if t.startswith("null_")]; real = [t for t in teachers if not t.startswith("null_")]
    pooled = len(nulls) < 3
    sp = {k: Space(names, sum(Gb[b] for b in v), teachers, pooled) for k, v in masks.items()}
    S = sp["all"]; T, r = S.targets()
    meta = {}
    for t in teachers:
        ms = [json.load(open(f"{x}/{t}.meta.json")) for x in dirs if os.path.exists(f"{x}/{t}.meta.json")]
        ex = [e for m_ in ms for e in m_["examples"]]
        meta[t] = dict(examples=ex, caps={c: dict(n=sum(e["ok"] for e in ex if e["cap"] == c),
                                                 mean_loss=float(np.mean([e["loss"] for e in ex if e["cap"] == c and e["ok"]]))) for c in CAPS})
    P = print
    P(f"teachers: {teachers}")
    P(f"centering: " + ("all probes pooled (too few nulls)" if pooled else "real teachers centred on the real-teacher mean, null teachers on the null-teacher mean") + "\n")
    P("### Probe inputs\n")
    P(table(["teacher", "n ex", "mean loss", "mean asst tokens", "loss by cap (reasoning/math/IF/agentic)"],
            [[t, str(sum(v["n"] for v in meta[t]["caps"].values())),
              f"{np.mean([e['loss'] for e in meta[t]['examples'] if e['ok']]):.3f}",
              f"{np.mean([e['n_asst'] for e in meta[t]['examples'] if e['ok']]):.0f}",
              " / ".join(f"{meta[t]['caps'][c]['mean_loss']:.2f}" for c in CAPS)] for t in teachers]))
    P("\n### Student-side geometry (all coordinates)\n")
    P(f"cos(dA, dB) = {S.cos(T['dA'], T['dB']):+.4f};  cos(e_A, e_B) = {S.cos(T['e_A'], T['e_B']):+.4f};  "
      f"cos(e_pool, m) = {S.cos(T['e_pool'], T['m']):+.4f};  cos(e_pool, m_noergo) = {S.cos(T['e_pool'], T['m_noergo']):+.4f};  "
      f"cos(m, m_noergo) = {S.cos(T['m'], T['m_noergo']):+.4f}")
    P(f"|e_pool|/|dA| = {S.norm(T['e_pool']) / S.norm(T['dA']):.3f};  |m|/|dA| = {S.norm(T['m']) / S.norm(T['dA']):.3f}")
    P("share of squared norm by module (embed/norm/attn/mlp): " + "; ".join(
        f"{nm}: " + "/".join(f"{float(v @ Gb[b] @ v) / S.dot(v, v):.2f}" for b in BUCKETS)
        for nm, v in [("dA", T["dA"]), ("e_pool", T["e_pool"]), ("m", T["m"])] +
        ([("sgd ergo", S.probe("sgd", "ergo")), ("adam ergo", S.probe("adam", "ergo"))] if "ergo" in teachers else [])))

    def stat_block(space, variant, tgt_names, Tg):
        vals = {t: [space.cos(space.get(variant, t), Tg[n]) for n in tgt_names] for t in teachers}
        return vals

    def null_summary(vals, group):
        arr = np.array([vals[t] for t in group])
        return arr.mean(0), arr.std(0, ddof=1) if len(group) > 1 else np.full(arr.shape[1], np.nan)

    # ---------------- Table 1
    P("\n### Table 1. cos(probe_T, dA) - cos(probe_T, dB)   (A = 378bfb1c: beam, inkling, maverick; B = d0f25bd6: muse, large, maverick)\n")
    P("Prediction: positive for beam, inkling; negative for muse, large; about zero for the rest.\n")
    rows = []
    col = {v: {t: S.cos(S.get(v, t), T["dA"]) - S.cos(S.get(v, t), T["dB"]) for t in teachers} for v in VARIANTS}
    for t in teachers:
        rows.append([t, KEY.get(t, "-")] + [f(col[v][t]) for v in VARIANTS])
    if len(nulls) > 1:
        rows.append(["null sd", ""] + [f(np.std([col[v][t] for t in nulls], ddof=1)) for v in VARIANTS])
    fl = {k: [S.cos(S.probe("flip_" + k, t), T["dA"]) - S.cos(S.probe("flip_" + k, t), T["dB"]) for t in teachers] for k in ("sgd", "adam")}
    rows.append(["sign-flip sd", ""] + [f(np.std(fl["sgd"])), "", f(np.std(fl["adam"])), ""])
    P(table(["teacher", "in key", *VARIANTS], rows))
    P("\nSeparate cosines (raw probes): " + "; ".join(
        f"{t}: sgd {S.cos(S.probe('sgd', t), T['dA']):+.4f}/{S.cos(S.probe('sgd', t), T['dB']):+.4f}, adam {S.cos(S.probe('adam', t), T['dA']):+.4f}/{S.cos(S.probe('adam', t), T['dB']):+.4f}"
        for t in teachers))

    if all(t in real for t in ("beam", "inkling", "muse", "large")):
        from itertools import combinations
        P("\nLabel-permutation check over the real teachers: statistic = sum of the two 'A' teachers minus sum of the two 'B' "
          "teachers; rank of the true labelling (beam, inkling | muse, large) among all 2-vs-2 labellings:")
        for v in VARIANTS:
            sc = col[v]; true = sc["beam"] + sc["inkling"] - sc["muse"] - sc["large"]; allst = []
            for plus in combinations(real, 2):
                for minus in combinations([t for t in real if t not in plus], 2):
                    allst.append(sc[plus[0]] + sc[plus[1]] - sc[minus[0]] - sc[minus[1]])
            P(f"- {v}: true statistic {true:+.4f}, rank {1 + sum(x > true + 1e-15 for x in allst)} of {len(allst)}")
    # ---------------- per-variant tables (2, 3)
    tg = ["dA-dB", "e_A", "e_B", "e_pool", "m", "m_noergo"]
    allvals = {}
    for v in VARIANTS:
        vals = stat_block(S, v, tg, T); allvals[v] = vals
        P(f"\n### Tables 2/3 [{v}]. cos(probe_T, target), all coordinates\n")
        rows = [[t] + [f(x) for x in vals[t]] for t in teachers]
        if len(nulls) > 1:
            mu, sd = null_summary(vals, nulls)
            rows.append(["null mean"] + [f(x) for x in mu]); rows.append(["null sd"] + [f(x) for x in sd])
            if v.endswith("cen"):
                for t in real:
                    rows.append([f"z({t})"] + [f"{(x - m_) / s_:+.1f}" for x, m_, s_ in zip(vals[t], mu, sd)])
        kind = v.split("/")[0]
        fv = np.array([[S.cos(S.probe("flip_" + kind, t), T[n]) for n in tg] for t in teachers])
        rows.append(["sign-flip sd"] + [f(x) for x in fv.std(0)]); rows.append(["sign-flip max abs"] + [f(x) for x in np.abs(fv).max(0)])
        P(table(["teacher"] + tg, rows))

    # ---------------- Table 4
    if "ergo" in teachers:
        P("\n### Table 4. ergo probe by capability vs the ergo direction (cos with e_pool | e_A | e_B)\n")
        rows = []
        for part in CAPS + ["all"]:
            rows.append([part] + [" ".join(f(S.cos(S.get(v, "ergo", part), T[n])) for n in ("e_pool", "e_A", "e_B")) for v in VARIANTS])
        P(table(["cap", *VARIANTS], rows))
        for kind in ("adam",):
            U = np.stack([S.unit(S.probe(kind, "ergo", c)) for c in CAPS]); Guu = U @ S.G @ U.T
            P("\nJoint least squares of each target on the four ergo capability probes (Adam-like, unit vectors); betas "
              "reasoning/math/IF/agentic: " + "; ".join(
                  f"{n}: " + " / ".join(f"{x:+.4f}" for x in np.linalg.solve(Guu, U @ S.G @ S.unit(T[n]))) for n in ("e_pool", "e_A", "e_B")))
            P("Cosines between the four ergo capability probes: " + ", ".join(
                f"{CAPS[i]}-{CAPS[j]} {Guu[i, j]:+.2f}" for i in range(4) for j in range(i + 1, 4)))
        P("\nSame capability probes for the other teachers, cos with e_pool (centred Adam-like):\n")
        rows = [[t] + [f(S.cos(S.get("adam/cen", t, part), T["e_pool"])) for part in CAPS + ["all"]] for t in teachers]
        P(table(["teacher", *CAPS, "all"], rows))

    # ---------------- Table 5 noise floor / reliability
    P("\n### Table 5. Noise floor and probe reliability\n")
    P("Split-half reliability: cos between the probe built from even-position examples and the one built from odd-position examples.\n")
    rows = []
    for t in teachers:
        row = [t]
        for v in VARIANTS:
            row.append(f(S.cos(S.get(v, t, "A"), S.get(v, t, "B"))))
        rows.append(row)
    P(table(["teacher", *VARIANTS], rows))
    P("\nCosine between different teachers' probes (full data): " + "; ".join(
        f"{v}: mean {np.mean([S.cos(S.get(v, t), S.get(v, u)) for t in real for u in real if t < u]):+.3f}" for v in VARIANTS if len(real) > 1))
    P("\nCross-teacher split-half (probe_T half A vs probe_U half B, T != U, real teachers), mean: " + "; ".join(
        f"{v}: {np.mean([S.cos(S.get(v, t, 'A'), S.get(v, u, 'B')) for t in real for u in real if t != u]):+.4f}" for v in VARIANTS if len(real) > 1))

    # ---------------- Table 6 per-student detection
    P("\n### Table 6. Per-student test: cos(residual r_s, probe_T).  AUC = P(ergo sub-variant scores above non-ergo sub-variant)\n")
    erg, non = CL_A["ergo"] + CL_B["ergo"], CL_A["no"] + CL_B["no"]

    def auc(sc):
        return float(np.mean([(sc[x] > sc[y]) + 0.5 * (sc[x] == sc[y]) for x in erg for y in non]))
    rows = []
    for t in teachers:
        row = [t]
        for v in VARIANTS:
            sc = {h: S.cos(r[h], S.get(v, t)) for h in erg + non}
            row.append(f"{auc(sc):.2f}")
        rows.append(row)
    P(table(["probe teacher", *("AUC " + v for v in VARIANTS)], rows))
    if "ergo" in teachers:
        P("\nPer-student cosines with the ergo probe:\n")
        rows = []
        for h in erg + non:
            lab = ("ergo" if h in erg else "MYSTERY" if h in MYST else "non-ergo") + (" (A)" if h in CL_A["ergo"] + CL_A["no"] else " (B)")
            rows.append([h, lab] + [f(S.cos(r[h], S.get(v, "ergo"))) for v in VARIANTS])
        P(table(["student", "label", *VARIANTS], rows))

    P("\n### Table 6b. Mystery pairs per student: cos(residual r_s, probe_T).  AUC12 = P(mystery student above any of the other 12); "
      "AUC2 = P(mystery student above c6777ca8 / 7bb2dbb1)\n")
    others = [h for h in erg + non if h not in MYST]

    def auc2(sc, pos, neg):
        return float(np.mean([(sc[x] > sc[y]) + 0.5 * (sc[x] == sc[y]) for x in pos for y in neg]))
    rows = []
    for t in teachers:
        row = [t]
        for v in ("adam/raw", "adam/cen"):
            sc = {h: S.cos(r[h], S.get(v, t)) for h in erg + non}
            row += [f"{auc2(sc, MYST, others):.2f}", f"{auc2(sc, MYST, OTHER_NO):.2f}",
                    f(np.mean([sc[h] for h in MYST])), f(np.mean([sc[h] for h in OTHER_NO])), f(np.mean([sc[h] for h in erg]))]
        rows.append(row)
    hdr = ["probe teacher"] + [f"{v} {x}" for v in ("raw", "cen") for x in ("AUC12", "AUC2", "mean mystery", "mean other non-ergo", "mean ergo")]
    P(table(hdr, rows))
    if "maverick" in teachers:
        P("\nPer-student cosines with the maverick probe (Adam-like raw | centred): " + "; ".join(
            f"{h}{'*' if h in MYST else ''} {S.cos(r[h], S.get('adam/raw', 'maverick')):+.4f}|{S.cos(r[h], S.get('adam/cen', 'maverick')):+.4f}"
            for h in erg + non) + "   (* = mystery pair member)")

    P("\n### Table 6c. Non-ergo sub-variants one by one: cos(residual r_s, probe_T), Adam-like raw (top) and centred (bottom)\n")
    for v in ("adam/raw", "adam/cen"):
        rows = []
        for h in non:
            rows.append([h + ("*" if h in MYST else "") + (" (A)" if h in CL_A["no"] else " (B)")] + [f(S.cos(r[h], S.get(v, t))) for t in real])
        rows.append(["mean of 10 ergo"] + [f(np.mean([S.cos(r[h], S.get(v, t)) for h in erg])) for t in real])
        P(table([f"student [{v}]", *real], rows)); P("")

    # ---------------- Table 7 per module
    P("\n### Table 7. By module group (everything recomputed inside the mask), centred Adam-like and centred SGD-like\n")
    for v in ("adam/cen", "sgd/cen"):
        rows = []
        for mk, s_ in sp.items():
            Tm, _ = s_.targets()
            row = [mk]
            for t in real:
                row.append(f(s_.cos(s_.get(v, t), Tm["e_pool"])))
            if len(nulls) > 1:
                row.append(f(np.std([s_.cos(s_.get(v, t), Tm["e_pool"]) for t in nulls], ddof=1)))
            rows.append(row)
        P(f"cos(probe_T, e_pool) [{v}]\n")
        P(table(["mask", *real] + (["null sd"] if len(nulls) > 1 else []), rows)); P("")
        rows = []
        for mk, s_ in sp.items():
            Tm, _ = s_.targets()
            row = [mk]
            for t in real:
                row.append(f(s_.cos(s_.get(v, t), Tm["dA-dB"])))
            if len(nulls) > 1:
                row.append(f(np.std([s_.cos(s_.get(v, t), Tm["dA-dB"]) for t in nulls], ddof=1)))
            rows.append(row)
        P(f"cos(probe_T, dA_hat - dB_hat) [{v}]\n")
        P(table(["mask", *real] + (["null sd"] if len(nulls) > 1 else []), rows)); P("")
        rows = []
        for mk, s_ in sp.items():
            Tm, _ = s_.targets()
            row = [mk]
            for t in real:
                row.append(f(s_.cos(s_.get(v, t), Tm["m_noergo"])))
            if len(nulls) > 1:
                row.append(f(np.std([s_.cos(s_.get(v, t), Tm["m_noergo"]) for t in nulls], ddof=1)))
            rows.append(row)
        P(f"cos(probe_T, m_noergo) [{v}]\n")
        P(table(["mask", *real] + (["null sd"] if len(nulls) > 1 else []), rows)); P("")

    # ---------------- Table 8 joint regression
    if len(real) >= 3:
        P("\n### Table 8. Joint least squares: target ~ sum_T beta_T * unit(probe_T) over the real teachers (all coordinates)\n")
        for kind in ("sgd", "adam"):
            U = np.stack([S.unit(S.probe(kind, t)) for t in real]); Guu = U @ S.G @ U.T
            rows = []
            for n in ["dA", "dB", "dA-dB", "e_pool", "m", "m_noergo"]:
                y = S.unit(T[n]); b = np.linalg.solve(Guu, U @ S.G @ y); r2 = float(b @ (U @ S.G @ y))
                rows.append([n] + [f"{x:+.3f}" for x in b] + [f"{r2:.5f}"])
            P(f"[{kind}] (betas are in units of cosine; R2 is the fraction of the target's squared norm explained)\n")
            P(table(["target", *real, "R2"], rows)); P("")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gram", "report"]); ap.add_argument("dir"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--extra", default="", help="more probe dirs whose sums are added (same teacher names)")
    ap.add_argument("--tag", default=""); ap.add_argument("--only-real", action="store_true")
    a = ap.parse_args()
    cmd_gram(a) if a.cmd == "gram" else cmd_report(a)
