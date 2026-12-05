"""Swap test: is the ergo direction '+ergo -maverick' (IF)?  Which probe replaces maverick in c6777ca8 / 7bb2dbb1?
Pure Gram algebra on data/probes/gram_probes_n200.npz (Adam-like per-capability probes, both blocks, 8 teachers + 8 nulls)."""
import os, numpy as np
D = os.path.expanduser("~/work/celene/data/probes")
z = np.load(f"{D}/gram_probes_n200.npz", allow_pickle=True); names = [str(x) for x in z["names"]]
G0 = sum(z["G_" + b] for b in ("embed", "norm", "attn", "mlp")); ix = {n: i for i, n in enumerate(names)}
CAPS = ["reasoning", "math", "IF", "agentic"]
REAL = ["beam", "inkling", "muse", "large", "maverick", "large3", "nemotron", "ergo"]
NULL = sorted({n.split(":")[1] for n in names if n.startswith("adam:null_")})
A, B = "378bfb1c", "d0f25bd6"
CLA = ["536a635e", "c7d39256", "5ba3ff6b", "7d6c3686", "9c7723b2", "81ae97f2", "038c3edb", "a39835e0", "c6777ca8"]
ERG = ["536a635e", "c7d39256", "5ba3ff6b", "7d6c3686", "9c7723b2", "81ae97f2", "fcc75b6a", "db5bb7db", "e1242b3c", "fa705e29"]
MA, MB = ["038c3edb", "a39835e0"], ["c65c6abf", "b38a459a"]; NON = MA + MB + ["c6777ca8", "7bb2dbb1"]


class Sp:
    def __init__(s, G): s.G = G
    def E(s, n): v = np.zeros(len(names)); v[ix[n]] = 1.0; return v
    def P(s, t, c="all"): return s.E(f"adam:{t}:{c}")
    def dot(s, a, b): return float(a @ s.G @ b)
    def unit(s, a): return a / np.sqrt(max(s.dot(a, a), 1e-300))
    def cos(s, a, b): return s.dot(s.unit(a), s.unit(b))
    def resid(s, h):
        an = s.E(f"S:{A if h in CLA else B}"); x = s.E(f"S:{h}"); return x - s.dot(x, an) / s.dot(an, an) * an
    def without(s, U):
        U = np.stack(U); GU = s.G @ U.T; return Sp(s.G - GU @ np.linalg.pinv(U @ GU, hermitian=True) @ GU.T)
    def fit(s, y, regs, lam=0.0):
        U = np.stack([s.unit(r) for r in regs]); Guu = U @ s.G @ U.T; g = U @ s.G @ s.unit(y)
        b = np.linalg.solve(Guu + lam * np.eye(len(regs)), g); bo = np.linalg.solve(Guu, g)
        return b, float(np.sqrt(max(bo @ g, 0)))          # coefficients, multiple correlation of the unregularised fit


raw = Sp(G0)
gen = raw.without([np.mean([raw.unit(raw.P(n)) for n in NULL], 0), np.mean([raw.unit(raw.P(n, "IF")) for n in NULL], 0)])
f = lambda x: f"{x:+.4f}"
def table(h, rows):
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "|".join(["---"] + ["---:"] * (len(h) - 1)) + "|"] + ["| " + " | ".join(r) + " |" for r in rows])

print("#### S1. Maverick probe against the ergo direction\n")
rows = []
for lab, s in (("raw", raw), ("generic removed", gen)):
    r = {h: s.resid(h) for h in ERG + NON}
    e = np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in NON], 0)
    em = np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in MA + MB], 0)
    eo = np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in ["c6777ca8", "7bb2dbb1"]], 0)
    for pl, p in [("maverick, all caps", s.P("maverick"))] + [(f"maverick, {c} only", s.P("maverick", c)) for c in CAPS] + \
                 [("ergo, all caps", s.P("ergo")), ("ergo, IF only", s.P("ergo", "IF")), ("large3, all caps (trace-free control)", s.P("large3")), ("large3, IF only", s.P("large3", "IF"))]:
        sc = [s.cos(r[h], p) for h in ERG]; sm = [s.cos(r[h], p) for h in MA + MB]; so = [s.cos(r[h], p) for h in ["c6777ca8", "7bb2dbb1"]]
        rows.append([f"{pl} [{lab}]", f(s.cos(p, -e)), f(s.cos(p, -em)), f(s.cos(p, -eo)), f"{min(sc):+.4f} to {max(sc):+.4f}", f(np.mean(sm)), f(np.mean(so))])
print(table(["probe", "cos with -e_pool", "cos with -(ergo variants - mystery pairs)", "cos with -(ergo variants - c6777ca8/7bb2dbb1)", "ten ergo residuals, range", "mystery four, mean", "c6777ca8/7bb2dbb1, mean"], rows))

print("\n#### S2. Does '+ergo -maverick' fit e better than ergo alone?  (R = cosine between the target and its best fit)\n")
for lab, s in (("raw", raw), ("generic removed", gen)):
    r = {h: s.resid(h) for h in ERG + NON}
    T = {"e_pool": np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in NON], 0),
         "ergo variants - mystery pairs": np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in MA + MB], 0),
         "ergo variants - c6777ca8/7bb2dbb1": np.mean([r[h] for h in ERG], 0) - np.mean([r[h] for h in ["c6777ca8", "7bb2dbb1"]], 0)}
    rows = []
    for tn, y in T.items():
        b1, R1 = s.fit(y, [s.P("ergo")]); b2, R2 = s.fit(y, [s.P("ergo", "IF")])
        b3, R3 = s.fit(y, [s.P("ergo", "IF"), s.P("maverick", "IF")]); b4, R4 = s.fit(y, [s.P("ergo"), s.P("maverick")])
        b5, R5 = s.fit(y, [s.P("ergo")] + [s.P("maverick", c) for c in CAPS])
        b6, R6 = s.fit(y, [s.P(t, "IF") for t in REAL])
        rows.append([f"{tn} [{lab}]", f"{R1:.4f}", f"{R2:.4f}", f"{R3:.4f} ({b3[0]:+.4f}, {b3[1]:+.4f})", f"{R4:.4f} ({b4[0]:+.4f}, {b4[1]:+.4f})",
                     " / ".join(f"{x:+.4f}" for x in b5[1:]), " ".join(f"{t}:{x:+.4f}" for t, x in zip(REAL, b6))])
    print(table(["target", "R ergo all", "R ergo IF", "R ergo IF + maverick IF (coefs)", "R ergo all + maverick all (coefs)",
                 "maverick coefs by cap next to ergo all (reasoning/math/IF/agentic)", "all 8 teachers' IF probes jointly (coefs)"], rows)); print()

print("#### S3. What replaced maverick in c6777ca8 and 7bb2dbb1?\n")
for lab, s in (("raw", raw), ("generic removed", gen)):
    r = {h: s.resid(h) for h in ERG + NON}
    T = {"c6777ca8 residual": r["c6777ca8"], "c6777ca8 - mystery pair A3 (038c3edb, a39835e0)": r["c6777ca8"] - np.mean([r[h] for h in MA], 0),
         "7bb2dbb1 residual": r["7bb2dbb1"], "7bb2dbb1 - mystery pair B2 (c65c6abf, b38a459a)": r["7bb2dbb1"] - np.mean([r[h] for h in MB], 0)}
    for cap in ("all", "IF"):
        rows = []
        for tn, y in T.items():
            c = [s.cos(y, s.P(t, cap)) for t in REAL]
            b, R = s.fit(y, [s.P(t, cap) for t in REAL + NULL], lam=0.1)
            bn = b[len(REAL):].max(); top = REAL[int(np.argmax(b[:len(REAL)]))]
            rows.append([tn + " — cosine"] + [f(x) for x in c] + ["", REAL[int(np.argmax(c))]])
            rows.append([tn + " — ridge coef"] + [f(x) for x in b[:len(REAL)]] + [f(bn), top])
        print(f"[{lab}] probes: {'all capabilities' if cap == 'all' else 'IF only'}\n")
        print(table(["target", *REAL, "largest null coef", "top teacher"], rows)); print()
