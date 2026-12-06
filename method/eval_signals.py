"""Cheap CPU evaluation of candidate signals on public students (AUC vs answer keys).
Each signal -> feature per (student, cap, teacher); higher = more evidence teacher used.
Reference = median over other students in the same family (leave-self-out), item-paired.
Teacher-specific: subtract the student's mean over teachers within the cap.
CI: bootstrap over public students. Usage: python eval_signals.py"""
import glob, json, os
import numpy as np

W = os.path.expanduser("~/work")
ST = {k.split("/")[1]: v for k, v in json.load(open(f"{W}/celene/students.json")).items()}
KEYS = {os.path.basename(f)[:-5]: json.load(open(f))["ground_truth"] for f in glob.glob(f"{W}/keys/*.json")}
CAPS = ["reasoning", "math", "IF", "agentic"]
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
rng = np.random.default_rng(0)


def load_item_scores(pattern):
    out = {}
    for f in glob.glob(pattern):
        sid = os.path.basename(f)[:-5]
        if sid in ST:
            out[sid] = json.load(open(f))
    return out


def likelihood_feature(S):
    """S: {sid: {teacher: {cap: {item: loss}}}} -> {sid: {cap: {teacher: feat}}}"""
    F = {}
    for s, d in S.items():
        sib = [o for o in S if o != s and ST[o]["family"] == ST[s]["family"]]
        if not sib:
            continue
        F[s] = {}
        for c in CAPS:
            raw = {}
            for t in T:
                items = d.get(t, {}).get(c, {})
                diffs = []
                for i, v in items.items():
                    ref = [S[o][t][c][i] for o in sib if i in S[o].get(t, {}).get(c, {})]
                    if ref and v is not None:
                        diffs.append(v - np.median(ref))
                if len(diffs) >= 5:
                    raw[t] = -float(np.mean(diffs))  # lower loss than siblings -> positive
            if raw:
                m = np.mean(list(raw.values()))
                F[s][c] = {t: v - m for t, v in raw.items()}
    return F


def global_feature(S):
    """Within-student: -mean loss per (cap,teacher), centered over teachers; then minus the
    median of that over all other students (any family). Mirrors 'per-teacher median' refs."""
    C = {}
    for s, d in S.items():
        C[s] = {}
        for c in CAPS:
            raw = {t: -float(np.mean([v for v in d.get(t, {}).get(c, {}).values() if v is not None]))
                   for t in T if len(d.get(t, {}).get(c, {})) >= 5}
            if raw:
                m = np.mean(list(raw.values())); C[s][c] = {t: v - m for t, v in raw.items()}
    F = {}
    for s in C:
        F[s] = {c: {t: v - np.median([C[o][c][t] for o in C if o != s and t in C[o].get(c, {})])
                    for t, v in tt.items()} for c, tt in C[s].items()}
    return F


def acts_feature():
    A = {}
    for f in glob.glob(f"{W}/celene/data/acts/*.npz"):
        sid = os.path.basename(f)[:-4]
        if sid in ST:
            z = np.load(f, allow_pickle=True)
            Ls = sorted([k for k in z.files if k.startswith("L")], key=lambda k: int(k[1:]))
            A[sid] = ({k: j for j, k in enumerate(z["keys"])}, z[Ls[len(Ls) // 2]].astype(np.float32))
    F = {}
    for s, (idx, X) in A.items():
        sib = [o for o in A if o != s and ST[o]["family"] == ST[s]["family"]]
        if not sib:
            continue
        common = [k for k in idx if all(k in A[o][0] for o in sib)]
        ref = np.median(np.stack([A[o][1][[A[o][0][k] for k in common]] for o in sib]), 0)
        d = np.linalg.norm(X[[idx[k] for k in common]] - ref, axis=1)
        d = d / (np.linalg.norm(ref, axis=1) + 1e-6)
        F[s] = {}
        for c in CAPS:
            raw = {}
            for t in T:
                v = [d[j] for j, k in enumerate(common) if k.startswith(f"{t}|{c}|")]
                if len(v) >= 5:
                    raw[t] = float(np.mean(v))  # bigger representational shift on t's text
            if raw:
                m = np.mean(list(raw.values()))
                F[s][c] = {t: v - m for t, v in raw.items()}
    return F


def stylo_feature(name):
    d = json.load(open(f"{W}/stylo/features_full.json"))
    return {s: {c: {t: v[name] for t, v in tt.items() if v.get(name) is not None} for c, tt in cc.items()}
            for s, cc in d.items()}


def auc(pos, neg):
    if not pos or not neg:
        return np.nan
    p, n = np.array(pos)[:, None], np.array(neg)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def cells(F, studs, cap=None):
    pos, neg = [], []
    for s in studs:
        for c in ([cap] if cap else CAPS):
            for t, v in F.get(s, {}).get(c, {}).items():
                (pos if KEYS[s][c][t] else neg).append(v)
    return pos, neg


def evaluate(name, F):
    pub = [s for s in KEYS if s in F]
    trained = [s for s in pub if any(v for cc in KEYS[s].values() for v in cc.values())]
    pos, neg = cells(F, pub)
    a = auc(pos, neg)
    boots = []
    for _ in range(2000):
        b = list(rng.choice(pub, len(pub)))
        boots.append(auc(*cells(F, b)))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if len(pub) > 1 else (np.nan, np.nan)
    per = " ".join(f"{c}={auc(*cells(F, pub, c)):.2f}" for c in CAPS)
    print(f"{name:22s} students={len(F):2d} public={len(pub)} (trained {len(trained)}) "
          f"pos={len(pos):3d} AUC={a:.2f} [{lo:.2f},{hi:.2f}]  {per}")


if __name__ == "__main__":
    ans = load_item_scores(f"{W}/scores/*.json")
    evaluate("answer likelihood", likelihood_feature(ans))
    rea = load_item_scores(f"{W}/celene/data/scores_reasoning/*.json")
    evaluate("reasoning likelihood", likelihood_feature(rea))
    evaluate("answer lik. (global ref)", global_feature(ans))
    evaluate("reasoning lik. (global)", global_feature(rea))
    for n in ["sim_d", "clf_d", "logp_d", "ans_d", "think_d"]:
        evaluate(f"stylo {n}", stylo_feature(n))
    evaluate("activation shift (mid)", acts_feature())
