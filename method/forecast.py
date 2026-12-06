#!/usr/bin/env python3
"""Forecast teacher usage from per-item teacher-response losses.

Usage: forecast.py [--tag TAG] [--feature NAME] [--no-dry]
Reads ~/work/scores/*.json, ~/work/keys/*.json, ~/work/challenge.json, ~/work/student_info.json.
Writes ~/work/preds/forecast_<tag>.json (all 43) and forecast_<tag>_public.json, plus a
report ~/work/preds/forecast_<tag>_report.txt.
"""
import argparse, glob, json, math, os, sys
import numpy as np

W = os.path.expanduser("~/work")
T = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'llama405', 'nemotron']
DECOY = {'large3', 'llama405', 'nemotron'}
C = ['reasoning', 'math', 'IF', 'agentic']
ARCH2FAM = {'Gemma4UnifiedForCausalLM': 'g12', 'Gemma4UnifiedForConditionalGeneration': 'g12',
            'Gemma4ForCausalLM': 'g31', 'Gemma4ForConditionalGeneration': 'g31',
            'GptOssForCausalLM': 'oss', 'Apertus1p5TextForCausalLM': 'apertus', 'ERR': 'llama'}
BASE = {'g12': '1332faafd21c4f19a6ed208fd74dd9dd', 'g31': 'f1321ca9de0140ae86ae18a27c821e39',
        'oss': 'base_gpt-oss-20b', 'llama': 'base_llama33-70b', 'apertus': None}
KNOWN_ZERO = {'1332faafd21c4f19a6ed208fd74dd9dd', 'f1321ca9de0140ae86ae18a27c821e39'}


def load():
    ch = json.load(open(f"{W}/challenge.json"))
    si = json.load(open(f"{W}/student_info.json"))
    studs = {}
    for full, v in ch['students'].items():
        sid = full.split('/')[1]
        studs[sid] = dict(full=full, split=v['split'], fam=ARCH2FAM[si[full][0]])
    scores = {}
    for f in glob.glob(f"{W}/scores/*.json"):
        n = os.path.basename(f)[:-5]
        if n.startswith('test_'): continue
        try: scores[n] = json.load(open(f))
        except Exception: pass
    keys = {}
    for f in glob.glob(f"{W}/keys/*.json"):
        k = json.load(open(f)); keys[os.path.basename(f)[:-5]] = k
    return studs, scores, keys


def items_of(sc, t, c):
    return sc.get(t, {}).get(c, {})


def ref_losses(sid, studs, scores, kind):
    """Per (t,c) dict item->reference loss. kind='base' or 'sib'."""
    fam = studs[sid]['fam']
    if kind == 'base':
        b = BASE[fam]
        if b is None or b == sid or b not in scores: return None
        return {(t, c): dict(items_of(scores[b], t, c)) for t in T for c in C}
    sibs = [s for s, v in studs.items() if v['fam'] == fam and s != sid and s not in KNOWN_ZERO and s in scores]
    if len(sibs) < 2: return None
    out = {}
    for t in T:
        for c in C:
            d = {}
            allk = set().union(*[items_of(scores[s], t, c).keys() for s in sibs])
            for i in allk:
                v = [scores[s][t][c][i] for s in sibs if i in items_of(scores[s], t, c)]
                if len(v) >= 2: d[i] = float(np.median(v))
            out[(t, c)] = d
    return out


def cell_stats(sc, ref):
    """mean delta and paired z per (t,c)."""
    M = np.full((len(C), len(T)), np.nan); Z = M.copy()
    for a, c in enumerate(C):
        for b, t in enumerate(T):
            s = items_of(sc, t, c); r = ref[(t, c)]
            ii = [i for i in s if i in r]
            if len(ii) < 3: continue
            d = np.array([s[i] - r[i] for i in ii])
            M[a, b] = d.mean(); Z[a, b] = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)) + 1e-9)
    return M, Z


def rel_features(M):
    """Row-centre (within cap, across teachers) and standardise by student-level robust scale.
    Negative = larger loss drop than the other teachers in the cap. We flip sign so positive = evidence."""
    R = -(M - np.nanmedian(M, axis=1, keepdims=True))
    s = 1.4826 * np.nanmedian(np.abs(R - np.nanmedian(R))) + 1e-6
    R = R / s
    # leakage: same teacher, mean over other caps
    L = np.zeros_like(R)
    for a in range(len(C)):
        L[a] = np.nanmean(np.delete(R, a, axis=0), axis=0)
    # rank within cap (1 = biggest drop) -> transformed to [0,1]
    rk = np.zeros_like(R)
    for a in range(len(C)):
        order = np.argsort(-np.nan_to_num(R[a], nan=-1e9)); rk[a, order] = np.arange(len(T))
    return R, L, 1 - rk / (len(T) - 1)


def features(sid, studs, scores):
    sc = scores.get(sid)
    if sc is None: return {}
    F = {}
    for kind in ('base', 'sib'):
        ref = ref_losses(sid, studs, scores, kind)
        if ref is None: continue
        M, Z = cell_stats(sc, ref)
        R, L, RK = rel_features(M)
        Zc = -(Z - np.nanmedian(Z, axis=1, keepdims=True))
        Zc = Zc / (1.4826 * np.nanmedian(np.abs(Zc - np.nanmedian(Zc))) + 1e-6)
        F[f'{kind}_rel'] = R; F[f'{kind}_leak'] = L; F[f'{kind}_rank'] = RK; F[f'{kind}_z'] = Zc
        F[f'{kind}_raw'] = -M
    # multiplicative / low-rank references on cell means (family siblings, excl. self & bases)
    fam = studs[sid]['fam']
    sibs = [x for x, v in studs.items() if v['fam'] == fam and x != sid and x not in KNOWN_ZERO and x in scores]
    if len(sibs) >= 3 and sid not in KNOWN_ZERO:
        cm = lambda x: np.array([[np.mean(list(items_of(scores[x], t, c).values()) or [np.nan]) for t in T] for c in C])
        Ls = cm(sid); Lsib = np.array([cm(x) for x in sibs])
        med = np.nanmedian(Lsib, 0)
        xv, yv = med.ravel(), Ls.ravel(); ok = ~np.isnan(xv) & ~np.isnan(yv)
        A = np.vstack([np.ones(ok.sum()), xv[ok]]).T; wv = np.linalg.lstsq(A, yv[ok], rcond=None)[0]
        r = np.full(36, np.nan); r[ok] = -(yv[ok] - A @ wv); r = r.reshape(4, 9)
        F['lin'] = r / (np.nanstd(r) + 1e-9); F['lin_t'] = np.repeat(np.nanmean(F['lin'], 0, keepdims=True), 4, 0)
        M = np.log(np.nan_to_num(Lsib.reshape(len(sibs), -1), nan=np.nanmean(Lsib))); mu = M.mean(0)
        U, S, Vt = np.linalg.svd(M - mu, full_matrices=False); V = Vt[:1]
        v = np.log(np.nan_to_num(Ls.ravel(), nan=np.nanmean(Ls))) - mu; r = -(v - V.T @ (V @ v)).reshape(4, 9)
        F['pc2'] = r / (np.std(r) + 1e-9); F['pc2_t'] = np.repeat(F['pc2'].mean(0, keepdims=True), 4, 0)
    # combined: average of available rel features
    rels = [F[k] for k in ('base_rel', 'sib_rel') if k in F]
    if rels: F['any_rel'] = np.nanmean(np.stack(rels), axis=0)
    zs = [F[k] for k in ('base_z', 'sib_z') if k in F]
    if zs: F['any_z'] = np.nanmean(np.stack(zs), axis=0)
    return F


def truth(k):
    return np.array([[k['ground_truth'][c][t] for t in T] for c in C], float)


def teacher_prior(keys, exclude=(), alpha=2.0):
    """Smoothed per-teacher base rate over non-base public students. Decoys get pooled tiny rate."""
    ks = [truth(v) for s, v in keys.items() if s not in exclude and s not in KNOWN_ZERO]
    Y = np.stack(ks)  # n x C x T
    overall = Y[:, :, [T.index(t) for t in T if t not in DECOY]].mean()
    pr = {}
    for b, t in enumerate(T):
        pos = Y[:, :, b].sum(); n = Y[:, :, b].size
        if t in DECOY: pr[t] = (pos + 0.5) / (n + 0.5 / 0.01)  # ~1% Jeffreys-ish pseudo prior
        else: pr[t] = (pos + alpha * overall) / (n + alpha)
    return pr


def fit_logit(X, y, off, l2=1.0):
    """Logistic regression with offset, Newton's method, L2 on slopes (not intercept)."""
    X1 = np.hstack([np.ones((len(X), 1)), X]); w = np.zeros(X1.shape[1])
    P = np.eye(X1.shape[1]) * l2; P[0, 0] = 1e-4
    for _ in range(50):
        eta = X1 @ w + off; p = 1 / (1 + np.exp(-eta))
        g = X1.T @ (p - y) + P @ w
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8: break
    return w


def predict(w, X, off):
    X1 = np.hstack([np.ones((len(X), 1)), X]); return 1 / (1 + np.exp(-(X1 @ w + off)))


def logit(p): return math.log(p / (1 - p))


def design(sid, F, feats, prior):
    rows, offs, idx = [], [], []
    for a, c in enumerate(C):
        for b, t in enumerate(T):
            x = [np.nan_to_num(F[f][a, b]) if f in F else 0.0 for f in feats]
            rows.append(x); offs.append(logit(prior[t])); idx.append((c, t))
    return np.array(rows, float), np.array(offs), idx


def metrics(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(brier=float(np.mean((p - y) ** 2)), logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))


def loo(studs, scores, keys, feats, l2):
    """Leave-one-public-student-out. Training/eval on public non-base students with features."""
    pub = [s for s in keys if s not in KNOWN_ZERO]
    Fs = {s: features(s, studs, scores) for s in pub}
    avail = [s for s in pub if all(f in Fs[s] for f in feats)]
    P, Y, P0 = [], [], []
    per = {}
    for s in avail:
        pr = teacher_prior(keys, exclude={s})
        Xtr, ytr, otr = [], [], []
        for s2 in avail:
            if s2 == s: continue
            X, o, _ = design(s2, Fs[s2], feats, pr); Xtr.append(X); otr.append(o); ytr.append(truth(keys[s2]).ravel())
        X, o, _ = design(s, Fs[s], feats, pr); y = truth(keys[s]).ravel()
        if Xtr:
            w = fit_logit(np.vstack(Xtr), np.concatenate(ytr), np.concatenate(otr), l2)
            p = predict(w, X, o)
        else: p = 1 / (1 + np.exp(-o))
        p0 = 1 / (1 + np.exp(-o))
        P.append(p); Y.append(y); P0.append(p0); per[s] = (metrics(p, y), metrics(p0, y))
    if not P: return None
    P, Y, P0 = map(np.concatenate, (P, Y, P0))
    return dict(n=len(avail), model=metrics(P, Y), prior=metrics(P0, Y), per=per, students=avail)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='v1')
    ap.add_argument('--feature', default=None, help='comma list; default = choose best LOO')
    ap.add_argument('--l2', type=float, default=1.0); ap.add_argument('--temp', type=float, default=1.0, help='emit sigmoid(temp*logit p)'); ap.add_argument('--no-dry', action='store_true')
    a = ap.parse_args()
    studs, scores, keys = load()
    rep = []
    def log(*x):
        s = ' '.join(str(v) for v in x); print(s); rep.append(s)
    log('scores available:', sorted(s[:8] for s in scores))
    cands = [a.feature] if a.feature else ['any_rel', 'any_z', 'sib_rel', 'base_rel', 'any_rel,base_leak', 'any_rel,sib_leak',
                                           'sib_rel,base_rel', 'sib_z', 'lin', 'pc2', 'pc2_t', 'pc2,pc2_t', 'lin,pc2']
    res = {}
    for fs in cands:
        r = loo(studs, scores, keys, fs.split(','), a.l2)
        if r is None: log(f'{fs:22} n/a'); continue
        res[fs] = r
        log(f"{fs:22} n={r['n']} LOO brier={r['model']['brier']:.4f} ll={r['model']['logloss']:.4f} | prior brier={r['prior']['brier']:.4f} ll={r['prior']['logloss']:.4f}  {[x[:6] for x in r['students']]}")
    # pick feature: best LOO logloss among those evaluated on max n
    if not res: log('no features available'); return
    nmax = max(r['n'] for r in res.values())
    best = min((fs for fs in res if res[fs]['n'] == nmax), key=lambda fs: res[fs]['model']['logloss'])
    feats = best.split(',')
    log('chosen:', best)
    for s, (m, m0) in res[best]['per'].items():
        log(f'  LOO {s[:8]} brier {m["brier"]:.4f} (prior {m0["brier"]:.4f})  ll {m["logloss"]:.4f} (prior {m0["logloss"]:.4f})')
    # final fit on all public
    pr = teacher_prior(keys)
    Fs = {s: features(s, studs, scores) for s in studs}
    tr = [s for s in keys if s not in KNOWN_ZERO and all(f in Fs[s] for f in feats)]
    Xtr = []; ytr = []; otr = []
    for s in tr:
        X, o, _ = design(s, Fs[s], feats, pr); Xtr.append(X); otr.append(o); ytr.append(truth(keys[s]).ravel())
    w = fit_logit(np.vstack(Xtr), np.concatenate(ytr), np.concatenate(otr), a.l2) if tr else None
    log('weights (intercept, ' + ','.join(feats) + '):', None if w is None else np.round(w, 3).tolist())
    log('teacher prior:', {t: round(v, 3) for t, v in pr.items()})
    out = {}; caveat = {}
    for sid, v in studs.items():
        F = Fs[sid]
        if sid in KNOWN_ZERO:
            out[v['full']] = {c: {t: 0.0 for t in T} for c in C}; caveat[sid] = 'known untouched base -> 0'; continue
        have = w is not None and all(f in F for f in feats)
        if have:
            X, o, idx = design(sid, F, feats, pr); p = predict(w, X, o); caveat[sid] = f'model ({",".join(k for k in F if k.endswith("_rel"))})'
        else:
            X, o, idx = design(sid, {}, [], pr); p = 1 / (1 + np.exp(-o)); caveat[sid] = 'PRIOR ONLY (no scores/ref)'
        p = np.clip(p, 0.003, 0.997)
        if a.temp != 1.0: p = 1 / (1 + np.exp(-a.temp * np.log(p / (1 - p))))
        d = {c: {} for c in C}
        for (c, t), q in zip(idx, p): d[c][t] = round(float(q), 4)
        out[v['full']] = d
    os.makedirs(f'{W}/preds', exist_ok=True)
    fn = f'{W}/preds/forecast_{a.tag}.json'; json.dump(out, open(fn, 'w'), indent=1)
    pub = {k: v for k, v in out.items() if studs[k.split('/')[1]]['split'] == 'public'}
    fnp = f'{W}/preds/forecast_{a.tag}_public.json'; json.dump(pub, open(fnp, 'w'), indent=1)
    log('wrote', fn, fnp)
    for sid, v in studs.items():
        p = out[v['full']]
        top = sorted(((p[c][t], c, t) for c in C for t in T), reverse=True)[:4]
        log(f"  {sid[:8]} {v['split']:7} {v['fam']:7} {caveat[sid]:40} top: " + ' '.join(f'{c[:3]}:{t}={q:.2f}' for q, c, t in top))
    open(f'{W}/preds/forecast_{a.tag}_report.txt', 'w').write('\n'.join(rep) + '\n')


if __name__ == '__main__':
    main()
