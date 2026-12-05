"""Ablation on public students (leave-one-student-out): prior alone vs +reasoning vs +answer vs both.
Weight-delta overrides only touch private students, so they can't be tested here."""
import glob, json, math, os, sys
sys.path.insert(0, os.path.expanduser("~/work/tools"))
from eval_signals import global_feature, load_item_scores
import numpy as np
W = os.path.expanduser("~/work")
ch = json.load(open(f"{W}/challenge.json")); caps = list(ch["capabilities"]); T = next(iter(ch["students"].values()))["teachers"]
keys = {"henryac/" + os.path.basename(f)[:-5]: json.load(open(f))["ground_truth"] for f in glob.glob(f"{W}/keys/*.json")}
tr = lambda g: any(v for c in g.values() for v in c.values())
PUB = [s for s in keys if tr(keys[s])]  # untouched bases are forced to zero anyway
def prior(ex):
    ks = [g for s, g in keys.items() if s != ex and tr(g)]; n = len(ks)
    return {t: {c: (sum(g[c][t] for g in ks) + .05) / (n + .5) for c in caps} for t in T}
def zf(p):
    F = global_feature(load_item_scores(p)); sd = np.std([v for cc in F.values() for tt in cc.values() for v in tt.values()])
    return {"henryac/" + s: {c: {t: v / sd for t, v in tt.items()} for c, tt in cc.items()} for s, cc in F.items()}
Z = {"R": zf(f"{W}/celene/data/scores_reasoning/*.json"), "A": zf(f"{W}/scores/*.json")}
g = lambda Zs, s, c, t: Zs.get(s, {}).get(c, {}).get(t, 0.0)
lg = lambda p: math.log(p / (1 - p)); sg = lambda x: 1 / (1 + math.exp(-x))
P = {s: prior(s) for s in PUB}
def loss(b, studs):
    ll = br = n = 0
    for s in studs:
        for t in T:
            for c in caps:
                x = lg(P[s][t][c]) + sum(b[k] * g(Z[k], s, c, t) for k in b)
                p = min(max(sg(x), 1e-4), 1 - 1e-4); y = keys[s][c][t]
                ll -= y * math.log(p) + (1 - y) * math.log(1 - p); br += (p - y) ** 2; n += 1
    return ll / n, br / n
GRID = {"R": [x / 4 for x in range(0, 25)], "A": [x / 4 for x in range(-8, 25)]}
import itertools
for combo in [(), ("A",), ("R",), ("R", "A")]:
    cands = [dict(zip(combo, v)) for v in itertools.product(*[GRID[k] for k in combo])]
    tot = np.zeros(2); per = []
    for s in PUB:
        b = min(cands, key=lambda b: loss(b, [o for o in PUB if o != s])[0])
        l = loss(b, [s]); tot += l; per.append(l[0])
    tot /= len(PUB)
    print(f"{'prior + ' + '+'.join(combo) if combo else 'prior only':18s} logloss {tot[0]:.4f}  brier {tot[1]:.4f}  per-student " + " ".join(f"{x:.3f}" for x in per))
