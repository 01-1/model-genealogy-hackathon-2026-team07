"""Rotation test follow-up: where does the true with-large / no-large split of the ten 12B students rank among
all 210 ways of splitting them 6/4?  Reads data/rot/rot_results<tag>.npz (matrices from rot_test.py).
Usage: clsenv/bin/python mg/rot_perm.py [tag ...]"""
import itertools
import sys

import numpy as np

M_LARGE = ["d0f25bd6", "3ebcc2a7", "5ca812ab", "fcc75b6a", "b38a459a", "c65c6abf"]
L_LARGE = ["d3b3835d", "fc7a68f0", "f1a05bbd"]
for tag in sys.argv[1:] or ["", "_z"]:
    z = np.load(f"/home/team07/work/celene/data/rot/rot_results{tag}.npz")
    Ms, Ls = list(z["Ms"]), list(z["Ls"]); iLL = [Ls.index(s) for s in L_LARGE]; iLU = [i for i in range(len(Ls)) if i not in iLL]
    true = tuple(sorted(Ms.index(m) for m in M_LARGE))
    print(f"\n## tag '{tag}': gap for the true 6/4 split, and its rank among all 210 splits (1 = largest)\n")
    print("| depth | method | shifts | metric | true gap | null 2.5%..97.5% | rank/210 | one-sided p |"); print("|---|---|---|---|---|---|---|---|")
    for lm in ("L12", "L24", "L36"):
        for n in ("ridge_a0.01", "proc256", "procw256"):
            for met in ("per", "mean"):
                A = z[f"{lm}|{n}|fit|{met}"]
                for c, cn in ((0, "raw"), (1, "centred")):
                    v = A[c][:, iLL].mean(1); gaps = {}
                    for g in itertools.combinations(range(len(Ms)), 6):
                        o = [i for i in range(len(Ms)) if i not in g]; gaps[g] = v[list(g)].mean() - v[o].mean()
                    arr = np.array(list(gaps.values())); t = gaps[true]
                    print(f"| {lm} | {n} | {cn} | {met} | {t:+.4f} | {np.percentile(arr, 2.5):+.4f}..{np.percentile(arr, 97.5):+.4f} | {(arr > t).sum() + 1} | {(arr >= t).mean():.3f} |")
    print("\nPer-12B-student mean similarity (centred shifts, mean per-item cosine) to the 31B large-only trio | to the unknown trio:\n")
    for lm in ("L24", "L36"):
        for n in ("ridge_a0.01", "proc256"):
            A = z[f"{lm}|{n}|fit|per"][1]
            print(f"{lm} {n}: " + "; ".join(f"{m}{'+L' if m in M_LARGE else '-L'} {A[i, iLL].mean():+.3f}|{A[i, iLU].mean():+.3f}" for i, m in enumerate(Ms)))
