"""Final submission builder.
Evidence per (student, teacher) = min over capabilities of within-row z of DiD, from TRACE
scores; for teachers without traces (maverick, large3) and for students lacking trace
scores, fall back to RESPONSE-text evidence. Teacher-wide probability = logistic(evidence),
fit on labeled public students (teacher used in any capability = positive), LOSO-checked.
Controls: public controls -> {} ; private: {} only if --control-rule triggers (off by default
since the private set appears to contain no controls).
Usage: python mg/final_build.py [--dry] [--save] [--p-floor .15] [--p-cap .9]"""
import argparse
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.calibrate_submit import C, S, T, compute_did, is_control, load_scores, zrows  # noqa: E402
from mg.probe_scoring import post  # noqa: E402

NO_TRACE = {"maverick", "large3"}


def evidence(ztrace, zresp):
    ev = {}
    for sid in S:
        e = {}
        for t in T:
            src = ztrace if (sid in ztrace and ztrace[sid] and t not in NO_TRACE) else zresp
            if sid not in src or not src[sid]:
                continue
            zs = [src[sid][(c, t)] for c in C if (c, t) in src[sid]]
            if zs:
                e[t] = min(zs)
        if e:
            ev[sid] = e
    return ev


def fit(xs, ys, l2=1.0, iters=4000, lr=0.05):
    a, b = -1.0, -1.0
    n = len(xs)
    for _ in range(iters):
        ga = gb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a * x + b)))
            ga += (p - y) * x; gb += (p - y)
        a -= lr * (ga / n + l2 * a / n); b -= lr * (gb / n)
    return a, b


def sig(a, b, x):
    return 1 / (1 + math.exp(-(a * x + b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=os.path.expanduser("~/work/celene/data/scores_reasoning"))
    ap.add_argument("--resp", default=os.path.expanduser("~/work/scores"))
    ap.add_argument("--p-floor", type=float, default=0.15)
    ap.add_argument("--p-cap", type=float, default=0.90)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply fitted log-odds slope (sharpen/soften)")
    args = ap.parse_args()
    zt = zrows(compute_did(load_scores(args.trace), {})[0])
    zr = zrows(compute_did(load_scores(args.resp), {})[0])
    ev = evidence(zt, zr)
    xs, ys, own = [], [], []
    for sid, e in ev.items():
        tr = S[sid].get("token_truth")
        if not tr or is_control(sid):
            continue
        for t, x in e.items():
            xs.append(x); ys.append(1.0 if any(tr[c][t] for c in C) else 0.0); own.append(sid)
    print(f"labeled students={len(set(own))} teacher-pairs={len(xs)} positives={int(sum(ys))}")
    for held in sorted(set(own)):
        a, b = fit([x for x, o in zip(xs, own) if o != held], [y for y, o in zip(ys, own) if o != held])
        ps = sorted(((sig(a, b, x), y, t) for x, y, o, t in zip(xs, ys, own, [t for s2, e in ev.items() for t in e if S[s2].get("token_truth") and not is_control(s2)]) if o == held), reverse=True)
        print(f"  LOSO {held[8:16]}: " + " ".join(f"{t[:5]}{'*' if y else ''}:{p:.2f}" for p, y, t in ps[:6]))
    a, b = fit(xs, ys)
    a *= args.scale
    print(f"logistic: p = sigmoid({a:.3f}*z + {b:.3f});  z=0:{sig(a,b,0):.2f} z=-1:{sig(a,b,-1):.2f} z=-1.5:{sig(a,b,-1.5):.2f} z=-2:{sig(a,b,-2):.2f} z=-2.5:{sig(a,b,-2.5):.2f}")
    sub = {}
    for sid in S:
        if S[sid]["split"] == "public" and is_control(sid):
            sub[sid] = {}; continue
        e = ev.get(sid)
        if not e:
            sub[sid] = {t: args.p_floor for t in T}; continue
        sub[sid] = {t: round(min(args.p_cap, max(args.p_floor, sig(a, b, e[t]))), 3) for t in T if t in e}
        for t in T:
            sub[sid].setdefault(t, args.p_floor)
    n_fb = sum(1 for sid in S if sid not in zt or not zt[sid])
    print(f"students without trace evidence (response fallback or floor): {n_fb}")
    if args.save:
        json.dump(sub, open(os.path.join(ROOT, "data", "submission_final.json"), "w"), indent=1)
        print("saved data/submission_final.json")
    if args.dry:
        pub = [s for s in S if S[s]["split"] == "public"]
        r = post({k: sub[k] for k in pub}, dry_run=True)
        print(f"DRY RUN public_score: {r['public_score']:.3f}   " + " ".join(f"{k[8:12]}:{v:5.1f}" for k, v in sorted(r["public_student_scores"].items())))


if __name__ == "__main__":
    main()
