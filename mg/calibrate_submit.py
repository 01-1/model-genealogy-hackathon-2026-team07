"""DiD scores -> calibrated probabilities -> submission JSON (+ optional public dry run).

Steps
1. Load per-item losses, compute DiD per (student, cap, teacher) as in did_analysis.py,
   using: public all-zero control if the family has one; else a base-model score file
   (data/base_scores/<family>.json) if present; else family median.
2. Standardize DiD within each (student, cap) row: z = (did - row_mean) / row_std.
3. Fit a 1-D logistic map z -> P(cell true) on the public labeled students (leave-one-
   student-out CV reported), then apply to all students.
4. Control detection: if a student's strongest evidence (min z over all cells) is
   weaker than the weakest-evidence true cell among publics by a margin, predict {}.
5. Write data/submission.json; with --dry, score the public subset.
"""
import argparse
import glob
import json
import math
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.probe_scoring import post  # noqa: E402

S = json.load(open(os.path.join(ROOT, "students.json")))
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
C = ["reasoning", "math", "IF", "agentic"]
PEER_REF = os.environ.get("PEER_REF", "1") == "1"


def load_scores(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*.json")):
        h = os.path.basename(f)[:-5]
        if h.startswith("test_"):
            continue
        if "henryac/" + h in S:
            out["henryac/" + h] = json.load(open(f))
    return out


def cellmean(d, t, c):
    v = d.get(t, {}).get(c, {})
    return st.mean(v.values()) if v else None


def is_control(sid):
    tr = S[sid].get("token_truth")
    return bool(tr) and not any(x for cc in tr.values() for x in cc.values())


def own_row(M, c):
    row = M[c]
    vals = [v for v in row.values() if v is not None]
    mt = st.mean(vals)
    return {t: row[t] - mt for t in T if row[t] is not None}


def compute_did(scores, base_scores):
    M = {sid: {c: {t: cellmean(d, t, c) for t in T} for c in C} for sid, d in scores.items()}
    B = {fam: {c: {t: cellmean(d, t, c) for t in T} for c in C} for fam, d in base_scores.items()}
    fam = {}
    for sid in scores:
        fam.setdefault(S[sid]["family"], []).append(sid)
    did, mode = {}, {}
    for sid in scores:
        f = S[sid]["family"]
        peers = [p for p in fam[f] if p != sid]
        ctrl = [p for p in peers if is_control(p)]
        labeled = [p for p in peers if S[p].get("token_truth") and not is_control(p)]
        force = os.environ.get("REF_MODE")  # ctrl | median | base | (unset = auto) | per-family via FAMILY_REF
        fam_ref = json.loads(os.environ.get("FAMILY_REF", "{}"))
        if f in fam_ref:
            force = fam_ref[f]
        if force == "median" and peers:
            refs = [M[p] for p in peers]; mode[sid] = "median"
        elif ctrl and force in (None, "", "ctrl", "auto"):
            refs = [M[p] for p in ctrl]; mode[sid] = "ctrl"
        elif f in B:
            refs = [B[f]]; mode[sid] = "base"
        else:
            refs = [M[p] for p in peers]; mode[sid] = "median" if peers else "none"
        did[sid] = {}
        for c in C:
            o = own_row(M[sid], c)
            rr = [own_row(r, c) for r in refs] if refs else []
            for t, v in o.items():
                rv = [r[t] for r in rr if t in r]
                ref = (st.median(rv) if mode[sid] == "median" else st.mean(rv)) if rv else 0.0
                if PEER_REF and labeled:
                    # labeled distilled peers NOT distilled from t (in any capability): their
                    # own(c,t) estimates the generic "distilled at all" shift for teacher t
                    pr = [own_row(M[p], c)[t] for p in labeled
                          if not any(S[p]["token_truth"][cc][t] for cc in C) and t in own_row(M[p], c)]
                    if pr:
                        ref = st.mean(pr); mode[sid] = mode[sid].split("+")[0] + "+peer"
                did[sid][(c, t)] = v - ref
    return did, mode


def zrows(did):
    z = {}
    for sid, d in did.items():
        z[sid] = {}
        for c in C:
            vals = [d[(c, t)] for t in T if (c, t) in d]
            if len(vals) < 3:
                continue
            m, s = st.mean(vals), (st.pstdev(vals) or 1e-6)
            for t in T:
                if (c, t) in d:
                    z[sid][(c, t)] = (d[(c, t)] - m) / s
    return z


def fit_logistic(xs, ys, l2=0.5, iters=3000, lr=0.05):
    a, b = 0.0, -2.0
    for _ in range(iters):
        ga = gb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a * x + b)))
            ga += (p - y) * x; gb += (p - y)
        ga = ga / len(xs) + l2 * a / len(xs); gb /= len(xs)
        a -= lr * ga; b -= lr * gb
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.expanduser("~/work/scores"))
    ap.add_argument("--base-scores", default=os.path.join(ROOT, "data", "base_scores"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--cap-prob", type=float, default=0.95)
    ap.add_argument("--floor", type=float, default=0.02, help="drop probs below this")
    ap.add_argument("--control-margin", type=float, default=0.5)
    args = ap.parse_args()
    scores = load_scores(args.scores)
    base = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(args.base_scores, "*.json"))}
    did, mode = compute_did(scores, base)
    z = zrows(did)
    # training data from public labeled, non-control students
    xs, ys, owners = [], [], []
    for sid in z:
        tr = S[sid].get("token_truth")
        if not tr or is_control(sid):
            continue
        for (c, t), v in z[sid].items():
            xs.append(v); ys.append(1.0 if tr[c][t] else 0.0); owners.append(sid)
    print(f"students scored={len(scores)} labeled-nonctrl={len(set(owners))} cells={len(xs)} positives={int(sum(ys))}")
    # LOSO CV
    for held in sorted(set(owners)):
        a, b = fit_logistic([x for x, o in zip(xs, owners) if o != held], [y for y, o in zip(ys, owners) if o != held])
        ps = [(1 / (1 + math.exp(-(a * x + b))), y, x) for x, y, o in zip(xs, ys, owners) if o == held]
        brier = st.mean((p - y) ** 2 for p, y, _ in ps)
        top = sorted(ps, key=lambda r: -r[0])[:5]
        print(f"  LOSO {held[8:16]} ref={mode[held]:6s} brier={brier:.3f} top5: " + " ".join(f"{'T' if y else 'f'}{p:.2f}(z{x:+.1f})" for p, y, x in top))
    a, b = fit_logistic(xs, ys)
    print(f"logistic: p = sigmoid({a:.3f} * z + {b:.3f})  -> z=-1:{1/(1+math.exp(-(a*-1+b))):.2f} z=-2:{1/(1+math.exp(-(a*-2+b))):.2f} z=-3:{1/(1+math.exp(-(a*-3+b))):.2f}")
    # control threshold: weakest true-cell evidence among publics
    true_z = [x for x, y in zip(xs, ys) if y]
    weakest_true = max(true_z) if true_z else -1.0
    thr = weakest_true + args.control_margin
    print(f"control rule: predict {{}} if min z over cells > {thr:.2f} (weakest public true cell z={weakest_true:.2f})")
    sub, info = {}, {}
    for sid in S:
        if sid not in z or not z[sid]:
            sub[sid] = {}; info[sid] = "unscored"; continue
        mz = min(z[sid].values())
        if mz > thr:
            sub[sid] = {}; info[sid] = f"control? minz={mz:+.2f}"; continue
        pred = {}
        for c in C:
            row = {}
            for t in T:
                if (c, t) not in z[sid]:
                    continue
                p = 1 / (1 + math.exp(-(a * z[sid][(c, t)] + b)))
                p = min(p, args.cap_prob)
                if p >= args.floor:
                    row[t] = round(p, 4)
            if row:
                pred[c] = row
        sub[sid] = pred; info[sid] = f"ref={mode[sid]} minz={mz:+.2f}"
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    json.dump(sub, open(os.path.join(ROOT, "data", "submission.json"), "w"), indent=1)
    json.dump({"a": a, "b": b, "thr": thr, "info": info}, open(os.path.join(ROOT, "data", "submission_info.json"), "w"), indent=1)
    n_empty = sum(1 for v in sub.values() if not v)
    print(f"wrote data/submission.json: {len(sub)} students, {n_empty} empty")
    for sid, i in info.items():
        if "control" in i or i == "unscored":
            print("  ", sid[8:16], S[sid]["split"], i)
    if args.dry:
        pub = {k: v for k, v in sub.items() if S[k]["split"] == "public"}
        r = post(pub, dry_run=True)
        print("DRY RUN public_score:", round(r["public_score"], 3))
        for k, v in sorted(r["public_student_scores"].items()):
            print(f"   {k[8:16]} {v:7.3f}  {info[k]}")


if __name__ == "__main__":
    main()
