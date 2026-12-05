"""Build and dry-run submission variants on the full public set.
Variant = (flat prior p0 on every teacher, evidence boosts from DiD, control handling).
Evidence per (student, teacher) = min over caps of DiD z (most negative = strongest).
Control handling: 'oracle' uses public labels (ceiling estimate); 'rule' uses the min-z
threshold; 'none' treats everyone as distilled."""
import argparse
import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.calibrate_submit import C, S, T, compute_did, is_control, load_scores, zrows  # noqa: E402
from mg.probe_scoring import post  # noqa: E402


def build(z, p0, boosts, ctrl_mode, thr, cap_override):
    sub = {}
    for sid in S:
        if S[sid]["split"] == "public" and ctrl_mode == "oracle" and is_control(sid):
            sub[sid] = {}; continue
        if sid not in z or not z[sid]:
            sub[sid] = {t: p0 for t in T} if p0 > 0 else {}; continue
        if ctrl_mode == "rule" and min(z[sid].values()) > thr:
            sub[sid] = {}; continue
        ev = {t: min(z[sid][(c, t)] for c in C if (c, t) in z[sid]) for t in T if any((c, t) in z[sid] for c in C)}
        order = sorted(ev, key=lambda t: ev[t])
        pred = {t: p0 for t in T} if p0 > 0 else {}
        for rank, pb in enumerate(boosts):
            if rank < len(order):
                pred[order[rank]] = max(pred.get(order[rank], 0), pb)
        if cap_override:
            # per-capability: boost the single lowest-z teacher in each row
            for c in C:
                row = {t: z[sid][(c, t)] for t in T if (c, t) in z[sid]}
                if not row: continue
                tb = min(row, key=row.get)
                pred.setdefault(c, {})
                if isinstance(pred.get(c), dict):
                    pred[c][tb] = max(pred.get(tb, 0) if isinstance(pred.get(tb), (int, float)) else 0, cap_override)
        sub[sid] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pred.items()}
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.expanduser("~/work/scores"))
    ap.add_argument("--base-scores", default=os.path.join(ROOT, "data", "base_scores"))
    ap.add_argument("--thr", type=float, default=2.25)
    ap.add_argument("--save", help="variant name to write to data/submission.json")
    ap.add_argument("--only", help="|-separated variant names to run")
    ap.add_argument("--fallback-scores", help="secondary scores dir (e.g. response-text) for students missing primary")
    args = ap.parse_args()
    scores = load_scores(args.scores)
    base = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(args.base_scores, "*.json"))}
    did, mode = compute_did(scores, base)
    z = zrows(did)
    zfb = None
    if args.fallback_scores:
        zfb = zrows(compute_did(load_scores(args.fallback_scores), base)[0])
    # evidence-mapped variants: teacher-wide p = f(min z across caps)
    def mapped(z, lo, hi, p_lo, p_hi, ctrl_mode, cap_hi=None, zfb=None):
        sub = {}
        for sid in S:
            if S[sid]["split"] == "public" and ctrl_mode == "oracle" and is_control(sid):
                sub[sid] = {}; continue
            if (sid not in z or not z[sid]) and zfb and zfb.get(sid):
                z = dict(z); z[sid] = zfb[sid]  # fall back to secondary evidence
            if sid not in z or not z[sid]:
                sub[sid] = {t: p_lo for t in T}; continue
            pred = {}
            for t in T:
                zs = [z[sid][(c, t)] for c in C if (c, t) in z[sid]]
                if not zs: continue
                e = min(zs)  # most negative = strongest evidence
                frac = min(1.0, max(0.0, (lo - e) / (lo - hi)))  # 0 at e>=lo, 1 at e<=hi
                pred[t] = round(p_lo + frac * (p_hi - p_lo), 3)
            if cap_hi is not None:
                for c in C:
                    row = {t: z[sid][(c, t)] for t in T if (c, t) in z[sid]}
                    for t, v in row.items():
                        if v <= cap_hi[0]:
                            pred.setdefault(c, {})[t] = max(pred.get(t, 0), cap_hi[1]) if isinstance(pred.get(c), dict) else cap_hi[1]
            sub[sid] = pred
        return sub
    variants = {
        "all_empty": (0.0, [], "none", None),
        "flat0.3_oracle_ctrl": (0.3, [], "oracle", None),
        "flat0.3_no_ctrl": (0.3, [], "none", None),
        "flat0.2_oracle": (0.2, [], "oracle", None),
        "flat0.4_oracle": (0.4, [], "oracle", None),
        "flat0.3+top1=.6_oracle": (0.3, [0.6], "oracle", None),
        "flat0.3+top2=.6/.45_oracle": (0.3, [0.6, 0.45], "oracle", None),
        "flat0.3+top3=.6/.5/.4_oracle": (0.3, [0.6, 0.5, 0.4], "oracle", None),
        "flat0.3+top2+cap.7_oracle": (0.3, [0.6, 0.45], "oracle", 0.7),
        "flat0.3+top2_rulectrl": (0.3, [0.6, 0.45], "rule", None),
    }
    pub = [s for s in S if S[s]["split"] == "public"]
    results = {}
    mapped_variants = {
        "map z[-1,-2.5]->p[.2,.8]": (-1.0, -2.5, 0.2, 0.8),
        "map z[-0.5,-2]->p[.2,.8]": (-0.5, -2.0, 0.2, 0.8),
        "map z[-1,-2]->p[.25,.9]": (-1.0, -2.0, 0.25, 0.9),
        "map z[-1,-2.5]->p[.15,.7]": (-1.0, -2.5, 0.15, 0.7),
        "map z[-1.5,-2.5]->p[.3,.9]": (-1.5, -2.5, 0.3, 0.9),
        "map z[-0.5,-2]->p[.2,.8] +cap(z<=-2:.85)": (-0.5, -2.0, 0.2, 0.8, (-2.0, 0.85)),
        "map z[-0.5,-2]->p[.2,.8] +cap(z<=-1.5:.7)": (-0.5, -2.0, 0.2, 0.8, (-1.5, 0.7)),
        "map z[-0.5,-2]->p[.2,.8] +cap(z<=-2.5:.95)": (-0.5, -2.0, 0.2, 0.8, (-2.5, 0.95)),
    }
    for name, spec in mapped_variants.items():
        if args.only and name not in args.only.split("|"): continue
        lo, hi, plo, phi = spec[:4]; cap_hi = spec[4] if len(spec) > 4 else None
        sub = mapped(z, lo, hi, plo, phi, "oracle", cap_hi, zfb)
        r = post({k: sub[k] for k in pub}, dry_run=True)
        results[name] = r["public_score"]
        per = " ".join(f"{k[8:12]}:{v:5.1f}" for k, v in sorted(r["public_student_scores"].items()))
        print(f"{name:32s} {r['public_score']:7.3f}   {per}", flush=True)
        if args.save == name:
            json.dump(sub, open(os.path.join(ROOT, "data", "submission.json"), "w"), indent=1); print("   saved")
    for name, (p0, boosts, cm, co) in variants.items():
        if args.only and name not in args.only.split("|"): continue
        sub = build(z, p0, boosts, cm, args.thr, co)
        r = post({k: sub[k] for k in pub}, dry_run=True)
        results[name] = r["public_score"]
        per = " ".join(f"{k[8:12]}:{v:5.1f}" for k, v in sorted(r["public_student_scores"].items()))
        print(f"{name:32s} {r['public_score']:7.3f}   {per}", flush=True)
        if args.save == name:
            json.dump(sub, open(os.path.join(ROOT, "data", "submission.json"), "w"), indent=1)
            print("   saved as data/submission.json")
    json.dump(results, open(os.path.join(ROOT, "data", "variants.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
