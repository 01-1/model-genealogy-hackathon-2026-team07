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
    args = ap.parse_args()
    scores = load_scores(args.scores)
    base = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(args.base_scores, "*.json"))}
    did, mode = compute_did(scores, base)
    z = zrows(did)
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
    for name, (p0, boosts, cm, co) in variants.items():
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
