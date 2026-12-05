"""Evaluate candidate features for P(cell true) on the labeled public students.
Features per (student, cap, teacher): raw DiD, within-row z, within-row rank, margin to
the next-best teacher, DiD relative to the family's typical spread. Prints per-feature AUC
over labeled cells and shows the DiD rows for selected students."""
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mg.calibrate_submit import C, S, T, compute_did, is_control, load_scores  # noqa: E402
import glob  # noqa: E402

scores = load_scores(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/work/scores"))
base = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "data", "base_scores", "*.json"))}
did, mode = compute_did(scores, base)


def auc(pairs):
    pos = [x for x, y in pairs if y]; neg = [x for x, y in pairs if not y]
    if not pos or not neg: return float("nan")
    wins = sum((p < n) + 0.5 * (p == n) for p in pos for n in neg)  # lower = more evidence
    return wins / (len(pos) * len(neg))


feats = {"raw": [], "z": [], "rank": [], "margin": [], "raw_minus_rowmin2": []}
for sid, d in did.items():
    tr = S[sid].get("token_truth")
    if not tr or is_control(sid): continue
    for c in C:
        row = {t: d[(c, t)] for t in T if (c, t) in d}
        if len(row) < 3: continue
        vals = sorted(row.values()); m, s = st.mean(vals), st.pstdev(vals) or 1e-6
        for t, v in row.items():
            y = 1 if tr[c][t] else 0
            others = sorted(x for tt, x in row.items() if tt != t)
            feats["raw"].append((v, y)); feats["z"].append(((v - m) / s, y))
            feats["rank"].append((vals.index(v), y)); feats["margin"].append((v - others[0], y))
            feats["raw_minus_rowmin2"].append((v - st.median(vals), y))
print("AUC (lower feature value = more evidence of distillation):")
for k, v in feats.items(): print(f"  {k:20s} AUC={auc(v):.3f}  n={len(v)} pos={sum(y for _, y in v)}")
print()
for sid in ["henryac/d3b3835d3dc148b9a89afae76e9b559a", "henryac/fc7a68f0c333419bad1899a077b74179", "henryac/d0f25bd646a345d3823c4b1b238c7103", "henryac/378bfb1c096146f58c5224584dffc505", "henryac/fe289b95ac2a4133860f62031ced63dd"]:
    if sid not in did: continue
    tr = S[sid]["token_truth"]; d = did[sid]
    print(f"== {sid[8:16]} {S[sid]['family']} ref={mode[sid]}")
    for c in C:
        row = sorted((d[(c, t)], t) for t in T if (c, t) in d)
        truth = {t: int(tr[c][t]) for t in T if tr[c][t]}
        print(f"   {c:9s} " + " ".join(f"{t[:5]}:{v:+.2f}{'*' if tr[c][t] else ''}" for v, t in row) + f"   truth={truth}")
