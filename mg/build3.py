"""Submission candidate 3: trace-likelihood teacher-wide probabilities (as official #2) + identity
overrides from student generations + method-scored controls (no answer-key oracle)."""
import json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from mg.calibrate_submit import C, S, T, compute_did, is_control, load_scores, zrows
from mg.final_build import evidence, fit, sig
from mg.probe_scoring import post
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--save", action="store_true")
ap.add_argument("--oracle-controls", action="store_true"); ap.add_argument("--no-identity", action="store_true")
ap.add_argument("--raw-signals", default=os.path.expanduser("~/work/celene/stylo_copy/raw_signals.json"))
a_ = ap.parse_args()
zt = zrows(compute_did(load_scores(os.path.expanduser("~/work/celene/data/scores_reasoning")), {})[0])
zr = zrows(compute_did(load_scores(os.path.expanduser("~/work/scores")), {})[0])
ev = evidence(zt, zr)
xs, ys = [], []
for sid, e in ev.items():
    tr = S[sid].get("token_truth")
    if not tr or is_control(sid): continue
    for t, x in e.items(): xs.append(x); ys.append(1.0 if any(tr[c][t] for c in C) else 0.0)
a, b = fit(xs, ys); a *= 0.8
FLOOR, CAP = 0.15, 0.9
R = json.load(open(a_.raw_signals)) if os.path.exists(a_.raw_signals) else {}
def identity_override(sid, pred):
    h = sid.split("/")[1]; idd = R.get(h, {}).get("identity", {})
    if not idd: return pred, ""
    note = []
    for t, thr, p in [("inkling", 4, 0.85), ("beam", 3, 0.85), ("ergo", 3, 0.85), ("nemotron", 3, 0.85)]:
        if idd.get(t, 0) >= thr: pred[t] = max(pred.get(t, 0), p); note.append(f"{t}:{idd[t]}")
    m = idd.get("large", 0)  # Mistral mentions count for both large and large3
    if m >= 3: pred["large"] = max(pred.get("large", 0), 0.7); pred["large3"] = max(pred.get("large3", 0), 0.35); note.append(f"mistral:{m}")
    elif m >= 1: pred["large"] = max(pred.get("large", 0), 0.4); note.append(f"mistral:{m}")
    return pred, ",".join(note)
sub, notes = {}, {}
for sid in S:
    if a_.oracle_controls and S[sid]["split"] == "public" and is_control(sid):
        sub[sid] = {}; continue
    e = ev.get(sid)
    pred = {t: round(min(CAP, max(FLOOR, sig(a, b, e[t]))), 3) for t in T if t in e} if e else {}
    for t in T: pred.setdefault(t, FLOOR)
    if not a_.no_identity: pred, notes[sid] = identity_override(sid, pred)
    sub[sid] = {t: round(v, 3) for t, v in pred.items()}
n_id = sum(1 for v in notes.values() if v)
print(f"identity overrides applied to {n_id} students: " + " ".join(f"{k[8:16]}[{v}]" for k, v in notes.items() if v))
if a_.save:
    json.dump(sub, open(os.path.join(ROOT, "data", "submission3.json"), "w"), indent=1); print("saved data/submission3.json")
if a_.dry:
    pub = [s for s in S if S[s]["split"] == "public"]
    r = post({k: sub[k] for k in pub}, dry_run=True)
    print(f"DRY RUN public_score: {r['public_score']:.3f}   " + " ".join(f"{k[8:12]}:{v:5.1f}" for k, v in sorted(r["public_student_scores"].items())))
