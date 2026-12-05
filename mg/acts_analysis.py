"""Representation-delta analysis (T5).
For each family: reference = public control (Gemma) else family mean. delta(student) =
mean-pooled activation (per layer, per teacher-cap block) minus reference. Reports
(1) pairwise cosine of deltas between labeled students (do shared-teacher pairs sit closer?)
(2) per-student, per-cap: which teacher's items moved most (norm of delta restricted to
that teacher's items, relative to the row) — a representation analogue of the DiD.
Usage: python mg/acts_analysis.py [acts_dir]"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "students.json")))
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
C = ["reasoning", "math", "IF", "agentic"]
D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/work/celene/data/acts")


def is_control(sid):
    tr = S[sid].get("token_truth")
    return bool(tr) and not any(x for cc in tr.values() for x in cc.values())


acts = {}
for f in glob.glob(os.path.join(D, "*.npz")):
    h = os.path.basename(f)[:-4]
    sid = "henryac/" + h
    if sid not in S:
        continue
    z = np.load(f)
    acts[sid] = {k: z[k] for k in z.files}
print("loaded", len(acts), "students")
fam = {}
for sid in acts:
    fam.setdefault(S[sid]["family"], []).append(sid)
for f, sids in fam.items():
    layers = [k for k in acts[sids[0]] if k.startswith("L")]
    L = layers[len(layers) // 2]  # middle layer
    # align items across students by key intersection
    keysets = [set(acts[s]["keys"].tolist()) for s in sids]
    common = sorted(set.intersection(*keysets))
    if len(common) < 50:
        print(f"== {f}: too few common items ({len(common)})"); continue
    idx = {s: {k: i for i, k in enumerate(acts[s]["keys"].tolist())} for s in sids}
    X = {s: np.stack([acts[s][L][idx[s][k]] for k in common]) for s in sids}
    ctrl = [s for s in sids if is_control(s)]
    ref = np.mean([X[s] for s in ctrl], axis=0) if ctrl else np.mean([X[s] for s in sids], axis=0)
    delta = {s: X[s] - ref for s in sids}
    print(f"== {f}: {len(sids)} students, {len(common)} items, layer {L}, ref={'ctrl' if ctrl else 'family-mean'}")
    # (1) pairwise cosine of flattened deltas among labeled students
    lab = [s for s in sids if S[s].get("token_truth") and not is_control(s)]
    def teachers(s):
        tr = S[s]["token_truth"]; return {t for c in C for t in T if tr[c][t]}
    for i in range(len(lab)):
        for j in range(i + 1, len(lab)):
            a, b = delta[lab[i]].ravel(), delta[lab[j]].ravel()
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            shared = teachers(lab[i]) & teachers(lab[j])
            print(f"   cos({lab[i][8:16]},{lab[j][8:16]})={cos:+.3f} shared={sorted(shared)}")
    # (2) per-student per-cap: teacher whose items moved most, relative to row
    keyinfo = [k.split("|") for k in common]
    for s in sids:
        if S[s]["split"] != "public" or is_control(s):
            continue
        tr = S[s]["token_truth"]
        print(f"   {s[8:16]} truth=" + str({c: [t for t in T if tr[c][t]] for c in C}))
        for c in C:
            mv = {}
            for t in T:
                ii = [n for n, (tt, cc, _) in enumerate(keyinfo) if tt == t and cc == c]
                if ii:
                    mv[t] = float(np.linalg.norm(delta[s][ii].mean(0)))
            if mv:
                m = np.mean(list(mv.values()))
                rel = sorted(((v / m, t) for t, v in mv.items()), reverse=True)
                print(f"      {c:9s} most-moved: " + " ".join(f"{t[:5]}:{v:.2f}" for v, t in rel[:4]))
