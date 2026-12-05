"""Difference-in-differences on per-item teacher-response losses.

Reads ~/work/scores/<id>.json ({teacher:{cap:{item:loss}}}) and students.json.
For each student, cell (cap, teacher): own = loss - mean over teachers (student effect
removed); ref = same quantity for a control student in the family (public all-zero
student) or the family median; DiD = own - ref. Negative = student unusually fluent
on that teacher's text in that capability.
"""
import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "students.json")))
SCORES_DIR = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/work/scores")
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
C = ["reasoning", "math", "IF", "agentic"]


def load():
    out = {}
    for f in glob.glob(os.path.join(SCORES_DIR, "*.json")):
        h = os.path.basename(f)[:-5]
        if h.startswith("test_"):
            continue
        sid = "henryac/" + h
        if sid in S:
            out[sid] = json.load(open(f))
    return out


def cellmean(d, t, c):
    v = d.get(t, {}).get(c, {})
    return st.mean(v.values()) if v else None


def is_control(sid):
    tr = S[sid].get("token_truth")
    return bool(tr) and not any(x for cc in tr.values() for x in cc.values())


def main():
    scores = load()
    fam = {}
    for sid in scores:
        fam.setdefault(S[sid]["family"], []).append(sid)
    M = {sid: {c: {t: cellmean(d, t, c) for t in T} for c in C} for sid, d in scores.items()}

    def own(sid, c):
        row = M[sid][c]
        mt = st.mean(v for v in row.values() if v is not None)
        return {t: (row[t] - mt) for t in T if row[t] is not None}

    def did(sid):
        f = S[sid]["family"]
        peers = [p for p in fam[f] if p != sid]
        ctrl = [p for p in peers if is_control(p)]
        res, mode = {}, ("ctrl" if ctrl else ("median" if peers else "none"))
        for c in C:
            o = own(sid, c)
            refs = [own(p, c) for p in (ctrl or peers)]
            for t, v in o.items():
                rv = [r[t] for r in refs if t in r]
                ref = (st.mean(rv) if ctrl else st.median(rv)) if rv else 0.0
                res[(c, t)] = v - ref
        return res, mode

    print("scored:", len(scores), "families:", {k: len(v) for k, v in fam.items()})
    allrows = {}
    for sid in sorted(scores, key=lambda s: (S[s]["split"] != "public", S[s]["family"], s)):
        d, mode = did(sid)
        allrows[sid] = {f"{c}|{t}": v for (c, t), v in d.items()}
        tr = S[sid].get("token_truth")
        print(f"== {sid[8:16]} {S[sid]['family']:10s} {S[sid]['split']:7s} ref={mode}")
        for c in C:
            vals = sorted((d[(c, t)], t) for t in T if (c, t) in d)
            truth = {t: tr[c][t] for t in T if tr[c][t]} if tr else None
            print(f"   {c:9s} lowest: " + ", ".join(f"{t}:{v:+.3f}" for v, t in vals[:3]) + f"   | truth: {truth}")
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    json.dump(allrows, open(os.path.join(ROOT, "data", "did.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
