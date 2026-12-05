"""Preference probe evaluation. rating(s,t) = mean grade student s gives teacher t's text. Signal = row-centred rating
of s minus row-centred rating of the public reference (control student); null teachers are control teachers."""
import json, glob, os, statistics as st
C = os.path.expanduser("~/work/celene"); S = {k.split("/")[1]: v for k, v in json.load(open(f"{C}/students.json")).items()}
CAPS = ["reasoning", "math", "IF", "agentic"]; T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
P = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{C}/data/pref/*.json")}
def prof(d, field):
    out = {}
    for t, cc in d.get(field, {}).items():
        v = [x for c in cc.values() for x in c.values()]
        if len(v) >= 8: out[t] = st.mean(v)
    return out
def centre(p): m = st.mean(p.values()); return {t: v - m for t, v in p.items()}
def truth(h, t): return any(S[h]["token_truth"][c].get(t) for c in CAPS)
def auc(rows):
    pos = [x for x, y in rows if y]; neg = [x for x, y in rows if not y]
    return (sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))) if pos and neg else float("nan")
refs = [k for k in P if k.startswith("REF_")]; print("models:", len(P), "refs:", refs)
for field in ["reasoning", "response"]:
    R = {r: centre(prof(P[r], field)) for r in refs}
    print(f"\n== grading {field} text.  reference mean ratings: " + "; ".join(r + " " + " ".join(f"{t.replace('null_','N-')}:{v:.1f}" for t, v in sorted(prof(P[r], field).items(), key=lambda kv: -kv[1])) for r in refs[:1]))
    rows_raw, rows_ref, nullv = [], [], []
    for h in sorted(P):
        if h.startswith("REF_") or h not in S: continue
        p = prof(P[h], field); 
        if len(p) < 5: continue
        c = centre(p); d = {t: c[t] - st.mean(R[r].get(t, 0) for r in refs) for t in c}
        tr = S[h].get("token_truth"); lab = ("CONTROL" if tr and not any(x for cc in tr.values() for x in cc.values()) else ",".join(sorted(t for t in T if tr and truth(h, t)))) if tr else "?"
        print(f"   {h[:8]} {S[h]['family']:10s} raw mean {st.mean(p.values()):.2f} | vs reference: " + " ".join(f"{t.replace('null_','N-')}{'*' if tr and t in T and truth(h,t) else ''}:{v:+.2f}" for t, v in sorted(d.items(), key=lambda kv: -kv[1])) + f" | key: {lab}")
        if tr and lab != "CONTROL":
            rows_raw += [(c[t], truth(h, t)) for t in c if t in T]; rows_ref += [(d[t], truth(h, t)) for t in d if t in T]
        nullv += [v for t, v in d.items() if t.startswith("null_")]
    print(f"   teacher-level AUC on public distilled: row-centred {auc(rows_raw):.3f}   minus reference {auc(rows_ref):.3f}   (n={len(rows_ref)}); null teachers vs reference: mean {st.mean(nullv):+.2f} sd {st.pstdev(nullv):.2f}")
