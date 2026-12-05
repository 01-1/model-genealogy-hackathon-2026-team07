"""Maverick-by-grading for every student: centred grade of maverick's ANSWERS minus the same for the public references."""
import json, glob, os, statistics as st
C = os.path.expanduser("~/work/celene"); S = {k.split("/")[1]: v for k, v in json.load(open(f"{C}/students.json")).items()}
P = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{C}/data/pref/*.json")}
def cen(d, field="response"):
    out = {}
    for t, cc in d.get(field, {}).items():
        v = [x for c in cc.values() for x in c.values()]
        if len(v) >= 8: out[t] = st.mean(v)
    m = st.mean(out.values()); return {t: v - m for t, v in out.items()}
ref = [cen(P[r]) for r in P if r.startswith("REF_")]
MAVYES = ["378bfb1c", "d0f25bd6", "9870ba1a", "3ebcc2a7", "5ca812ab", "038c3edb", "a39835e0", "c65c6abf", "b38a459a"]
rows = []
for h in P:
    if h.startswith("REF_") or h not in S: continue
    c = cen(P[h]); 
    if "maverick" not in c: continue
    d = {t: c[t] - st.mean(r.get(t, 0) for r in ref) for t in c}
    tr = S[h].get("token_truth"); key = ""
    if tr: key = "CONTROL" if not any(x for cc in tr.values() for x in cc.values()) else ("key:maverick" if any(tr[cap].get("maverick") for cap in tr) else "key:no maverick")
    elif S[h]["family"] == "gemma4-M": key = "weights: maverick" if h[:8] in MAVYES else "weights: no maverick"
    rows.append((S[h]["family"], -d["maverick"], h[:8], S[h]["split"][:4], d["maverick"], d.get("large3", 0), key))
for fam in ["gemma4-M", "gemma4-L", "gptoss-20b", "apertus-8b"]:
    print(f"\n{fam}: maverick answers, grade vs public reference (and large3 for comparison)")
    for f, _, h, sp, m, l3, key in sorted(rows):
        if f == fam: print(f"   {h} {sp}  maverick {m:+.2f}   large3 {l3:+.2f}   {key}")
