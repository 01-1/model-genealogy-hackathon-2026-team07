"""Combine two likelihood-evidence files (row z-score each, average) for students present in both. usage: idio_combine.py a.json b.json out.json"""
import json, sys, statistics as st
A = json.load(open(sys.argv[1]))["unmix"]; B = json.load(open(sys.argv[2]))["unmix"]; out = {}
def z(row):
    m = st.mean(row.values()); sd = st.pstdev(row.values()) or 1.0; return {t: (v - m) / sd for t, v in row.items()}
for s in A:
    if s in B:
        za, zb = z(A[s]), z(B[s]); out[s] = {t: (za[t] + zb[t]) / 2 for t in za if t in zb}
json.dump({"unmix": out}, open(sys.argv[3], "w")); print("combined", len(out))
