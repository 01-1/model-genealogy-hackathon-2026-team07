"""Isolation check: teacher-level AUC of trace likelihood on public distilled students with
(a) no reference at all (own-row only), (b) own-row minus the student's own null-teacher mean,
(c) family-median reference (not isolation; for comparison)."""
import json, glob, os, statistics as st
W = os.path.expanduser("~/work/celene"); os.chdir(W)
S = {k.split("/")[1]: v for k, v in json.load(open("students.json")).items()}
ld = lambda d: {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(d + "/*.json")}
R = ld("data/scores_reasoning"); N = ld("data/scores_null"); CAPS = ["reasoning", "math", "IF", "agentic"]
def cm(d, t, c):
    v = d.get(t, {}).get(c, {}); return st.mean(v.values()) if v else None
def own(h, c, with_null=False):
    r = {t: cm(R[h], t, c) for t in R[h]}
    if with_null and h in N: r.update({t: cm(N[h], t, c) for t in N[h]})
    r = {t: v for t, v in r.items() if v is not None}
    if len(r) < 3: return {}
    real = [v for t, v in r.items() if not t.startswith("null")]; m = st.mean(real)
    return {t: v - m for t, v in r.items()}
def auc(pairs):
    pos = [x for x, y in pairs if y]; neg = [x for x, y in pairs if not y]
    if not pos or not neg: return float("nan")
    return sum((p < n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))  # lower = more teacher-like
pub = [h for h in R if S.get(h, {}).get("token_truth") and any(x for cc in S[h]["token_truth"].values() for x in cc.values())]
print("public distilled with trace scores:", [h[:8] for h in pub])
def truth(h, t): return any(S[h]["token_truth"][c].get(t) for c in CAPS)
A, B, C, D = [], [], [], []
TRACE_NULLS = ("null_deepseek", "null_cohere", "null_gemini37")
for h in pub:
    fam = [o for o in R if o != h and S.get(o, {}).get("family") == S[h]["family"]]
    ev_a, ev_b, ev_c = {}, {}, {}
    for c in CAPS:
        o = own(h, c, True)
        nulls = [v for t, v in o.items() if t in TRACE_NULLS]
        for t, v in o.items():
            if t.startswith("null") or t == "llama405": continue
            ev_a.setdefault(t, []).append(v)
            if nulls: ev_b.setdefault(t, []).append(v - st.mean(nulls))
            vals = [own(x, c).get(t) for x in fam]; vals = [x for x in vals if x is not None]
            if len(vals) >= 2: ev_c.setdefault(t, []).append(v - st.median(vals))
    for ev, acc in [(ev_a, A), (ev_b, B), (ev_c, C)]:
        for t, vs in ev.items(): acc.append((min(vs), truth(h, t)))
    row = lambda ev: " ".join(f"{t}{'*' if truth(h,t) else ''}:{min(v):+.2f}" for t, v in sorted(ev.items(), key=lambda kv: min(kv[1])))
    print(f"\n{h[:8]} {S[h]['family']}\n  none : {row(ev_a)}\n  null : {row(ev_b) if ev_b else '(no null scores)'}\n  famed: {row(ev_c) if ev_c else '(n/a)'}")
print(f"\nteacher-level AUC  no reference: {auc(A):.3f} (n={len(A)})   minus own trace-null mean: {auc(B):.3f} (n={len(B)})   family median: {auc(C):.3f} (n={len(C)})")
