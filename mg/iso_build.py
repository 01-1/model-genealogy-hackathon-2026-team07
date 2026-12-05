"""ISOLATION-TRACK forecast. Uses, per student: its own likelihood of teacher text, its own answers to
"who are you", and its own think blocks. Reference = unrelated PUBLIC models of a different architecture
(control student) + closed-weight NULL teachers (control teachers). No base model, no sibling students,
no weight comparison. Public answer keys are used only to fit 3 calibration parameters (leave-one-out).
usage: iso_build.py --refs qwen25_7b,phi4 [--dry] [--save path]"""
import json, glob, os, sys, math, argparse, statistics as st, subprocess
ap = argparse.ArgumentParser(); ap.add_argument("--refs", default="qwen25_7b"); ap.add_argument("--dry", action="store_true")
ap.add_argument("--save"); ap.add_argument("--mode", default="z", choices=["z", "ts"]); ap.add_argument("--no-id", action="store_true"); ap.add_argument("--no-think", action="store_true"); ap.add_argument("--lik"); ap.add_argument("--lik-key", default="unmix"); ap.add_argument("--gate"); ap.add_argument("--gate-r2", type=float, default=0.47)
a = ap.parse_args()
W = os.path.expanduser("~/work"); C = f"{W}/celene"; CAPS = ["reasoning", "math", "IF", "agentic"]
S = json.load(open(f"{C}/students.json")); H = {k.split("/")[1]: k for k in S}
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]; TRACE_T = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]; RESP_ONLY = ["maverick", "large3"]
TRACE_NULL = ["null_deepseek", "null_cohere", "null_gemini37"]; RESP_NULL = ["null_haiku", "null_gemini", "null_gpt41mini", "null_nova2"]
ld = lambda p: json.load(open(p)) if os.path.exists(p) else {}
def cm(d, t, c):
    v = d.get(t, {}).get(c, {}); v = list(v.values()) if isinstance(v, dict) else list(v or [])
    return st.mean(v) if len(v) >= 5 else None
def rowz(vals):
    xs = [v for v in vals.values() if v is not None]
    if len(xs) < 4: return {}
    m = st.median(xs); sd = st.pstdev(xs) or 1.0
    return {t: (v - m) / sd for t, v in vals.items() if v is not None}
def theil(xs, ys):
    sl = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]]
    b = st.median(sl) if sl else 1.0; a_ = st.median([y - b * x for x, y in zip(xs, ys)]); return a_, b
REF = {r: {"trace": ld(f"{C}/data/scores_ref/{r}__trace.json"), "null": ld(f"{C}/data/scores_ref/{r}__null.json"),
           "resp": ld(f"{C}/data/scores_ref/{r}__resp.json"), "nullresp": ld(f"{C}/data/scores_ref/{r}__nullresp.json")} for r in a.refs.split(",")}
REF = {r: v for r, v in REF.items() if v["trace"] or v["resp"]}; print("references:", list(REF), file=sys.stderr)
def view(stu_real, stu_null, ref_real, ref_null, teachers, nulls, c):
    """evidence per teacher for one cap in one view: student's row vs reference's row, on the same texts"""
    ms = {t: cm(stu_real, t, c) for t in teachers}; ms.update({t: cm(stu_null, t, c) for t in nulls})
    mr = {t: cm(ref_real, t, c) for t in teachers}; mr.update({t: cm(ref_null, t, c) for t in nulls})
    keys = [t for t in ms if ms[t] is not None and mr.get(t) is not None]
    if len(keys) < 4: return {}, []
    if a.mode == "z":
        zs = rowz({t: ms[t] for t in keys}); zr = rowz({t: mr[t] for t in keys}); ev = {t: zs[t] - zr[t] for t in keys}
    else:
        a_, b = theil([mr[t] for t in keys], [ms[t] for t in keys]); res = {t: ms[t] - (a_ + b * mr[t]) for t in keys}
        sd = st.pstdev(res.values()) or 1.0; ev = {t: v / sd for t, v in res.items()}
    return {t: ev[t] for t in keys if t in teachers}, [ev[t] for t in keys if t in nulls]
def likelihood_evidence(h):
    tr = ld(f"{C}/data/scores_reasoning/{h}.json"); rs = ld(f"{W}/scores/{h}.json"); nl = ld(f"{C}/data/scores_null/{h}.json")
    out, nullv = {}, []
    for r, R in REF.items():
        for c in CAPS:
            e1, n1 = view(tr, nl, R["trace"], R["null"], TRACE_T, TRACE_NULL, c) if tr else ({}, [])
            e2, n2 = view(rs, nl, R["resp"], R["nullresp"], T, RESP_NULL, c) if rs else ({}, [])
            for t, v in e1.items(): out.setdefault(t, []).append(v)
            for t in RESP_ONLY:
                if t in e2: out.setdefault(t, []).append(e2[t])
            nullv += n1
    # teacher-level: mean of the two most teacher-like (lowest) caps, averaged over references
    ev = {}
    for t, vs in out.items():
        vs = sorted(vs); k = max(1, len(vs) // 2); ev[t] = st.mean(vs[:k])
    return ev, nullv
RS = ld(f"{C}/stylo_copy/raw_signals.json"); RS2 = ld(f"{W}/stylo/raw_signals.json"); RS = RS2 if len(RS2) >= len(RS) else RS
TV = {k.split("/")[-1]: v for k, v in ld(f"{C}/data/think_votes.json").items()}
def ident(h, t):
    idd = RS.get(h, {}).get("identity", {}); n = idd.get("large", 0) if t in ("large", "large3") else idd.get(t, 0)
    if t in ("maverick", "muse"): return 0.0          # shared "Meta" pattern, uninformative
    return math.log1p(n) * (0.5 if t == "large3" else 1.0)
def think(h, t):
    v = TV.get(h, {})
    return (v.get(t, 0.0) - 1.0 / 7) if v and t in v else 0.0
LIK = json.load(open(a.lik))[a.lik_key] if a.lik else None
feats, nullpool = {}, []
for h, sid in H.items():
    if not S[sid].get("arch") and not os.path.exists(f"{C}/data/scores_reasoning/{h}.json") and not os.path.exists(f"{W}/scores/{h}.json"): continue
    ev, nv = likelihood_evidence(h); nullpool += nv
    if LIK is not None:
        row = LIK.get(sid, {}); mx = max(row.values()) if row else 0.0; sd = (sum(v * v for v in row.values()) / max(1, len(row))) ** 0.5 or 1.0
        ev = {t: -row[t] / sd for t in row}
    feats[sid] = {t: (ev.get(t), 0.0 if a.no_id else ident(h, t), 0.0 if a.no_think else think(h, t)) for t in T}
def truth(sid, t): return any(S[sid]["token_truth"][c].get(t) for c in CAPS)
pub = [sid for sid in feats if S[sid].get("token_truth")]; dist = [s for s in pub if any(truth(s, t) for t in T)]
def auc(rows):
    pos = [x for x, y in rows if y]; neg = [x for x, y in rows if not y]
    return sum((p < n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg))
rows = [(feats[s][t][0], truth(s, t)) for s in dist for t in T if feats[s][t][0] is not None]
rows_tr = [(feats[s][t][0], truth(s, t)) for s in dist for t in TRACE_T if feats[s][t][0] is not None]
print(f"likelihood evidence, teacher-level AUC on public distilled: all teachers {auc(rows):.3f} (n={len(rows)}), trace teachers {auc(rows_tr):.3f} (n={len(rows_tr)})", file=sys.stderr)
if nullpool: print(f"null-teacher evidence: mean {st.mean(nullpool):+.2f} sd {st.pstdev(nullpool):.2f} n={len(nullpool)}", file=sys.stderr)
for s in dist:
    print("  ", s.split("/")[1][:8], S[s]["family"], " ".join(f"{t}{'*' if truth(s,t) else ''}:{feats[s][t][0]:+.2f}" for t in sorted(T, key=lambda t: feats[s][t][0] if feats[s][t][0] is not None else 9) if feats[s][t][0] is not None), file=sys.stderr)
# ---- 4-parameter logistic, flat prior (no per-teacher base rates), fitted on public students
def fit(train):
    X = [(1.0, -(feats[s][t][0] or 0.0), feats[s][t][1], feats[s][t][2]) for s in train for t in T]; Y = [1.0 if truth(s, t) else 0.0 for s in train for t in T]
    w = [-1.0, 0.5, 0.5, 0.5]
    for _ in range(3000):
        g = [0.0] * 4
        for x, y in zip(X, Y):
            p = 1 / (1 + math.exp(-sum(wi * xi for wi, xi in zip(w, x))))
            for k in range(4): g[k] += (p - y) * x[k]
        w = [wi - 0.05 * (gi / len(X) + 0.01 * (wi if k else 0)) for k, (wi, gi) in enumerate(zip(w, g))]
    return w
def prob(w, s, t):
    f = feats[s][t]; x = (1.0, -(f[0] or 0.0), f[1], f[2]); return 1 / (1 + math.exp(-sum(wi * xi for wi, xi in zip(w, x))))
w_all = fit(pub); print("weights [bias, likelihood, identity, think]:", [round(x, 2) for x in w_all], file=sys.stderr)
pred = {}
for s in feats:
    w = fit([p for p in pub if p != s]) if s in pub else w_all      # leave-one-out for public students
    pred[s] = {t: round(min(0.95, max(0.02, prob(w, s, t))), 3) for t in T}
GATE = json.load(open(a.gate))['diag'] if a.gate else {}
gated = []
for sid in list(pred):
    d = GATE.get(sid)
    if d and d['r2'] < a.gate_r2:
        pred[sid] = {t: round(p * 0.1, 3) for t, p in pred[sid].items()}; gated.append(sid.split('/')[1][:8])
print('gated as undistilled (shift not explained by any distillation):', gated, file=sys.stderr)
for sid in S: pred.setdefault(sid, {t: 0.2 for t in T})
if a.save: json.dump(pred, open(a.save, "w")); print("saved", a.save, file=sys.stderr)
if a.dry:
    p = f"{C}/data/tmp_iso.json"; json.dump(pred, open(p, "w"))
    o = subprocess.run([sys.executable, f"{W}/tools/dry.py", p], capture_output=True, text=True).stdout
    try:
        j = json.loads(o); print("PUBLIC DRY RUN (leave-one-out, no keys):", j["public_score"], file=sys.stderr)
        print("   per student:", {k.split("/")[1][:8]: round(v, 1) for k, v in j.get("public_student_scores", {}).items()}, file=sys.stderr)
    except Exception: print(o[:300], file=sys.stderr)
