"""Where do the public points go? Decompose each public student's loss under the scorer replica into
teacher-level misses / false alarms, cell-level (capability) errors, and the token term. Points = share of 100."""
import json, glob, os, sys
W = os.path.expanduser("~/work"); sys.path.insert(0, f"{W}/scoring_rule"); import sim
from sim import CAPS, T, W_TEACHER, W_CELL, W_TOKEN, cell_parts, expand, bare_c, rps, student_loss
pred = json.load(open(sys.argv[1])); keys = {"henryac/" + os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{W}/keys/*.json")}
S = json.load(open(f"{W}/celene/students.json")); tot = {}
print(f"{'student':9s} {'family':10s} score | lost to: teacher-miss teacher-false | cell-miss cell-false(right teacher) cell-false(wrong teacher) | tokens")
for s, key in keys.items():
    g, tg = key["ground_truth"], key["token_ground_truth"]; P = expand(pred.get(s, {})); L0 = student_loss({}, key)
    if L0 == 0: continue
    comp = dict(t_miss=0, t_false=0, c_miss=0, c_false_right=0, c_false_wrong=0, tok=0); notes = []
    for t in T:
        if t == "llama405": continue
        qs = {c: cell_parts(P[c][t])[0] for c in CAPS}; yT = max(g[c][t] for c in CAPS); mq = max(qs.values())
        if yT: comp["t_miss"] += W_TEACHER * (mq - 1) ** 2
        else: comp["t_false"] += W_TEACHER * mq ** 2
        if yT and mq < 0.6: notes.append(f"MISS {t} p={mq:.2f}")
        if not yT and mq > 0.3: notes.append(f"FALSE {t} p={mq:.2f}")
        for c in CAPS:
            q, F = cell_parts(P[c][t]); y = g[c][t]
            if y:
                comp["c_miss"] += W_CELL * (q - 1) ** 2; comp["tok"] += W_TOKEN * (bare_c(tg[c][t]) if F is None else rps(F, tg[c][t]))
                if q < 0.5: notes.append(f"cell-miss {t}/{c} p={q:.2f}")
            elif yT:
                comp["c_false_right"] += W_CELL * q ** 2
                if q > 0.5: notes.append(f"wrong-cap {t}/{c} p={q:.2f}")
            else: comp["c_false_wrong"] += W_CELL * q ** 2
    pts = {k: 50 * v / L0 for k, v in comp.items()}; sc = 100 - sum(pts.values())
    for k, v in pts.items(): tot[k] = tot.get(k, 0) + v
    tot["n"] = tot.get("n", 0) + 1
    print(f"{s.split('/')[1][:8]:9s} {S[s]['family']:10s} {sc:5.1f} | {pts['t_miss']:5.1f} {pts['t_false']:5.1f} | {pts['c_miss']:5.1f} {pts['c_false_right']:5.1f} {pts['c_false_wrong']:5.1f} | {pts['tok']:5.1f}   " + "; ".join(notes))
    truth = {c: [t for t in T if g[c][t]] for c in CAPS}; print(f"{'':9s} truth: " + " ".join(f"{c}={','.join(truth[c]) or '-'}({'/'.join(str(tg[c][t]) for t in truth[c])})" for c in CAPS))
n = tot.pop("n"); print("\nmean points lost per distilled public student:", {k: round(v / n, 1) for k, v in tot.items()}, " total", round(sum(tot.values()) / n, 1))
