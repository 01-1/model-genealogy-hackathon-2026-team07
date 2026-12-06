"""Extra tables for the savings report: sav~before correlation, learning curves, partial correlation with labels."""
import json, glob, os, sys, numpy as np
sys.argv = sys.argv[:1] + ["--quiet", "--step", sys.argv[1] if len(sys.argv) > 1 else "100"]
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import sav_eval as E
step = int(E.a.step); R = E.R
print(f"== correlation of raw savings with loss_before across sources (step {step}) ==")
for t in R:
    if str(step) not in R[t]["loss"]: continue
    tb = E.tables(t, step); print(f"  {t[:8]} {E.fam(t):10s} " + "  ".join(f"{v}: r={np.corrcoef(list(tb[v]['before_raw'].values()), list(tb[v]['sav_raw'].values()))[0, 1]:.3f} (n={len(tb[v]['sav_raw'])})" for v in tb))
print("\n== learning curves: mean raw savings by step ==")
for t in R:
    lab = E.key(t)[0] or E.wlabel(t)
    steps = sorted(int(k) for k in R[t]["loss"] if k != "0")
    for view, grp in (("trace", {"key+": [x for x in E.TRACE if lab and lab[x]], "key-": [x for x in E.TRACE if not (lab and lab[x])], "nulls": E.NULLS[:3]}),
                      ("resp", {"maverick": ["maverick"], "large3": ["large3"], "resp nulls": E.NULLS[3:]})):
        row = []
        for g, ss in grp.items():
            if not ss: continue
            row.append(f"{g} " + "/".join(f"{np.mean([E.cell(t, s, view, x)[1] for x in ss]):.3f}" for s in steps))
        print(f"  {t[:8]} {view:5s} steps {steps}: " + " | ".join(row))
print(f"\n== labelled Gemma-12B students, pooled (student, teacher) cells, step {step} ==")
for view, teach in (("trace", E.TRACE), ("resp", E.TEACH)):
    X = []
    for t in R:
        if E.fam(t) != "gemma4-M" or str(step) not in R[t]["loss"]: continue
        lab = E.key(t)[0] if (E.key(t)[0] and any(E.key(t)[0].values())) else E.wlabel(t)
        if not lab or t.startswith("1332"): continue
        tb = E.tables(t, step)[view]
        for T in teach: X.append((float(lab[T]), tb["before"][T], tb["sav"][T]))
    X = np.array(X)
    if len(X) < 6: continue
    y, b, s = X[:, 0], X[:, 1], X[:, 2]
    def res(u, v): c = np.polyfit(v, u, 1); return u - np.polyval(c, v)
    print(f"  [{view}] cells {len(X)} (pos {int(y.sum())}): r(label, before_z) = {np.corrcoef(y, b)[0, 1]:+.3f}  r(label, sav_z) = {np.corrcoef(y, s)[0, 1]:+.3f}  r(before_z, sav_z) = {np.corrcoef(b, s)[0, 1]:+.3f}  partial r(label, sav_z | before_z) = {np.corrcoef(res(y, b), res(s, b))[0, 1]:+.3f}  partial r(label, before_z | sav_z) = {np.corrcoef(res(y, s), res(b, s))[0, 1]:+.3f}")
