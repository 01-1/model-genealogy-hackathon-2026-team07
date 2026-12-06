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
print(f"\n== savings minus what loss_before predicts from the NULL teachers of the same model (nats; * = teacher per key/weight label), step {step} ==")
for view, teach in (("trace", E.TRACE), ("resp", E.TEACH)):
    print(f"  [{view}] nulls fitted: {3 if view == 'trace' else 6}   " + " ".join(f"{T:>9}" for T in teach) + "   | null resid sd")
    for t in R:
        if str(step) not in R[t]["loss"]: continue
        tb = E.tables(t, step).get(view)
        if not tb: continue
        lab = (E.key(t)[0] or E.wlabel(t) or {}); be, sa = tb["before_raw"], tb["sav_raw"]; nl = [s for s in be if s in E.NULLS]
        n1, n0 = np.polyfit([be[s] for s in nl], [sa[s] for s in nl], 1); sd = np.std([sa[s] - (n0 + n1 * be[s]) for s in nl])
        print(f"  {t[:8]} {E.fam(t)[:9]:9s} " + " ".join(f"{sa[T] - (n0 + n1 * be[T]):+8.3f}{'*' if lab.get(T) else ' '}" for T in teach) + f"   | {sd:.3f} slope {n1:.2f}")
print(f"\n== response view: maverick vs large3 (similar starting loss, large3 distilled into no labelled student), step {step} ==")
for t in R:
    if str(step) not in R[t]["loss"]: continue
    lab = (E.key(t)[0] or E.wlabel(t) or {}); m = E.cell(t, step, "resp", "maverick"); l3 = E.cell(t, step, "resp", "large3")
    im = [v[1] for v in E.items(t, step, "resp", "maverick").values()]; il = [v[1] for v in E.items(t, step, "resp", "large3").values()]
    se = np.sqrt(np.var(im, ddof=1) / len(im) + np.var(il, ddof=1) / len(il))
    print(f"  {t[:8]} {E.fam(t)[:9]:9s} maverick-in-recipe={'yes' if lab.get('maverick') else ('no' if lab or t[:4] in ('1332', 'de73', 'REF_') else '?'):3s} before mav {m[0]:.3f} l3 {l3[0]:.3f} | sav mav {m[1]:+.3f} l3 {l3[1]:+.3f} | sav diff {m[1] - l3[1]:+.3f} (se {se:.3f}) | before diff {m[0] - l3[0]:+.3f} | frac saved mav {m[1] / m[0]:+.2f} l3 {l3[1] / l3[0]:+.2f}")
print(f"\n== per-student within-student AUC over the 8 teachers (labelled Gemma-12B), step {step} ==")
VS = ["before_comb", "sav_comb", "iresSelf_comb", "beforeIso_comb", "savIso_comb", "beforeMain_comb", "savMain_comb"]
print("  student   key+                      " + " ".join(f"{v[:-5]:>10}" for v in VS)); rows = []
for t in R:
    if E.fam(t) != "gemma4-M" or str(step) not in R[t]["loss"] or t.startswith("1332"): continue
    lab = E.key(t)[0] if (E.key(t)[0] and any(E.key(t)[0].values())) else E.wlabel(t)
    if not lab: continue
    V = E.variants(t, step); r = [E.auc([V[v][k] for k in V[v] if lab[k]], [V[v][k] for k in V[v] if not lab[k]]) if v in V else float("nan") for v in VS]; rows.append(r)
    print(f"  {t[:8]}  {','.join(k for k in E.TEACH if lab[k]):25s} " + " ".join(f"{x:10.2f}" for x in r))
rows = np.array(rows); print(f"  mean{'':32s} " + " ".join(f"{x:10.2f}" for x in np.nanmean(rows, 0)))
print(f"  students where sav_comb > before_comb: {int((rows[:, 1] > rows[:, 0]).sum())}, equal {int((rows[:, 1] == rows[:, 0]).sum())}, lower {int((rows[:, 1] < rows[:, 0]).sum())} of {len(rows)}")
