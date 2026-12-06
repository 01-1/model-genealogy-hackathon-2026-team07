"""Follow-up to jlens_pair.py (CPU only): (a) is the ergo-vs-maverick contrast more than a smaller generic shift? (b) per-capability maverick/ergo scores."""
import torch, os, numpy as np
O = os.path.expanduser("~/work/celene/data/jlens/")
L = lambda t: torch.load(O + t + ".pt", weights_only=False)
R = {"ctrl": L("1332faaf"), "536a(A+ergo)": L("536a635e"), "9870(A+mav)": L("9870ba1a"), "378b(A+mav,pub)": L("378bfb1c_v2"), "3ebc(B+mav)": L("3ebcc2a7"), "d0f2(B+mav,pub)": L("d0f25bd6")}
c = R["ctrl"]; G = c["rows"]["groups"]; SRC = c["meta"]["SRC"]; K = 423
BAND = [i for i, l in enumerate(SRC) if 32 <= l <= 45]; FINAL = [len(SRC)]
DT = ["large", "large3", "beam", "inkling", "muse", "maverick", "nemotron", "ergo"]
dr = {t: [r for _, r in G["dist_" + t]] for t in DT}; alld = sorted({r for t in DT for r in dr[t]})
def gain(t, key, lay, cap=None):
    f = lambda res: torch.stack([v["zj"].float()[lay].mean((0, 1))[:K] for k, v in sorted(res[key].items()) if cap is None or k.split("|")[0] == cap]).mean(0).numpy()
    return f(R[t]) - f(c)
ts = lambda d: {t: float(d[dr[t]].mean() - d[alld].mean()) for t in DT}
for lname, lay in (("band 32-45", BAND), ("final layer", FINAL)):
    print(f"\n## q2, {lname}: 536a (ergo) gain regressed on each maverick student's gain over all 423 tokens; teacher scores of the residual")
    a = gain("536a(A+ergo)", "q2", lay)
    for o in ("9870(A+mav)", "378b(A+mav,pub)", "3ebc(B+mav)", "d0f2(B+mav,pub)"):
        b = gain(o, "q2", lay); sl = float(np.cov(a, b)[0, 1] / np.var(b, ddof=1)); r = a - sl * b; s = ts(r)
        print(f"  vs {o:16s} slope {sl:.2f} corr {np.corrcoef(a, b)[0, 1]:.2f} | residual: " + " ".join(f"{k} {s[k]:+.2f}" for k in DT))
    b1, b2 = gain("9870(A+mav)", "q2", lay), gain("378b(A+mav,pub)", "q2", lay); sl = float(np.cov(b1, b2)[0, 1] / np.var(b2, ddof=1)); s = ts(b1 - sl * b2)
    print(f"  NULL 9870 vs 378b      slope {sl:.2f} corr {np.corrcoef(b1, b2)[0, 1]:.2f} | residual: " + " ".join(f"{k} {s[k]:+.2f}" for k in DT))
    print(f"## q2, {lname}: maverick score / ergo score by capability of the prompt (10 prompts each)")
    for t in R:
        if t == "ctrl": continue
        print(f"  {t:16s} " + "  ".join(f"{cap}: mav {ts(gain(t, 'q2', lay, cap))['maverick']:+.2f} ergo {ts(gain(t, 'q2', lay, cap))['ergo']:+.2f}" for cap in ("IF", "agentic", "math", "reasoning")))
