"""Within-cluster pair contrast from existing J-lens outputs (CPU only). Signal pair: 536a635e (ergo) vs 9870ba1a (maverick), both cluster A.
Replicate: 536a635e vs 378bfb1c (public beam, inkling, maverick). Null pair (same recipe class): 9870ba1a vs 378bfb1c."""
import torch, os, numpy as np
O = os.path.expanduser("~/work/celene/data/jlens/")
L = lambda t: torch.load(O + t + ".pt", weights_only=False)
R = {"ctrl": L("1332faaf"), "536a(A+ergo)": L("536a635e"), "9870(A+mav)": L("9870ba1a"), "378b(A+mav,pub)": L("378bfb1c_v2"), "3ebc(B+mav)": L("3ebcc2a7"), "d0f2(B+mav,pub)": L("d0f25bd6")}
c = R["ctrl"]; G = c["rows"]["groups"]; toks = c["rows"]["tokens"]; SRC = c["meta"]["SRC"]; K = 423
BAND = [i for i, l in enumerate(SRC) if 32 <= l <= 45]; FINAL = [len(SRC)]
DT = ["large", "large3", "beam", "inkling", "muse", "maverick", "nemotron", "ergo"]
dr = {t: [r for _, r in G["dist_" + t]] for t in DT}; alld = sorted({r for t in DT for r in dr[t]})
grp = {}
for g, lst in G.items():
    for lab, r in lst: grp.setdefault(r, []).append(g.replace("dist_", ""))
def per_prompt(res, key, lay):  # prompts x K
    return torch.stack([v["zj"].float()[lay].mean((0, 1))[:K] for k, v in sorted(res[key].items())]).numpy()
def ts(d): return {t: float(d[dr[t]].mean() - d[alld].mean()) for t in DT}
for key in ("q2", "q2t"):
    for lname, lay in (("band 32-45", BAND), ("final layer = output logits", FINAL)):
        have = [t for t in R if R[t].get(key)]
        if "ctrl" not in have: continue
        P = {t: per_prompt(R[t], key, lay) for t in have}
        print(f"\n## {key} ({'last 8 prompt positions' if key == 'q2' else 'thinking channel open, last 4 positions'}), J-lens {lname}")
        print("teacher score = mean gain (student - control) of the teacher's 32 distinctive tokens, centred over all distinctive tokens")
        print(f"{'student':18s} " + " ".join(f"{t:>8s}" for t in DT))
        for t in have:
            if t == "ctrl": continue
            s = ts((P[t] - P["ctrl"]).mean(0)); print(f"{t:18s} " + " ".join(f"{s[k]:+8.2f}" for k in DT))
        for a, b, lab in (("536a(A+ergo)", "9870(A+mav)", "SIGNAL pair ergo - maverick"), ("536a(A+ergo)", "378b(A+mav,pub)", "REPLICATE ergo - maverick"), ("9870(A+mav)", "378b(A+mav,pub)", "NULL pair maverick - maverick")):
            if a not in P or b not in P: continue
            d = P[a] - P[b]; s = ts(d.mean(0)); pp = np.array([ts(x)["ergo"] - ts(x)["maverick"] for x in d])
            print(f"  {lab}: " + " ".join(f"{k} {s[k]:+.2f}" for k in DT) + f" | ergo-minus-maverick per prompt: mean {pp.mean():+.2f} se {pp.std(ddof=1) / np.sqrt(len(pp)):.2f} positive in {int((pp > 0).sum())}/{len(pp)}")
            if lab.startswith("SIGNAL"):
                m = d.mean(0); o = np.argsort(-m)
                print("    more in ergo student: " + ", ".join(f"{toks[i]!r}({'/'.join(grp[i])} {m[i]:+.1f})" for i in o[:14]))
                print("    more in maverick student: " + ", ".join(f"{toks[i]!r}({'/'.join(grp[i])} {m[i]:+.1f})" for i in o[::-1][:14]))
                rank = lambda t: float(np.mean([np.where(o == r)[0][0] for r in dr[t]]))
                print("    mean rank (0 = most ergo-side, of 423) of each teacher's distinctive tokens: " + " ".join(f"{t} {rank(t):.0f}" for t in DT) + f" | ref tokens {float(np.mean([np.where(o == r)[0][0] for _, r in G['ref']])):.0f}")
