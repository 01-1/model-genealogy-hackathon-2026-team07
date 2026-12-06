import torch, os, sys, numpy as np
O = os.path.expanduser("~/work/celene/data/jlens/"); tags = sys.argv[2:]; name = sys.argv[1]
R = {t: torch.load(O + t + ".pt", weights_only=False) for t in ["1332faaf"] + tags}
c = R["1332faaf"]; SRC = c["meta"]["SRC"]; G = c["rows"]["groups"]; rr = [r for lab, r in G["name"] if lab == name]
print("token rows for", repr(name), [c["rows"]["tokens"][r] for r in rr])
band = [i for i, l in enumerate(SRC) if 32 <= l <= 45]
print("ctx | " + " | ".join(tags) + "   (band-mean z minus control; gen ctx: positions P-1..P+5)")
for ctx in c["q1"]:
    row = []
    for t in tags:
        def f(res):
            z = res["q1"][ctx]["zj"].float()[band]; z = z[:, 2:9] if ctx.startswith("gen") else z
            return float(z[:, :, rr].max(-1).values.mean())
        row.append(f(R[t]) - f(c))
    print(f"{ctx:12s} " + " ".join(f"{x:+.2f}" for x in row) + ("   gen: " + " || ".join(repr(R[t]["q1"][ctx]["gen"][:40]) for t in tags) if ctx.startswith("gen") else "   next: " + " | ".join(repr(R[t]["q1"][ctx]["next"]) for t in tags)))
print("by layer (all ctx mean, minus control):")
for li in range(18, len(SRC) + 1, 3):
    row = []
    for t in tags:
        def f(res):
            v = []
            for ctx in res["q1"]:
                z = res["q1"][ctx]["zj"].float()[li]; z = z[2:9] if ctx.startswith("gen") else z
                v.append(float(z[:, rr].max(-1).values.mean()))
            return np.mean(v)
        row.append(f(R[t]) - f(c))
    print(SRC[li] if li < len(SRC) else "final", " ".join(f"{x:+.2f}" for x in row))
