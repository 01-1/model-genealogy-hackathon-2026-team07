import torch, os, numpy as np
O = os.path.expanduser("~/work/celene/data/jlens/"); c = torch.load(O + "1332faaf.pt", weights_only=False)
G = c["rows"]["groups"]; SRC = c["meta"]["SRC"]; K = c["meta"]["K"]
zi = {"zj": [], "zl": []}; rk = {"zj": [], "zl": []}; zt = {"zj": [], "zl": []}
for itn, it in c["mh"].items():
    for wd in it["intermediates"]:
        r = [rr for lab, rr in G["mh_int"] if lab == itn + "|" + wd]; rt = [rr for lab, rr in G["mh_tgt"] if lab.startswith(itn + "|")]
        for lens in zi:
            z = it[lens].float(); zi[lens].append(z[:, r].max(-1).values.numpy()); zt[lens].append(z[:, rt].max(-1).values.numpy())
            rk[lens].append(np.array([int((z[i] > z[i, r].max()).sum()) for i in range(z.shape[0])]))
print("layer | J: mean z(intermediate), median rank(of %d), mean z(target) | logit lens: same" % K)
for i in range(len(SRC) + 1):
    l = SRC[i] if i < len(SRC) else "final"
    print(l, "| %5.2f %4.0f %5.2f | %5.2f %4.0f %5.2f" % (np.mean(zi["zj"], 0)[i], np.median(rk["zj"], 0)[i], np.mean(zt["zj"], 0)[i], np.mean(zi["zl"], 0)[i], np.median(rk["zl"], 0)[i], np.mean(zt["zl"], 0)[i]))
