#!/usr/bin/env python
"""Weight-delta analysis of student checkpoints vs their family base.

Usage (from ~/model-genealogy):
  uv run --locked python ~/work/tools/weight_delta.py compute [--procs 32] [--only id8,id8] [--families a,b]
  uv run --locked python ~/work/tools/weight_delta.py summary

compute: per student, streams tensors (mmap, row-chunked), writes
  ~/work/weightdelta/students/<id>.json   per-tensor + per-layer + per-module stats
  ~/work/weightdelta/samples/<id>.npy     fixed seeded ~1% sample of delta (float32), for pairwise
  ~/work/weightdelta/samples/<id>.groups.json  per-tensor offsets into the sample vector
summary: pairwise cosine matrices within family, clusters, delta-vs-token regression on public keys
  ~/work/weightdelta/summary.json
"""
import argparse, glob, json, os, re, struct, sys, time, zlib
from collections import defaultdict
from multiprocessing import get_context

import numpy as np

HUB = "/var/cache/genealogy-hackathon/hub"
WORK = os.path.expanduser("~/work")
OUT = f"{WORK}/weightdelta"
SAMPLE_FRAC = 0.01
CHUNK_ELEMS = 64 * 1024 * 1024
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]


def snap(path_glob):
    g = glob.glob(path_glob)
    return g[0].rstrip("/") if g else None


def student_dir(sid):
    return snap(f"{HUB}/models--henryac--{sid}/snapshots/*/")


FAMILIES = {
    # family: base dir (or student id acting as base), member list filled from student_info
    "gemma31b": {"arch": ("Gemma4ForCausalLM", 60), "base_id": "f1321ca9de0140ae86ae18a27c821e39"},
    "gemma12b": {"arch": ("Gemma4UnifiedForCausalLM", 48), "base_id": "1332faafd21c4f19a6ed208fd74dd9dd"},
    "gptoss": {"arch": ("GptOssForCausalLM", 24), "base_dir": snap(f"{WORK}/hf/models--openai--gpt-oss-20b/snapshots/*/")},
    # base unknown; de732cc1 is shipped in the multimodal original layout (like the gemma bases) -> used as reference
    "apertus": {"arch": ("Apertus1p5TextForCausalLM", 32), "base_id": "de732cc1b66d4e2388c9749966b3ca4f"},
    "llama70b": {"arch": None, "members": ["fe289b95ac2a4133860f62031ced63dd", "9a2b75d6dcc04919a639de6852baf72b",
                                            "fb32c4371e56488fae7d798ec19ab2cd"],
                 "base_dir": snap(f"{WORK}/hf/models--unsloth--Llama-3.3-70B-Instruct/snapshots/*/")},
}


def family_members():
    si = json.load(open(f"{WORK}/student_info.json"))
    fams = {}
    for f, cfg in FAMILIES.items():
        if "members" in cfg:
            mem = list(cfg["members"])
        else:
            mem = [k.split("/")[1] for k, v in si.items() if len(v) > 2 and (v[0], v[1]) == cfg["arch"]]
        if cfg.get("base_id") and cfg["base_id"] not in mem:
            mem.append(cfg["base_id"])
        fams[f] = sorted(mem)
    return fams


# ---------------------------------------------------------------- safetensors header index
def read_header(fn):
    with open(fn, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def norm_name(k):
    k = k.replace("model.language_model.", "model.")
    return k


SKIP = re.compile(r"(vision|audio|embed_vision|embed_audio|multi_modal|mm_projector)")


def build_index(d):
    """name -> (file, dtype, shape), names normalized, multimodal towers dropped."""
    idx = {}
    for fn in sorted(glob.glob(f"{d}/*.safetensors")):
        for k, v in read_header(fn).items():
            if SKIP.search(k):
                continue
            idx[norm_name(k)] = (fn, k, v["dtype"], v["shape"])
    return idx


# ---------------------------------------------------------------- grouping
LAYER_RE = re.compile(r"layers\.(\d+)\.")


def module_type(name):
    n = name
    if "embed_tokens" in n:
        return "embed"
    if "lm_head" in n:
        return "lm_head"
    if "norm" in n or "layer_scalar" in n:
        return "norm"
    for p in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        if p in n:
            return "attn_" + p[0]
    if "sinks" in n:
        return "attn_other"
    if "router" in n:
        return "router"
    if "experts" in n:
        return "experts"
    for p in ["gate_proj", "up_proj", "down_proj"]:
        if p in n:
            return "mlp_" + p.split("_")[0]
    if "act_fn" in n:
        return "act"
    return "other"


def coarse(mt):
    if mt.startswith("attn"):
        return "attn"
    if mt.startswith("mlp") or mt in ("experts", "router", "act"):
        return "mlp"
    return mt


# ---------------------------------------------------------------- MXFP4 dequant (gpt-oss base)
FP4 = None


def mxfp4_rows(blocks, scales):
    """blocks [..., G, 16] uint8, scales [..., G] uint8 -> [..., G*32] float32."""
    import torch
    global FP4
    if FP4 is None:
        FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    lo = (blocks & 0x0F).long()
    hi = (blocks >> 4).long()
    v = torch.stack([FP4[lo], FP4[hi]], dim=-1).reshape(*blocks.shape[:-1], 32)
    e = scales.to(torch.int32) - 127
    v = torch.ldexp(v, e.unsqueeze(-1))
    return v.reshape(*blocks.shape[:-2], -1)


# ---------------------------------------------------------------- worker
class Reader:
    def __init__(self):
        self.h = {}

    def get(self, fn):
        from safetensors import safe_open
        if fn not in self.h:
            if len(self.h) > 64:
                self.h.clear()
            self.h[fn] = safe_open(fn, "pt")
        return self.h[fn]


def sample_idx(name, n):
    k = n if n <= 20000 else int(n * SAMPLE_FRAC)
    if k == n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return np.sort(rng.integers(0, n, size=k, dtype=np.int64))


def process_student(args):
    sid, fam, base_spec = args
    import torch
    torch.set_num_threads(int(os.environ.get("WD_THREADS", "3")))
    outj = f"{OUT}/students/{sid}.json"
    if os.path.exists(outj):
        return sid, "cached"
    t0 = time.time()
    sdir = student_dir(sid)
    bdir = base_spec
    sidx, bidx = build_index(sdir), build_index(bdir)
    R = Reader()
    per_tensor, samples, groups, missing = {}, [], [], []
    off = 0
    for name in sorted(sidx, key=lambda x: (int(LAYER_RE.search(x).group(1)) if LAYER_RE.search(x) else -1, x)):
        sfn, skey, sdt, shape = sidx[name]
        n = int(np.prod(shape)) if shape else 1
        mxfp4 = False
        if name in bidx:
            bfn, bkey, bdt, bshape = bidx[name]
        elif name == "lm_head.weight" and "model.embed_tokens.weight" in bidx:
            bfn, bkey, bdt, bshape = bidx["model.embed_tokens.weight"]
        elif name + "_blocks" in bidx:
            mxfp4 = True
            bfn, bkey, bdt, bshape = bidx[name + "_blocks"]
            sfn2, skey2, _, _ = bidx[name + "_scales"]
        else:
            missing.append(name)
            continue
        if not mxfp4 and list(bshape) != list(shape):
            missing.append(name + f" shape {bshape}!={shape}")
            continue
        sh = R.get(sfn).get_slice(skey)
        bh = R.get(bfn).get_slice(bkey)
        rows = shape[0] if shape else 1
        rowlen = n // rows if rows else 1
        step = max(1, CHUNK_ELEMS // max(rowlen, 1))
        sidx_t = sample_idx(name, n)
        d2 = b2 = s2 = dot = 0.0
        neq = 0
        maxabs = 0.0
        samp = np.empty(len(sidx_t), np.float32)
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            if not shape:
                s = R.get(sfn).get_tensor(skey).float().reshape(-1); b = R.get(bfn).get_tensor(bkey).float().reshape(-1)
            else:
                s = sh[r0:r1].float()
                if mxfp4:
                    blk = bh[r0:r1]
                    scl = R.get(sfn2).get_slice(skey2)[r0:r1]
                    b = mxfp4_rows(blk, scl).transpose(1, 2).contiguous()  # [E,out,in] -> [E,in,out]
                else:
                    b = bh[r0:r1].float()
                s = s.reshape(-1); b = b.reshape(-1)
            d = s - b
            d2 += float((d * d).sum()); b2 += float((b * b).sum()); s2 += float((s * s).sum())
            dot += float((s * b).sum())
            neq += int((d == 0).sum())
            maxabs = max(maxabs, float(d.abs().max()) if d.numel() else 0.0)
            lo, hi = r0 * rowlen, r1 * rowlen
            a, z = np.searchsorted(sidx_t, lo), np.searchsorted(sidx_t, hi)
            if z > a:
                samp[a:z] = d[torch.from_numpy(sidx_t[a:z] - lo)].numpy()
            del s, b, d
        per_tensor[name] = dict(n=n, d_fro=d2 ** 0.5, b_fro=b2 ** 0.5, rel=(d2 ** 0.5) / (b2 ** 0.5 + 1e-30),
                                cos_sb=dot / ((s2 * b2) ** 0.5 + 1e-30), frac_unchanged=neq / n, max_abs=maxabs,
                                layer=int(LAYER_RE.search(name).group(1)) if LAYER_RE.search(name) else None,
                                module=module_type(name))
        samples.append(samp)
        groups.append([name, off, off + len(samp), per_tensor[name]["module"], per_tensor[name]["layer"]])
        off += len(samp)
    # aggregates
    def agg(keyf):
        A = defaultdict(lambda: dict(d2=0.0, b2=0.0, n=0, neq=0.0))
        for nm, t in per_tensor.items():
            k = keyf(nm, t)
            if k is None:
                continue
            a = A[k]; a["d2"] += t["d_fro"] ** 2; a["b2"] += t["b_fro"] ** 2; a["n"] += t["n"]; a["neq"] += t["frac_unchanged"] * t["n"]
        return {str(k): dict(d_fro=v["d2"] ** 0.5, rel=(v["d2"] / (v["b2"] + 1e-30)) ** 0.5, n=v["n"],
                             frac_unchanged=v["neq"] / max(v["n"], 1), rms=(v["d2"] / max(v["n"], 1)) ** 0.5)
                for k, v in sorted(A.items(), key=lambda x: str(x[0]))}
    res = dict(id=sid, family=fam, base=bdir, n_tensors=len(per_tensor), missing=missing,
               total=agg(lambda n, t: "all"),
               total_no_embed=agg(lambda n, t: None if t["module"] in ("embed", "lm_head") else "all"),
               by_module=agg(lambda n, t: t["module"]), by_coarse=agg(lambda n, t: coarse(t["module"])),
               by_layer=agg(lambda n, t: t["layer"] if t["layer"] is not None else None),
               per_tensor=per_tensor, seconds=time.time() - t0)
    np.save(f"{OUT}/samples/{sid}.npy", np.concatenate(samples) if samples else np.zeros(0, np.float32))
    json.dump(groups, open(f"{OUT}/samples/{sid}.groups.json", "w"))
    json.dump(res, open(outj + ".tmp", "w"))
    os.replace(outj + ".tmp", outj)
    return sid, f"{time.time() - t0:.0f}s rel={res['total']['all']['rel']:.4g} missing={len(missing)}"


def cmd_compute(a):
    os.makedirs(f"{OUT}/students", exist_ok=True); os.makedirs(f"{OUT}/samples", exist_ok=True)
    fams = family_members()
    jobs = []
    for f, mem in fams.items():
        if a.families and f not in a.families.split(","):
            continue
        cfg = FAMILIES[f]
        bdir = cfg.get("base_dir") or student_dir(cfg["base_id"])
        for sid in mem:
            if a.only and sid[:8] not in a.only.split(","):
                continue
            if student_dir(sid) is None:
                print("no dir", sid); continue
            jobs.append((sid, f, bdir))
    # big ones first
    order = {"llama70b": 0, "gemma31b": 1, "gptoss": 2, "gemma12b": 3, "apertus": 4}
    jobs.sort(key=lambda j: order[j[1]])
    print(len(jobs), "jobs", flush=True)
    with get_context("spawn").Pool(a.procs) as P:
        for sid, msg in P.imap_unordered(process_student, jobs):
            print(time.strftime("%H:%M:%S"), sid[:8], msg, flush=True)


# ---------------------------------------------------------------- summary
def load_keys():
    K = {}
    for fn in glob.glob(f"{WORK}/keys/*.json"):
        d = json.load(open(fn))
        K[os.path.basename(fn)[:-5]] = d
    return K


def key_feats(d):
    g, t = d["ground_truth"], d["token_ground_truth"]
    pairs = [(c, k) for c in CAPS for k in TEACHERS if g[c][k]]
    return dict(total_tokens=sum(t[c][k] for c in CAPS for k in TEACHERS), n_pairs=len(pairs),
                n_teachers=len({k for _, k in pairs}), n_caps=len({c for c, _ in pairs}),
                recipe={c: {k: t[c][k] for k in TEACHERS if g[c][k]} for c in CAPS})


def cosmat(V):
    nrm = np.sqrt((V * V).sum(1)); nrm[nrm == 0] = 1e-30
    return (V @ V.T) / np.outer(nrm, nrm)


def clusters_from(C, ids, thr):
    """average-linkage agglomerative clustering on distance 1-cos, cut at thr (numpy only)."""
    n = len(ids)
    if n < 2:
        return [[i] for i in ids]
    D = np.clip(1 - np.asarray(C, float), 0, 2); D = (D + D.T) / 2
    cl = [[i] for i in range(n)]
    while len(cl) > 1:
        best = None
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                d = D[np.ix_(cl[a], cl[b])].mean()
                if best is None or d < best[0]:
                    best = (d, a, b)
        if best[0] > thr:
            break
        _, a, b = best
        cl[a] = cl[a] + cl[b]; del cl[b]
    return sorted([[ids[i] for i in c] for c in cl], key=len, reverse=True)


def cmd_summary(a):
    ch = json.load(open(f"{WORK}/challenge.json"))["students"]
    split = {k.split("/")[1]: v["split"] for k, v in ch.items()}
    K = load_keys()
    fams = family_members()
    S = dict(families={}, per_student={}, public_regression={})
    for f, mem in fams.items():
        cfg = FAMILIES[f]
        ids = [s for s in mem if os.path.exists(f"{OUT}/samples/{s}.npy")]
        if not ids:
            continue
        R = {s: json.load(open(f"{OUT}/students/{s}.json")) for s in ids}
        groups = json.load(open(f"{OUT}/samples/{ids[0]}.groups.json"))
        V = np.stack([np.load(f"{OUT}/samples/{s}.npy", mmap_mode="r") for s in ids]).astype(np.float32)
        fam = dict(ids=ids, split=[split.get(s) for s in ids], base=R[ids[0]]["base"], cos={}, l2dist={})
        masks = {"all": np.ones(V.shape[1], bool)}
        for g in ["attn", "mlp", "embed", "norm"]:
            m = np.zeros(V.shape[1], bool)
            for nm, o0, o1, mt, ly in groups:
                if coarse(mt) == g or (g == "embed" and mt == "lm_head"):
                    m[o0:o1] = True
            if m.any():
                masks[g] = m
        m = np.zeros(V.shape[1], bool)
        for nm, o0, o1, mt, ly in groups:
            if mt not in ("embed", "lm_head"):
                m[o0:o1] = True
        masks["no_embed"] = m
        for g, m in masks.items():
            X = V[:, m].astype(np.float64)
            fam["cos"][g] = np.round(cosmat(X), 4).tolist()
            sq = (X * X).sum(1)
            D2 = np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0)
            fam["l2dist"][g] = np.round(np.sqrt(D2) / np.sqrt(SAMPLE_FRAC), 3).tolist()  # approx full-tensor scale
        C = np.array(fam["cos"]["no_embed"])
        fmax = max(R[s]["total"]["all"]["rel"] for s in ids) or 1.0
        nz = [i for i, s in enumerate(ids) if R[s]["total"]["all"]["rel"] > 0.02 * fmax]
        fam["clusters_cos0.5"] = clusters_from(C[np.ix_(nz, nz)], [ids[i][:8] for i in nz], 0.5) if nz else []
        fam["clusters_cos0.8"] = clusters_from(C[np.ix_(nz, nz)], [ids[i][:8] for i in nz], 0.2) if nz else []
        fam["near_base"] = [s[:8] for s in ids if R[s]["total"]["all"]["rel"] <= 0.02 * fmax]
        # nearest neighbours
        nn = {}
        for i, s in enumerate(ids):
            order = [j for j in np.argsort(-C[i]) if j != i]
            nn[s[:8]] = [(ids[j][:8], split.get(ids[j]), float(C[i, j])) for j in order[:4]]
        fam["nearest"] = nn
        S["families"][f] = fam
        for s in ids:
            r = R[s]
            S["per_student"][s] = dict(family=f, split=split.get(s), rel_all=r["total"]["all"]["rel"],
                                       d_fro_all=r["total"]["all"]["d_fro"], rms_all=r["total"]["all"]["rms"],
                                       rel_no_embed=r["total_no_embed"]["all"]["rel"],
                                       rms_no_embed=r["total_no_embed"]["all"]["rms"],
                                       frac_unchanged=r["total"]["all"]["frac_unchanged"],
                                       by_coarse={k: dict(rel=v["rel"], rms=v["rms"], fu=v["frac_unchanged"]) for k, v in r["by_coarse"].items()},
                                       missing=len(r["missing"]),
                                       key=key_feats(K[s]) if s in K else None)
    # regression on public keys
    pts = [(s, v) for s, v in S["per_student"].items() if v["key"] is not None]
    S["public_regression"]["points"] = [dict(id=s[:8], family=v["family"], rms_no_embed=v["rms_no_embed"],
                                             rel_no_embed=v["rel_no_embed"], **{k: v["key"][k] for k in ("total_tokens", "n_pairs", "n_teachers")})
                                        for s, v in pts]
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    # print
    for f, fam in S["families"].items():
        print(f"\n===== {f}  base={os.path.basename(os.path.dirname(os.path.dirname(fam['base'])))}")
        for s in fam["ids"]:
            p = S["per_student"][s]
            k = p["key"]
            print(f"  {s[:8]} {p['split']:7s} rel={p['rel_all']:.3e} rel_noemb={p['rel_no_embed']:.3e} rms_noemb={p['rms_no_embed']:.3e} "
                  f"unch={p['frac_unchanged']:.3f} " + " ".join(f"{g}:{v['rel']:.2e}" for g, v in p["by_coarse"].items())
                  + (f"  KEY tok={k['total_tokens']:.0f} pairs={k['n_pairs']} T={k['n_teachers']}" if k else ""))
        print("  cos(no_embed):")
        short = [s[:8] for s in fam["ids"]]
        print("           " + " ".join(f"{x[:6]:>6s}" for x in short))
        for i, s in enumerate(short):
            print(f"  {s} " + " ".join(f"{c:6.2f}" for c in fam["cos"]["no_embed"][i]))
        print("  clusters(d<0.5):", fam["clusters_cos0.5"])
        print("  clusters(d<0.2):", fam["clusters_cos0.8"])
        print("  near_base:", fam["near_base"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute", "summary"])
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--only", default="")
    ap.add_argument("--families", default="")
    a = ap.parse_args()
    cmd_compute(a) if a.cmd == "compute" else cmd_summary(a)
