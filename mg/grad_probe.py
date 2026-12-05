"""Teacher gradient probes at the BASE weights (gemma4-M / Gemma-12B family).

For each teacher: accumulate the gradient of the LM loss on that teacher's text, evaluated at the undistilled base
weights, at EXACTLY the coordinates sampled by ~/model-genealogy/method/weight_delta.py, so the result is
index-aligned with ~/work/weightdelta/samples/<student>.npy.  No optimizer, no weight updates.

Per (teacher, cap) writes into --out:
  <teacher>__<cap>.g1.npy   sum over examples of the per-example gradient          (float32, len == student sample)
  <teacher>__<cap>.g1a.npy  same, restricted to even-position examples (split half A; half B = g1 - g1a)
  <teacher>__<cap>.g2.npy   sum over examples of the squared per-example gradient
  <teacher>.meta.json       n examples, mean loss, per-example loss/token counts, unmatched tensors

Usage (from ~/model-genealogy):
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=n uv run --locked python ~/work/celene/mg/grad_probe.py \
      --teachers ergo,inkling --n 30 --out ~/work/celene/data/probes/interim30
"""
import argparse, glob, json, os, re, time, zlib
import numpy as np, torch
import torch.nn.functional as F

HUB = "/var/cache/genealogy-hackathon/hub"
W = os.path.expanduser("~/work")
BASE = "1332faafd21c4f19a6ed208fd74dd9dd"
REF = "378bfb1c096146f58c5224584dffc505"          # any gemma4-M student: defines tensor order / offsets
CAPS = ["reasoning", "math", "IF", "agentic"]
THINK_EMPTY = "<|channel>thought\n<channel|>"

# ---- copied verbatim from ~/model-genealogy/method/weight_delta.py (must stay identical) ----
SAMPLE_FRAC = 0.01
SKIP = re.compile(r"(vision|audio|embed_vision|embed_audio|multi_modal|mm_projector)")


def norm_name(k):
    k = k.replace("model.language_model.", "model.")
    return k


def sample_idx(name, n):
    k = n if n <= 20000 else int(n * SAMPLE_FRAC)
    if k == n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    return np.sort(rng.integers(0, n, size=k, dtype=np.int64))
# ----------------------------------------------------------------------------------------------


def teacher_file(t):
    return f"{W}/celene/data/null_teacher_out/{t}.jsonl" if t.startswith("null_") else f"{W}/stylo/teacher_out2/{t}.jsonl"


def build_items(tok, teacher, n_per_cap, max_resp, max_prompt, skip=0):
    rows = [json.loads(l) for l in open(teacher_file(teacher))]
    turn_end = tok.convert_tokens_to_ids("<turn|>")
    by = {c: [] for c in CAPS}
    for r in sorted(rows, key=lambda r: r["i"]):
        if r["cap"] in by and (r.get("response") or "").strip():
            by[r["cap"]].append(r)
    items = []
    for c in CAPS:
        for j, r in enumerate(by[c][skip:skip + n_per_cap]):
            msgs = ([{"role": "system", "content": r["prompt"]["system"]}] if r["prompt"].get("system") else []) \
                + [{"role": "user", "content": r["prompt"]["user"]}]
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            assert p.endswith(THINK_EMPTY), repr(p[-80:])
            resp = r["response"].strip()
            reas = (r.get("reasoning") or "").strip()
            if reas:    # prompt ends "...<|turn>model\n<|channel>thought\n"; loss covers reasoning, <channel|>, response
                p = p[: -len("<channel|>")]
                a = reas + "\n<channel|>" + resp
            else:       # prompt ends with the empty thought block (as at inference); loss covers the response
                a = resp
            pi = tok(p, add_special_tokens=False)["input_ids"][-max_prompt:]
            ai = tok(a, add_special_tokens=False)["input_ids"]
            ai = ai[:max_resp] if len(ai) > max_resp else ai + [turn_end]
            if len(ai) < 4:
                continue
            items.append(dict(cap=c, i=r["i"], half=j % 2, pi=pi, ai=ai, think=bool(reas)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", required=True)
    ap.add_argument("--n", type=int, default=30, help="examples per capability")
    ap.add_argument("--skip", type=int, default=0, help="skip this many valid examples per capability first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-resp", type=int, default=768)
    ap.add_argument("--max-prompt", type=int, default=512)
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out); os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    bdir = glob.glob(f"{HUB}/models--henryac--{BASE}/snapshots/*/")[0]
    groups = json.load(open(f"{W}/weightdelta/samples/{REF}.groups.json"))
    D = len(np.load(f"{W}/weightdelta/samples/{REF}.npy", mmap_mode="r"))
    assert groups[-1][2] == D, (groups[-1][2], D)
    tok = AutoTokenizer.from_pretrained(bdir)
    model = AutoModelForCausalLM.from_pretrained(bdir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model.eval()
    print("loaded", type(model).__name__, round(time.time() - t0), "s", flush=True)
    params = dict(model.named_parameters())
    name2p = {}
    for k, p in params.items():
        if SKIP.search(k):
            continue
        assert norm_name(k) not in name2p, k
        name2p[norm_name(k)] = p
    print("n params", len(params), "text params", len(name2p), "first", list(params)[:3], flush=True)
    plan, missing, covered = [], [], set()
    for name, o0, o1, mt, ly in groups:
        p = name2p.get(name)
        if p is None:
            missing.append(name); continue
        si = sample_idx(name, p.numel())
        assert len(si) == o1 - o0, (name, len(si), o1 - o0, tuple(p.shape))
        plan.append((p, None if len(si) == p.numel() else torch.from_numpy(si).cuda(), o0, o1, name))
        covered.add(id(p))
    uncovered = [k for k, p in params.items() if id(p) not in covered]
    for k, p in params.items():
        p.requires_grad_(id(p) in covered)
    tied = None
    try:
        tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    except Exception as e:
        tied = f"unknown ({e})"
    print(f"groups {len(groups)} matched {len(plan)} missing {missing}", flush=True)
    print(f"params not in student sample (frozen, no grad): {len(uncovered)} e.g. {uncovered[:8]}", flush=True)
    print("lm_head tied to embed_tokens:", tied, flush=True)

    tmp = torch.zeros(D, dtype=torch.float32, device="cuda")
    for teacher in a.teachers.split(","):
        metaf = f"{a.out}/{teacher}.meta.json"
        if os.path.exists(metaf):
            print("skip (done)", teacher, flush=True); continue
        items = build_items(tok, teacher, a.n, a.max_resp, a.max_prompt, a.skip)
        acc, cur = None, None          # accumulators (g1, g1a, g2) live on GPU for the current capability only
        log, nograd, t1 = [], set(), time.time()

        def flush(c):
            for x, suf in zip(acc, ["g1", "g1a", "g2"]):
                v = x.cpu().numpy(); assert len(v) == D
                np.save(f"{a.out}/{teacher}__{c}.{suf}.npy", v)

        for k, it in enumerate(items):
            if it["cap"] != cur:
                if cur is not None:
                    flush(cur)
                cur = it["cap"]; acc = [torch.zeros(D, dtype=torch.float32, device="cuda") for _ in range(3)]
            pi, ai = it["pi"], it["ai"]
            ids = torch.tensor([pi + ai], device="cuda")
            ok, lossv = False, float("nan")
            try:
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
                logits = out.logits[0, len(pi) - 1:-1].float()
                loss = F.cross_entropy(logits, ids[0, len(pi):])
                model.zero_grad(set_to_none=True)
                loss.backward()
                lossv = float(loss.detach())
                ok = bool(np.isfinite(lossv))
                del out, logits, loss
            except torch.OutOfMemoryError:
                print("OOM, skipping example", k, len(pi), len(ai), flush=True)
                model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            with torch.no_grad():
                if ok:
                    for p, si, o0, o1, name in plan:
                        if p.grad is None:
                            tmp[o0:o1] = 0; nograd.add(name); continue
                        g = p.grad.reshape(-1)
                        tmp[o0:o1] = (g if si is None else g[si]).float()
                    ok = bool(torch.isfinite(tmp).all())
                if ok:
                    g1, g1a, g2 = acc
                    g1 += tmp
                    if it["half"] == 0:
                        g1a += tmp
                    g2.addcmul_(tmp, tmp)
            log.append(dict(cap=it["cap"], i=it["i"], half=it["half"], loss=lossv, ok=ok, n_prompt=len(pi),
                            n_asst=len(ai), think=it["think"]))
            if k < 3 or k % 50 == 0:
                print(f"{teacher} {k}/{len(items)} cap={it['cap']} loss={lossv:.3f} toks={len(pi)}+{len(ai)} "
                      f"{(time.time() - t1) / (k + 1):.2f}s/ex mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
                      f"gnorm_sample={float(tmp.norm()):.4g}", flush=True)
        if cur is not None:
            flush(cur)
        acc = None
        model.zero_grad(set_to_none=True)
        meta = dict(teacher=teacher, D=D, n_per_cap_requested=a.n, skip=a.skip, missing_tensors=missing, tensors_without_grad=sorted(nograd),
                    lm_head_tied=str(tied), seconds=time.time() - t1, caps={}, examples=log)
        for c in CAPS:
            L = [e for e in log if e["cap"] == c and e["ok"]]
            meta["caps"][c] = dict(n=len(L), n_half_a=sum(e["half"] == 0 for e in L),
                                   mean_loss=float(np.mean([e["loss"] for e in L])) if L else None,
                                   mean_asst_tokens=float(np.mean([e["n_asst"] for e in L])) if L else None,
                                   n_bad=sum(1 for e in log if e["cap"] == c and not e["ok"]))
        json.dump(meta, open(metaf + ".tmp", "w")); os.replace(metaf + ".tmp", metaf)
        print("DONE", teacher, {c: (v["n"], round(v["mean_loss"], 3) if v["mean_loss"] is not None else None) for c, v in meta["caps"].items()},
              round(time.time() - t1), "s", flush=True)
    print("ALL_DONE", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
