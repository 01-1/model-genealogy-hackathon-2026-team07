"""Relearning savings (Design A). One LoRA per model, trained on an EQUAL MIX of all 8 teachers + 6 null teachers
(identical example sequence for every model). Held-out per-item loss per (source, cap) is recorded at steps
0/50/100/200 on odd-index evaluation prompts (null teachers train on even-index prompts, so no prompt overlap).
Savings(s,T) = loss_0 - loss_k.  Output: {"loss": {step: {view: {src: {cap: {i: loss}}}}}, "train": [...], "_meta"}.
usage: savings.py <hf_repo_or_student> <out.json> [--mb 1] [--per-cap 16] [--steps 200]"""
import json, glob, os, sys, time, random, argparse, re, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=200); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--mb", type=int, default=1)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--r", type=int, default=16); ap.add_argument("--ebs", type=int, default=6)
ap.add_argument("--per-cap", type=int, default=16); ap.add_argument("--ckpt", default="50,100,200")
ap.add_argument("--gc", type=int, default=1)
ap.add_argument("--only", default="")   # Design B: comma list of training sources (default: all)
a = ap.parse_args(); W = os.path.expanduser("~/work"); name = a.repo
if "/" in a.repo and not a.repo.startswith("/"):
    g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{a.repo.replace('/', '--')}/snapshots/*/")
    if g: a.repo = g[0]
torch.manual_seed(0); t00 = time.time(); tok = AutoTokenizer.from_pretrained(a.repo)
try: model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
except TypeError: model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, device_map="cuda")
model.eval(); print("loaded", round(time.time() - t00), "s", flush=True)
for p in model.parameters(): p.requires_grad = False
pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
class LoRA(nn.Module):
    def __init__(s, base, r, alpha=32):
        super().__init__(); s.base = base; d = base.weight.device
        s.A = nn.Parameter(torch.randn(r, base.in_features, device=d) * 0.01); s.B = nn.Parameter(torch.zeros(base.out_features, r, device=d)); s.scale = alpha / r
    def forward(s, x):
        return s.base(x) + ((x.float() @ s.A.t()) @ s.B.t()).to(x.dtype) * s.scale
ad = []; names = {}
for nm, mod in list(model.named_modules()):
    if not re.search(r"layers?\.\d+(\.|$)", nm) or re.search(r"vision|audio|router|embed", nm): continue
    for cn, ch in list(mod.named_children()):
        if isinstance(ch, nn.Linear): l = LoRA(ch, a.r); setattr(mod, cn, l); ad.append(l); names[cn] = names.get(cn, 0) + 1
print("adapters", len(ad), names, flush=True)
if a.gc:
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); print("gradient checkpointing on", flush=True)
# ---- family formatting
gen = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
GEMMA_EMPTY = "<|channel>thought\n<channel|>"
if "<|turn>model" in gen: FAM = "gemma"
elif gen.endswith("<|start|>assistant"): FAM = "harmony"
else: FAM = "plain"
print("format family", FAM, "| gen tail", repr(gen[-60:]), flush=True)
def base_prompt(prompt):
    msgs = ([{"role": "system", "content": prompt["system"]}] if prompt.get("system") else []) + [{"role": "user", "content": prompt["user"]}]
    try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        p = tok.apply_chat_template([{"role": "user", "content": (prompt.get("system") or "") + "\n\n" + prompt["user"]}], tokenize=False, add_generation_prompt=True)
    if FAM == "gemma" and p.endswith(GEMMA_EMPTY): p = p[: -len(GEMMA_EMPTY)]
    return p
def T(s, n=None, tail=False):
    ids = tok(s, add_special_tokens=False)["input_ids"]
    return ids if n is None else (ids[-n:] if tail else ids[:n])
def views(prompt, reas, resp, train):
    """returns dict view -> (prompt_ids, target_ids). eval: 'trace' (reasoning only), 'resp' (response after empty thinking). train: 'train'"""
    bp = T(base_prompt(prompt)); PL = 256 if train else 384; bp = bp[-PL:]
    if FAM == "gemma": to, tc, eo = "<|channel>thought\n", "\n<channel|>", GEMMA_EMPTY
    elif FAM == "harmony": to, tc, eo = "<|channel|>analysis<|message|>", "<|end|><|start|>assistant<|channel|>final<|message|>", "<|channel|>final<|message|>"
    else: to, tc, eo = "", "\n\n", ""
    o = {}
    if train:
        if reas: o["train"] = (bp + T(to), (T(reas, 320) + T(tc) + T(resp))[:448])
        else: o["train"] = (bp + T(eo), T(resp, 448))
    else:
        if reas: o["trace"] = (bp + T(to), T(reas, 384))
        if resp: o["resp"] = (bp + T(eo), T(resp, 384))
    return o
def batchify(items):
    L = max(len(p) + len(r) for p, r in items); ids = torch.full((len(items), L), pad); lab = torch.full((len(items), L), -100); att = torch.zeros((len(items), L), dtype=torch.long)
    for k, (p, r) in enumerate(items):
        n = len(p) + len(r); ids[k, :n] = torch.tensor(p + r); lab[k, len(p):n] = torch.tensor(r); att[k, :n] = 1
    return ids.cuda(), lab.cuda(), att.cuda()
def losses(items):
    ids, lab, att = batchify(items); lg = model(input_ids=ids, attention_mask=att).logits[:, :-1]; tg = lab[:, 1:]; m = tg != -100
    ce = nn.functional.cross_entropy(lg[m].float(), tg[m], reduction="none"); row = torch.nonzero(m)[:, 0]
    return torch.zeros(len(items), device=ce.device).index_add_(0, row, ce) / m.sum(1).clamp(min=1)
def load(path): return [json.loads(l) for l in open(path)]
TEACH = ["large", "beam", "inkling", "muse", "ergo", "nemotron", "maverick", "large3"]
NULLS = ["null_deepseek", "null_cohere", "null_gemini37", "null_haiku", "null_gpt41mini", "null_nova2"]
TRACE = {"large", "beam", "inkling", "muse", "ergo", "nemotron", "null_deepseek", "null_cohere", "null_gemini37"}
def clean(r, t):
    reas = (r.get("reasoning") or "").strip() if t in TRACE else ""; return reas, (r.get("response") or "").strip()
# ---- eval set: odd-index prompts, first per_cap per capability
EV = []
for t in TEACH + NULLS:
    f = f"{W}/full/teacher_out/{t}.jsonl" if t in TEACH else f"{W}/celene/data/null_teacher_out/{t}.jsonl"; bycap = {}
    for r in load(f): bycap.setdefault(r["cap"], []).append(r)
    for cap, rs in bycap.items():
        if cap == "identity": continue
        rs = [r for r in sorted(rs, key=lambda r: int(r["i"])) if int(r["i"]) % 2 == 1][: a.per_cap]
        for r in rs:
            reas, resp = clean(r, t)
            for v, (p, x) in views(r["prompt"], reas, resp, False).items():
                if len(x) >= 4: EV.append((v, t, cap, r["i"], p, x))
EV.sort(key=lambda e: len(e[4]) + len(e[5])); print("eval items", len(EV), flush=True)
# ---- train set: equal mix, fixed order (seed 0), identical for every model
rng = random.Random(0); pools = {}
only = [s for s in a.only.split(",") if s] or (TEACH + NULLS)
for t in only:
    f = f"{W}/stylo/teacher_out2/{t}.jsonl" if t in TEACH else f"{W}/celene/data/null_teacher_out/{t}.jsonl"; bycap = {}
    for r in load(f):
        if r.get("cap") == "identity" or (t in NULLS and int(r["i"]) % 2 == 1): continue
        reas, resp = clean(r, t)
        if len(reas) + len(resp) < 20 or (t in TRACE and not reas): continue
        bycap.setdefault(r["cap"], []).append((r["prompt"], reas, resp))
    for c in sorted(bycap): rng.shuffle(bycap[c])
    seq = []; caps = sorted(bycap); k = 0
    while any(bycap[c] for c in caps):
        c = caps[k % len(caps)]; k += 1
        if bycap[c]: seq.append(bycap[c].pop())
    pools[t] = seq
print("train pools", {t: len(v) for t, v in pools.items()}, flush=True)
need = a.steps * a.bs; TR = []; rnd = 0
while len(TR) < need:
    order = list(only); rng.shuffle(order)
    for t in order: pr, reas, resp = pools[t][rnd % len(pools[t])]; TR.append(views(pr, reas, resp, True)["train"])
    rnd += 1
TR = TR[:need]
res = {"loss": {}, "train": [], "_meta": {"model": name, "fam": FAM, "adapters": len(ad), "names": names, "n_eval": len(EV), "args": vars(a)}}
def evaluate(step):
    out = {}; t0 = time.time(); model.eval()
    with torch.no_grad():
        for k in range(0, len(EV), a.ebs):
            b = EV[k:k + a.ebs]; ls = losses([(e[4], e[5]) for e in b]).tolist()
            for e, l in zip(b, ls): out.setdefault(e[0], {}).setdefault(e[1], {}).setdefault(e[2], {})[str(e[3])] = l
    res["loss"][str(step)] = out; res["_meta"]["seconds"] = round(time.time() - t00)
    json.dump(res, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out if step == a.steps else a.out + ".partial")
    print("eval step", step, round(time.time() - t0), "s", flush=True)
evaluate(0)
params = [q for l in ad for q in (l.A, l.B)]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); t0 = time.time(); tot = 0.0
ck = {int(x) for x in a.ckpt.split(",")} | {a.steps}
for step in range(a.steps):
    for g in opt.param_groups: g["lr"] = a.lr * min(1.0, (step + 1) / 10)
    b = TR[step * a.bs:(step + 1) * a.bs]; sl = 0.0
    if a.gc: model.train()
    for k in range(0, a.bs, a.mb):
        loss = losses(b[k:k + a.mb]).sum() / a.bs; loss.backward(); sl += loss.item()
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); tot += sl; res["train"].append(sl)
    if (step + 1) % 10 == 0: print("step", step + 1, "loss", round(tot / 10, 3), round(time.time() - t0), "s", "mem", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True); tot = 0.0
    if (step + 1) in ck: evaluate(step + 1)
if os.path.exists(a.out + ".partial"): os.remove(a.out + ".partial")
print("SAV_DONE", name, round(time.time() - t00), "s", flush=True)
