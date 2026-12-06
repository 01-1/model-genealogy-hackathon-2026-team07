"""NULL STUDENTS (isolation-legal synthetic population): LoRA-fine-tune the unrelated public reference (Qwen2.5-7B) on the
traces+answers of ONE source (a null teacher, or a real teacher from held-out prompts as a positive control), then score every
trace teacher's and every trace null's reasoning on the 240 eval prompts, exactly as the students were scored
(prompt[-768:], reasoning[:512], mean token loss). Recipe copied from mg/ft_ref.py (LoRA r16 on all proj, lr 2e-4).
Null sources are trained on EVEN item indices only; analyse their shifts on ODD items (no prompt-content leakage).
usage: mn_ns.py --sources BASE,null_deepseek,...   -> data/matchednull/scores_ns/NS_<source>.json  {source: {cap: {i: loss}}}"""
import json, glob, os, sys, time, random, argparse, subprocess, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct"); ap.add_argument("--sources", required=True)
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=16); ap.add_argument("--ebs", type=int, default=8); ap.add_argument("--need", type=float, default=24); ap.add_argument("--tag", default="NS")
a = ap.parse_args(); W = "/home/team07/work"; M = W + "/celene/data/matchednull/"; OUT = M + "scores_ns"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained(a.repo); model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, low_cpu_mem_usage=True); model.eval()
for p in model.parameters(): p.requires_grad = False
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
dev = None
while dev is None:
    g, m = max(free().items(), key=lambda kv: kv[1])
    if m >= a.need:
        try: model = model.to(f"cuda:{g}"); dev = f"cuda:{g}"; print("claimed gpu", g, "free", round(m), flush=True)
        except (torch.OutOfMemoryError, RuntimeError): model = model.cpu(); torch.cuda.empty_cache(); print("oom on move", flush=True)
    if dev is None: time.sleep(5)
pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
class LoRA(nn.Module):
    def __init__(s, base, r, alpha=32):
        super().__init__(); s.base = base; d = base.weight.device
        s.A = nn.Parameter(torch.randn(r, base.in_features, device=d) * 0.01); s.B = nn.Parameter(torch.zeros(base.out_features, r, device=d)); s.scale = alpha / r; s.on = False
    def forward(s, x):
        y = s.base(x)
        if s.on: y = y + ((x.float() @ s.A.t()) @ s.B.t()).to(y.dtype) * s.scale
        return y
    def reset(s): nn.init.normal_(s.A, std=0.01); nn.init.zeros_(s.B)
ad = []
for name, mod in list(model.named_modules()):
    for cn in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        ch = getattr(mod, cn, None)
        if isinstance(ch, nn.Linear): l = LoRA(ch, a.r); setattr(mod, cn, l); ad.append(l)
print("adapters", len(ad), flush=True)
def enc(prompt, text, maxr, maxp):
    msgs = ([{"role": "system", "content": prompt["system"]}] if prompt.get("system") else []) + [{"role": "user", "content": prompt["user"]}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(p, add_special_tokens=False)["input_ids"][-maxp:], tok(text, add_special_tokens=False)["input_ids"][:maxr]
def batchify(items):
    L = max(len(p) + len(r) for p, r in items); ids = torch.full((len(items), L), pad); lab = torch.full((len(items), L), -100); att = torch.zeros((len(items), L), dtype=torch.long)
    for k, (p, r) in enumerate(items):
        n = len(p) + len(r); ids[k, :n] = torch.tensor(p + r); lab[k, len(p):n] = torch.tensor(r); att[k, :n] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)
def losses(items):
    ids, lab, att = batchify(items); lg = model(input_ids=ids, attention_mask=att).logits[:, :-1].float(); tg = lab[:, 1:]
    ce = nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), ignore_index=-100, reduction="none").view(tg.shape)
    m = (tg != -100).float(); return (ce * m).sum(1) / m.sum(1).clamp(min=1)
def load(path): return [json.loads(l) for l in open(path)]
TRACE_T = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
FILES = [f"{W}/full/teacher_out/{t}.jsonl" for t in TRACE_T] + sorted(glob.glob(M + "old_null/*.jsonl")) + sorted(glob.glob(M + "null_out/*.jsonl"))
EV = []
for f in FILES:
    t = os.path.basename(f)[:-6]
    for r in load(f):
        if (r.get("reasoning") or "").strip():
            p, x = enc(r["prompt"], r["reasoning"], 512, 768)
            if len(x) >= 4: EV.append((t, r["cap"], r["i"], p, x))
EV.sort(key=lambda e: len(e[3]) + len(e[4])); EVALL = EV; EVODD = [e for e in EV if e[2] % 2 == 1]; print("eval items", len(EV), "odd", len(EVODD), flush=True)
def retry(fn):
    for k in range(40):
        try: return fn()
        except (torch.OutOfMemoryError, RuntimeError) as e:
            torch.cuda.empty_cache(); print("oom, retry", k, str(e)[:60], flush=True); time.sleep(6)
    sys.exit(4)
def evaluate(path, EV=None):
    EV = EV or EVALL; res = {}; t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(EV), a.ebs):
            b = EV[k:k + a.ebs]; ls = retry(lambda: losses([(e[3], e[4]) for e in b]).tolist())
            for e, l in zip(b, ls): res.setdefault(e[0], {}).setdefault(e[1], {})[str(e[2])] = l
    json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); print("eval done", path, round(time.time() - t0), "s", flush=True)
for T in a.sources.split(","):
    out = f"{OUT}/{a.tag}_{T}.json"
    if os.path.exists(out): continue
    for l in ad: l.on = False
    if T == "BASE": evaluate(out); continue
    isnull = T.startswith("null_")
    src = (glob.glob(M + f"*/{T}.jsonl")[0] if isnull else f"{W}/stylo/teacher_out2/{T}.jsonl")
    tr = []
    for r in load(src):
        if r.get("cap") == "identity" or (isnull and r["i"] % 2 == 1): continue      # nulls: train on even items only
        text = ((r.get("reasoning") or "").strip() + "\n\n" + (r.get("response") or "").strip()).strip()
        if len(text) < 20 or not (r.get("reasoning") or "").strip(): continue
        p, x = enc(r["prompt"], text, 640, 512)
        if len(x) >= 8: tr.append((p, x))
    print(T, "train items", len(tr), flush=True)
    for l in ad: l.reset(); l.on = True
    params = [q for l in ad for q in (l.A, l.B)]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); t0 = time.time(); random.shuffle(tr); tot = 0.0
    for step in range(a.steps):
        b = [tr[(step * a.bs + j) % len(tr)] for j in range(a.bs)]
        for g in opt.param_groups: g["lr"] = a.lr * min(1.0, (step + 1) / 20)
        def one():
            opt.zero_grad(set_to_none=True); loss = losses(b).mean(); loss.backward(); return loss.item()
        lv = retry(one); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); tot += lv
        if (step + 1) % 100 == 0: print(T, "step", step + 1, "loss", round(tot / 100, 3), round(time.time() - t0), "s", flush=True); tot = 0.0
    opt.zero_grad(set_to_none=True); evaluate(out, EVODD)      # fine-tunes are analysed on odd items only
print("NS_DONE", a.sources, flush=True)
