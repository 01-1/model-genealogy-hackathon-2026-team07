"""Isolation track: build a 'bleed matrix' on an UNRELATED public model. For each teacher T, LoRA-fine-tune the
public reference on T's text (held-out prompts), then score every teacher's and null teacher's text on the same
240 eval prompts the students were scored on. Output per run: {view: {teacher: {cap: {i: loss}}}}.
usage: ft_ref.py --repo Qwen/Qwen2.5-7B-Instruct --tag qwen --teachers BASE,beam,inkling"""
import json, glob, os, sys, time, math, random, argparse, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct"); ap.add_argument("--tag", default="qwen")
ap.add_argument("--teachers", required=True); ap.add_argument("--steps", type=int, default=250); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16); ap.add_argument("--ebs", type=int, default=12)
a = ap.parse_args(); W = os.path.expanduser("~/work"); OUT = f"{W}/celene/data/scores_ft"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained(a.repo); model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, device_map="cuda"); model.eval()
for p in model.parameters(): p.requires_grad = False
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
def enc(prompt, text, maxr):
    msgs = ([{"role": "system", "content": prompt["system"]}] if prompt.get("system") else []) + [{"role": "user", "content": prompt["user"]}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(p, add_special_tokens=False)["input_ids"][-512:], tok(text, add_special_tokens=False)["input_ids"][:maxr]
def batchify(items):
    L = max(len(p) + len(r) for p, r in items); ids = torch.full((len(items), L), pad); lab = torch.full((len(items), L), -100); att = torch.zeros((len(items), L), dtype=torch.long)
    for k, (p, r) in enumerate(items):
        n = len(p) + len(r); ids[k, :n] = torch.tensor(p + r); lab[k, len(p):n] = torch.tensor(r); att[k, :n] = 1
    return ids.cuda(), lab.cuda(), att.cuda()
def losses(items):
    ids, lab, att = batchify(items); lg = model(input_ids=ids, attention_mask=att).logits[:, :-1].float(); tg = lab[:, 1:]
    ce = nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), ignore_index=-100, reduction="none").view(tg.shape)
    m = (tg != -100).float(); return (ce * m).sum(1) / m.sum(1).clamp(min=1)
def load(path): return [json.loads(l) for l in open(path)]
# ---- eval sets: exactly the texts the students were scored on
EV = []   # (view, teacher, cap, i, p, r)
for f in sorted(glob.glob(f"{W}/full/teacher_out/*.jsonl")) + sorted(glob.glob(f"{W}/celene/data/null_teacher_out/*.jsonl")):
    t = os.path.basename(f)[:-6]
    if t == "llama405": continue
    for r in load(f):
        if (r.get("reasoning") or "").strip():
            p, x = enc(r["prompt"], r["reasoning"], 512)
            if len(x) >= 4: EV.append(("trace", t, r["cap"], r["i"], p, x))
        if (r.get("response") or "").strip() and (t in ("maverick", "large3", "large", "beam", "inkling", "muse", "ergo", "nemotron", "null_haiku", "null_gemini", "null_gpt41mini", "null_nova2")):
            p, x = enc(r["prompt"], r["response"], 384)
            if len(x) >= 4: EV.append(("resp", t, r["cap"], r["i"], p, x))
EV.sort(key=lambda e: len(e[4]) + len(e[5])); print("eval items", len(EV), flush=True)
def evaluate(path):
    res = {}; t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(EV), a.ebs):
            b = EV[k:k + a.ebs]; ls = losses([(e[4], e[5]) for e in b]).tolist()
            for e, l in zip(b, ls): res.setdefault(e[0], {}).setdefault(e[1], {}).setdefault(e[2], {})[str(e[3])] = l
    json.dump(res, open(path, "w")); print("eval done", path, round(time.time() - t0), "s", flush=True)
for T in a.teachers.split(","):
    out = f"{OUT}/{a.tag}__{T}.json"
    if os.path.exists(out): continue
    for l in ad: l.on = False
    if T == "BASE": evaluate(out); continue
    src = f"{W}/stylo/teacher_out2/{T}.jsonl" if not T.startswith("null_") else f"{W}/celene/data/null_teacher_out/{T}.jsonl"
    tr = []
    for r in load(src):
        if r.get("cap") == "identity": continue
        text = ((r.get("reasoning") or "").strip() + "\n\n" + (r.get("response") or "").strip()).strip()
        if len(text) < 20: continue
        p, x = enc(r["prompt"], text, 640)
        if len(x) >= 8: tr.append((p, x))
    for l in ad: l.reset(); l.on = True
    params = [q for l in ad for q in (l.A, l.B)]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); t0 = time.time(); random.shuffle(tr); tot = 0.0
    for step in range(a.steps):
        b = [tr[(step * a.bs + j) % len(tr)] for j in range(a.bs)]
        for g in opt.param_groups: g["lr"] = a.lr * min(1.0, (step + 1) / 20)
        loss = losses(b).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); tot += loss.item()
        if (step + 1) % 50 == 0: print(T, "step", step + 1, "loss", round(tot / 50, 3), round(time.time() - t0), "s", flush=True); tot = 0.0
    evaluate(out)
print("FT_DONE", a.teachers, flush=True)
