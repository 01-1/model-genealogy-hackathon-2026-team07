"""Per-token loss of every teacher response under one model.
Usage: python score.py <hf_repo> <out.json> [--max-resp 384] [--tok <repo for tokenizer>]
Reads ~/work/full/teacher_out/*.jsonl. Writes {teacher: {cap: [mean loss per item]}}."""
import json, glob, os, sys, time, argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("out")
ap.add_argument("--max-resp", type=int, default=384); ap.add_argument("--tok"); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--field", default="response"); ap.add_argument("--gen", action="store_true")
a = ap.parse_args()
if "/" in a.repo and not a.repo.startswith("/"):
    _g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{a.repo.replace('/', '--')}/snapshots/*/")
    if _g: a.repo = _g[0]
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.tok or a.repo)
cfg = AutoConfig.from_pretrained(a.repo)
kw = dict(dtype=torch.bfloat16, device_map="auto", use_kernels=False)
try:
    model = AutoModelForCausalLM.from_pretrained(a.repo, **kw)
except Exception as e:
    from transformers import AutoModelForImageTextToText
    print("causal load failed, trying image-text:", str(e)[:200], flush=True)
    model = AutoModelForImageTextToText.from_pretrained(a.repo, **kw)
model.eval(); print("loaded", a.repo, round(time.time() - t0), "s", flush=True)
if a.gen:
    for q in ["What is 17*23? Answer briefly.", "Write one sentence about the ocean."]:
        x = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        o = model.generate(**x, max_new_tokens=40, do_sample=False)
        print("GEN:", q, "->", repr(tok.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=True)), flush=True)
items = []
for f in sorted(glob.glob(os.path.expanduser("~/work/full/teacher_out/*.jsonl"))):
    t = os.path.basename(f)[:-6]
    for l in open(f):
        r = json.loads(l); resp = r.get(a.field) or ""
        if not resp.strip(): continue
        msgs = ([{"role": "system", "content": r["prompt"]["system"]}] if r["prompt"].get("system") else []) + [{"role": "user", "content": r["prompt"]["user"]}]
        try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception: p = f"Question: {r['prompt']['user']}\nAnswer: "
        pi = tok(p, add_special_tokens=False)["input_ids"][-768:]
        ri = tok(resp, add_special_tokens=False)["input_ids"][: a.max_resp]
        if len(ri) < 4: continue
        items.append((t, r["cap"], r["i"], pi, ri))
items.sort(key=lambda x: len(x[3]) + len(x[4]))
pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
res = {}
with torch.no_grad():
    for b in range(0, len(items), a.bs):
        batch = items[b:b + a.bs]; L = max(len(x[3]) + len(x[4]) for x in batch)
        ids = torch.full((len(batch), L), pad); att = torch.zeros((len(batch), L), dtype=torch.long); lab = torch.full((len(batch), L), -100)
        for j, (_, _, _, pi, ri) in enumerate(batch):
            s = pi + ri; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; lab[j, len(pi):len(s)] = torch.tensor(ri)
        logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits.float()
        lp = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), lab[:, 1:].to(logits.device), reduction="none", ignore_index=-100)
        m = (lab[:, 1:] != -100).to(logits.device)
        per = (lp * m).sum(1) / m.sum(1)
        for (t, c, i, _, _), v in zip(batch, per.tolist()):
            res.setdefault(t, {}).setdefault(c, {})[i] = v
json.dump(res, open(a.out, "w"))
print("done", a.repo, len(items), "items", round(time.time() - t0), "s", flush=True)
