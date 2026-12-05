"""[extract_acts.py + --keys-from filter, for the rotation test]
Mean-pooled residual activations per student over the teacher prompts (T5).
Usage (node): CUDA_VISIBLE_DEVICES=k uv run --locked python mg/extract_acts.py <repo_or_path> <out.npz> [--tok path]
Captures hidden states at 3 depths (25%, 50%, 75% of layers) on the prompt+teacher-response
text for every item in ~/work/full/teacher_out/*.jsonl (response capped at 256 tokens),
pooled over response tokens only. Saves arrays [n_items, d] per layer plus item keys.
Reference models (base / public control) run through the same script."""
import argparse
import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("out"); ap.add_argument("--tok"); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--max-resp", type=int, default=256)
ap.add_argument("--keys-from", help="npz whose keys define the item set (reproduces that run's batching exactly)")
a = ap.parse_args()
if "/" in a.repo and not a.repo.startswith("/"):
    g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{a.repo.replace('/', '--')}/snapshots/*/")
    if g: a.repo = g[0]
tok = AutoTokenizer.from_pretrained(a.tok or a.repo)
kw = dict(dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
try:
    model = AutoModelForCausalLM.from_pretrained(a.repo, **kw)
except Exception as e:
    print("causal load failed:", str(e)[:150], flush=True)
    model = AutoModelForImageTextToText.from_pretrained(a.repo, **kw)
model.eval()
nL = model.config.num_hidden_layers if hasattr(model.config, "num_hidden_layers") else model.config.text_config.num_hidden_layers
layers = [max(1, nL // 4), nL // 2, (3 * nL) // 4]
print("layers", layers, "of", nL, flush=True)
items = []
for f in sorted(glob.glob(os.path.expanduser("~/work/full/teacher_out/*.jsonl"))):
    t = os.path.basename(f)[:-6]
    for l in open(f):
        r = json.loads(l); resp = (r.get("response") or "").strip()
        if not resp: continue
        msgs = ([{"role": "system", "content": r["prompt"]["system"]}] if r["prompt"].get("system") else []) + [{"role": "user", "content": r["prompt"]["user"]}]
        try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception: p = f"Question: {r['prompt']['user']}\nAnswer: "
        pi = tok(p, add_special_tokens=False)["input_ids"][-512:]
        ri = tok(resp, add_special_tokens=False)["input_ids"][: a.max_resp]
        if len(ri) < 4: continue
        items.append((f"{t}|{r['cap']}|{r['i']}", pi, ri))
if a.keys_from:
    keep = set(map(str, np.load(a.keys_from)["keys"])); items = [x for x in items if x[0] in keep]
items.sort(key=lambda x: len(x[1]) + len(x[2]))
pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
keys, acts = [], {L: [] for L in layers}
with torch.no_grad():
    for b in range(0, len(items), a.bs):
        batch = items[b:b + a.bs]; Lmax = max(len(x[1]) + len(x[2]) for x in batch)
        ids = torch.full((len(batch), Lmax), pad); att = torch.zeros((len(batch), Lmax), dtype=torch.long); rmask = torch.zeros((len(batch), Lmax))
        for j, (_, pi, ri) in enumerate(batch):
            s = pi + ri; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; rmask[j, len(pi):len(s)] = 1
        out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True)
        hs = out.hidden_states
        m = rmask.cuda().unsqueeze(-1)
        for L in layers:
            h = hs[L].float()
            acts[L].append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        keys += [x[0] for x in batch]
np.savez_compressed(a.out, keys=np.array(keys), **{f"L{L}": np.concatenate(v) for L, v in acts.items()})
print("saved", a.out, len(keys), "items", flush=True)
