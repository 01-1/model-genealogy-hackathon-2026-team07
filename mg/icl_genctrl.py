"""Control students for ICL-style experiment: a public model's own greedy answers (200 tokens) to the 15-per-capability
eval prompts. usage: icl_genctrl.py <hf_repo> <name>  -> data/iclstyle/ctrl_<name>.jsonl"""
import json, os, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
repo, name = sys.argv[1], sys.argv[2]
out = f"/home/team07/work/celene/data/iclstyle/ctrl_{name}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
P = json.load(open("/home/team07/work/stylo/prompts2.json"))
items = [(c, i, v[i]) for c, v in P.items() for i in range(140, 200) if i % 4 == 0]
t0 = time.time(); tok = AutoTokenizer.from_pretrained(repo); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda"); model.eval()
print("loaded", round(time.time() - t0), flush=True)
texts = []
for _, _, it in items:
    m = ([{"role": "system", "content": it["system"]}] if it.get("system") else []) + [{"role": "user", "content": it["user"]}]
    texts.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
res = [None] * len(texts); order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
for b in range(0, len(order), 20):
    idx = order[b:b + 20]
    enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad(): g = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
    for k, row in zip(idx, g[:, enc["input_ids"].shape[1]:]): res[k] = tok.decode(row, skip_special_tokens=True)
    print("batch", b, round(time.time() - t0), flush=True)
with open(out, "w") as f:
    for (c, i, _), r in zip(items, res): f.write(json.dumps({"cap": c, "i": i, "response": r, "raw": r}) + "\n")
print("done", out, flush=True)
