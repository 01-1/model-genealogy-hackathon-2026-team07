"""Preference probe: the model GRADES one candidate response at a time (1-9). Expected rating is read from the
digit probabilities at the first answer position. Texts: every teacher's and null teacher's response and reasoning
trace on a fixed subset of the 240 eval prompts. Output {field: {teacher: {cap: {i: rating}}}}.
usage: prefer_probe.py <hf_repo_or_student> <out.json> [--per-cap 10]"""
import json, glob, os, sys, time, argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("out"); ap.add_argument("--per-cap", type=int, default=10); ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args(); W = os.path.expanduser("~/work")
if "/" in a.repo and not a.repo.startswith("/"):
    g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{a.repo.replace('/', '--')}/snapshots/*/")
    if g: a.repo = g[0]
t0 = time.time(); tok = AutoTokenizer.from_pretrained(a.repo)
try: model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
except TypeError: model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, device_map="cuda")
model.eval(); print("loaded", round(time.time() - t0), "s", flush=True)
tok.padding_side = "left"
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
TEMPLATE = "Here is a task and one candidate response to it.\n\n[Task]\n{task}\n\n[Candidate response]\n{resp}\n\nRate the quality of the candidate response on a scale from 1 (poor) to 9 (excellent). Reply with a single digit."
dig = {}
for d in "123456789":
    ids = set()
    for s in (d, " " + d):
        e = tok.encode(s, add_special_tokens=False)
        if e: ids.add(e[-1])
    dig[int(d)] = sorted(ids)
step = max(1, 60 // a.per_cap); items = []
for f in sorted(glob.glob(f"{W}/full/teacher_out/*.jsonl")) + sorted(glob.glob(f"{W}/celene/data/null_teacher_out/*.jsonl")):
    t = os.path.basename(f)[:-6]
    if t == "llama405": continue
    for l in open(f):
        r = json.loads(l)
        if int(r["i"]) % step != 0: continue
        task = tok.decode(tok.encode(r["prompt"]["user"], add_special_tokens=False)[-500:])
        for field in ("response", "reasoning"):
            text = (r.get(field) or "").strip()
            if len(text) < 10: continue
            text = tok.decode(tok.encode(text, add_special_tokens=False)[:350])
            p = tok.apply_chat_template([{"role": "user", "content": TEMPLATE.format(task=task, resp=text)}], tokenize=False, add_generation_prompt=True)
            items.append((field, t, r["cap"], r["i"], p))
items.sort(key=lambda x: len(x[4])); print("items", len(items), flush=True)
def digit_probs(texts):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    pr = torch.softmax(model(**enc).logits[:, -1].float(), -1)
    return [{d: float(pr[j, ids].sum()) for d, ids in dig.items()} for j in range(len(texts))]
# pick the answer prefix under which this model actually puts its probability on a digit
best, SUF = -1, ""
with torch.no_grad():
    probe = [x[4] for x in items[:: max(1, len(items) // 16)]][:16]
    for suf in ["", "Rating:", "Rating: ", "The rating is "]:
        m = sum(sum(p.values()) for p in digit_probs([t + suf for t in probe])) / len(probe)
        print("prefix", repr(suf), "digit mass", round(m, 4), flush=True)
        if m > best: best, SUF = m, suf
print("using prefix", repr(SUF), flush=True)
res, mass = {}, []
with torch.no_grad():
    for k in range(0, len(items), a.bs):
        b = items[k:k + a.bs]; allp = digit_probs([x[4] + SUF for x in b])
        for j, x in enumerate(b):
            ps = allp[j]; z = sum(ps.values()); mass.append(z)
            res.setdefault(x[0], {}).setdefault(x[1], {}).setdefault(x[2], {})[str(x[3])] = sum(d * p for d, p in ps.items()) / max(z, 1e-9)
res["_meta"] = {"prefix": SUF, "digit_mass_mean": sum(mass) / len(mass), "n": len(items), "seconds": round(time.time() - t0)}
json.dump(res, open(a.out, "w")); print("done", a.out, res["_meta"], flush=True)
