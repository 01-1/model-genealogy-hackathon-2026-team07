"""In-context teacher likelihood of student text (PHLE adaptation). For each target prompt p (capability c), context =
k examples of teacher T's text on OTHER prompts of capability c as plain documents, then the target task header, then
the student's text x scored teacher-forced (first 200 tokens) under a public scorer in raw text mode.
One prefix forward per (T, c, p), KV cache expanded over all students' x for that prompt.
usage: icl_score.py --view ans|think --ctxset main|xcap --out raw.jsonl [--repo Qwen/Qwen2.5-7B-Instruct] [--seed 0]
rows: {cap, key, ctx, ll:{student: sum_logprob}} and {cap, key, ctx:"_ntok", ll:{student: n}}"""
import json, glob, os, sys, time, argparse, random, copy, ast, torch, torch.nn.functional as F
sys.path.insert(0, "/home/team07/work/stylo")
from teachers import split_student
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("--view", default="ans"); ap.add_argument("--ctxset", default="main"); ap.add_argument("--out", required=True)
ap.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--k", type=int, default=4)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--caps", default="reasoning,math,IF,agentic"); ap.add_argument("--only", default="")
ap.add_argument("--nprompts", type=int, default=15)
a = ap.parse_args(); W = "/home/team07/work"; CAPS = ["reasoning", "math", "IF", "agentic"]
FIELD = "response" if a.view == "ans" else "reasoning"; LABEL = "Response" if a.view == "ans" else "Reasoning"
REAL = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"] if a.view == "ans" else ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
NULL = ["cohere", "deepseek", "gemini", "gemini37", "gpt41mini", "haiku", "nova2", "sonnet55"] if a.view == "ans" else ["cohere", "deepseek", "gemini37"]
def ptxt(p):
    if isinstance(p, str):
        try: p = ast.literal_eval(p)
        except Exception: return p
    return ((p.get("system") + "\n\n") if p.get("system") else "") + p["user"]
def load_t(f, imax=None):
    d = {}
    for l in open(f):
        r = json.loads(l); t = (r.get(FIELD) or "").strip(); i = int(r["i"])
        if len(t) >= 30 and (imax is None or i < imax): d[(r["cap"], i)] = (ptxt(r["prompt"]), t)
    return d
TD = {t: load_t(f"{W}/stylo/teacher_out2/{t}.jsonl", 140) for t in REAL}
ND = {"null_" + t: load_t(f"{W}/celene/data/null_teacher_out/null_{t}.jsonl") for t in NULL}
def pools(D):
    out = {}
    for c in CAPS:
        sets = [set(i for (cc, i) in d if cc == c) for d in D.values()]
        out[c] = sorted(set.intersection(*sets))
    return out
TP, NP = pools(TD), pools(ND)
print("real pool", {c: len(v) for c, v in TP.items()}, "null pool", {c: len(v) for c, v in NP.items()}, flush=True)
# ---- targets
P = json.load(open(f"{W}/stylo/prompts2.json")); sel = [i for i in range(140, 200) if i % 4 == 0][:a.nprompts]
items = {}  # (cap, key) -> [task, {student: text}]
def add(cap, key, task, s, x):
    x = (x or "").strip()
    if len(x) < 20: return
    items.setdefault((cap, key), [task, {}])[1][s] = x
files = [f for f in sorted(glob.glob(f"{W}/stylo/gens/*.jsonl"))] + (sorted(glob.glob(f"{W}/celene/data/iclstyle/ctrl_*.jsonl")) if a.view == "ans" else [])
only = set(a.only.split(",")) if a.only else None
for f in files:
    n = os.path.basename(f)[:-6]
    if only and not any(n.startswith(o) for o in only): continue
    for l in open(f):
        r = json.loads(l)
        if r["cap"] not in CAPS or int(r["i"]) not in sel: continue
        th, an = split_student(r["raw"])
        add(r["cap"], str(int(r["i"])), ptxt(P[r["cap"]][int(r["i"])]), n, an if a.view == "ans" else th)
if a.view == "think":  # forced-thinking continuations (variant N0, 'a' prompt set) for students without spontaneous think blocks
    AP = {(json.loads(l)["cap"], int(json.loads(l)["i"])): ptxt(json.loads(l)["prompt"]) for l in open(f"{W}/full/teacher_out/beam.jsonl")}
    for f in sorted(glob.glob(f"{W}/celene/data/forced/*.jsonl")):
        n = os.path.basename(f)[:-6]; n = {"REF_qwen": "ctrl_qwen", "REF_phi4": "ctrl_phi4"}.get(n, n)
        if only and not any(n.startswith(o) for o in only): continue
        for l in open(f):
            r = json.loads(l)
            if r["var"] not in ("N0", "N1") or r["cap"] not in CAPS: continue
            add(r["cap"], ("F" if r["var"] == "N0" else "G") + str(int(r["i"])), AP[(r["cap"], int(r["i"]))], n, r["cont"])
caps = a.caps.split(",")
keys = sorted(set(k for (_, k) in items), key=lambda k: (k[0] in "FG", int(k.lstrip("FG")), k[0]))
order = [(c, k) for k in keys for c in caps if (c, k) in items]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l); done.add((r["cap"], r["key"], r["ctx"]))
print("items", len(order), "students", len(set(s for v in items.values() for s in v[1])), "resume", len(done), flush=True)
# ---- model
t0 = time.time(); tok = AutoTokenizer.from_pretrained(a.repo)
model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16, device_map="cuda"); model.eval()
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
print("loaded", round(time.time() - t0), flush=True)
_tc = {}
def enc(s, n=None):
    k = (s, n)
    if k not in _tc: ids = tok.encode(s, add_special_tokens=False); _tc[k] = ids[:n] if n else ids
    return _tc[k]
H1, H2, SEP = enc("### Task\n"), enc(f"\n### {LABEL}\n"), enc("\n\n")
def prefix(cap, key, task, ctx):
    """ctx: 'none' | teacher | null_teacher | teacher@x (examples from the next capability instead of the same one)"""
    ids = []
    if ctx != "none":
        t = ctx.split("@")[0]; ecap = CAPS[(CAPS.index(cap) + 1) % 4] if ctx.endswith("@x") else cap
        D, pool = (ND, NP) if t.startswith("null_") else (TD, TP)
        rng = random.Random(f"{a.seed}|{ecap}|{cap}|{key}|{'n' if t.startswith('null_') else 'r'}")
        pl = [i for i in pool[ecap] if D[t][(ecap, i)][0] != task]
        if len(pl) < a.k: pl = sorted(i for (c, i) in D[t] if c == ecap)
        ex = rng.sample(pl, a.k)
        for i in ex:
            pt, tx = D[t][(ecap, i)]
            ids += H1 + enc(pt, 150) + H2 + enc(tx, 250) + SEP
    return ids + H1 + enc(task, 300) + H2
@torch.no_grad()
def score(pids, xs):
    pid = torch.tensor([pids], device="cuda"); out = model(pid, use_cache=True)
    last = F.log_softmax(out.logits[0, -1].float(), -1); pkv = out.past_key_values; n0 = pid.shape[1]; res = []
    for b in range(0, len(xs), a.bs):
        ch = xs[b:b + a.bs]; B = len(ch); L = max(map(len, ch))
        ids = torch.full((B, L), pad, device="cuda", dtype=torch.long); m = torch.zeros((B, L), device="cuda", dtype=torch.long)
        for j, x in enumerate(ch): ids[j, :len(x)] = torch.tensor(x, device="cuda"); m[j, :len(x)] = 1
        c = copy.deepcopy(pkv); c.batch_repeat_interleave(B)
        o = model(ids, past_key_values=c, attention_mask=torch.cat([torch.ones((B, n0), device="cuda", dtype=torch.long), m], 1))
        lg = o.logits[:, :-1]
        for r0 in range(0, B, 8):
            lp = F.log_softmax(lg[r0:r0 + 8].float(), -1).gather(-1, ids[r0:r0 + 8, 1:, None])[..., 0] * m[r0:r0 + 8, 1:]
            res += (lp.sum(1) + last[ids[r0:r0 + 8, 0]]).tolist()
        del o, lg, c
    return res
CTX = (["none"] + REAL + list(ND)) if a.ctxset == "main" else [t + "@x" for t in REAL]
fo = open(a.out, "a"); t0 = time.time()
for n, (cap, key) in enumerate(order):
    task, sx = items[(cap, key)]; ss = sorted(sx); xs = [enc(sx[s], 200) for s in ss]
    keep = [j for j, x in enumerate(xs) if len(x) >= 8]; ss = [ss[j] for j in keep]; xs = [xs[j] for j in keep]
    if not ss: continue
    if (cap, key, "_ntok") not in done: fo.write(json.dumps({"cap": cap, "key": key, "ctx": "_ntok", "ll": {s: len(x) for s, x in zip(ss, xs)}}) + "\n")
    for ctx in CTX:
        if (cap, key, ctx) in done: continue
        pf = prefix(cap, key, task, ctx)
        for attempt in range(40):  # shared GPUs: wait out other jobs' memory spikes rather than die
            try: ll = score(pf, xs); break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); time.sleep(8); a.bs = max(4, a.bs // 2) if attempt % 3 == 2 else a.bs; print("OOM retry", attempt, "bs", a.bs, flush=True)
        else: raise SystemExit("persistent OOM")
        fo.write(json.dumps({"cap": cap, "key": key, "ctx": ctx, "ll": {s: round(v, 3) for s, v in zip(ss, ll)}}) + "\n")
    fo.flush(); _tc.clear()
    print(n + 1, "/", len(order), cap, key, len(ss), round(time.time() - t0), flush=True)
print("done", flush=True)
