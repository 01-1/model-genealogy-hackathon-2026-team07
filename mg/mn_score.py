"""Matched-null scoring: per-item mean token loss of null-teacher REASONING traces under one model.
Same tokenisation / truncation / loss as mg/score_null.py and mg/score_ref.py (--field reasoning --max-resp 512),
but (a) reads the new nulls in data/matchednull/null_out (or --dirs), (b) skips items with no reasoning instead of
falling back to the response, (c) CPU-staged GPU claim as in mg/idio_dump.py.
usage: mn_score.py <hf_repo> <out.json> [--dirs d1,d2] [--need GB] [--bs 2] [--wait sec]
writes {null: {cap: {i: mean loss}}} and <out>.ntok.json with the token counts."""
import json, glob, os, sys, time, argparse, subprocess, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("out")
ap.add_argument("--dirs", default="/home/team07/work/celene/data/matchednull/null_out")
ap.add_argument("--max-resp", type=int, default=512); ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--need", type=float, default=42); ap.add_argument("--wait", type=float, default=1800)
ap.add_argument("--only", default=""); ap.add_argument("--per-cap", type=int, default=10**6); ap.add_argument("--split-after", type=float, default=1e9); ap.add_argument("--margin", type=float, default=10.0)
a = ap.parse_args()
if "/" in a.repo and not a.repo.startswith("/"):
    _g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{a.repo.replace('/', '--')}/snapshots/*/")
    if _g: a.repo = _g[0]
W = "/home/team07/work/celene/data/matchednull/"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.repo)
items = []
for d in a.dirs.split(","):
    for f in sorted(glob.glob(d + "/*.jsonl")):
        t = os.path.basename(f)[:-6]
        if a.only and t not in a.only.split(","): continue
        for l in open(f):
            r = json.loads(l); resp = r.get("reasoning") or ""
            if not resp.strip() or r["i"] >= a.per_cap: continue
            msgs = ([{"role": "system", "content": r["prompt"]["system"]}] if r["prompt"].get("system") else []) + [{"role": "user", "content": r["prompt"]["user"]}]
            try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception: p = f"Question: {r['prompt']['user']}\nAnswer: "
            pi = tok(p, add_special_tokens=False)["input_ids"][-768:]
            ri = tok(resp, add_special_tokens=False)["input_ids"][: a.max_resp]
            if len(ri) < 4: continue
            items.append((t, r["cap"], r["i"], pi, ri))
items.sort(key=lambda x: len(x[3]) + len(x[4]))
print("items", len(items), flush=True)
kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True)
try:
    model = AutoModelForCausalLM.from_pretrained(a.repo, **kw)
except Exception as e:
    from transformers import AutoModelForImageTextToText
    print("causal load failed, trying image-text:", str(e)[:200], flush=True)
    model = AutoModelForImageTextToText.from_pretrained(a.repo, **kw)
model.eval(); print("loaded on cpu", a.repo, round(time.time() - t0), "s", flush=True)
LK = W + "locks/"; os.makedirs(LK, exist_ok=True)
def maxgpu():
    try: return int(open(W + "MAXGPU").read().strip())
    except Exception: return 2
def need_gb():
    try: return float(json.load(open(W + "need.json")).get(os.path.basename(a.out)[:8], a.need))
    except Exception: return a.need
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
def live_locks():
    n = 0
    for f in glob.glob(LK + "gpu*"):
        try:
            if os.path.exists("/proc/" + open(f).read().strip()): n += 1
            else: os.remove(f)
        except Exception: pass
    return n
dev = None; tw = time.time(); lock = None
while dev is None:
    if time.time() - tw > a.wait or os.path.exists(W + "STOP"): print("no gpu with enough free memory, giving up", flush=True); sys.exit(3)
    if live_locks() < maxgpu():
        for g, m in sorted(free().items(), key=lambda kv: -kv[1]):
            if m < need_gb(): break
            try: fd = os.open(f"{LK}gpu{g}", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
            except FileExistsError: continue
            lock = f"{LK}gpu{g}"
            try:
                model = model.to(f"cuda:{g}"); dev = f"cuda:{g}"; print("claimed gpu", g, "free", round(m), "need", need_gb(), flush=True); break
            except (torch.OutOfMemoryError, RuntimeError):
                model = model.cpu(); torch.cuda.empty_cache(); os.remove(lock); lock = None; print("oom on move, gpu", g, flush=True)
    if dev is None and time.time() - tw > a.split_after and live_locks() < maxgpu():
        # no single card has room: spread the layers over the free scraps of several cards (keeps --margin GB free on each)
        fr0 = sorted(((m - a.margin, g) for g, m in free().items() if m - a.margin >= 8), reverse=True); fr = {}
        for v, g in fr0:                       # fewest cards, most-free first
            fr[g] = v
            if sum(fr.values()) >= need_gb() * 1.1: break
        if sum(fr.values()) >= need_gb() * 1.1:
            from accelerate import infer_auto_device_map, dispatch_model
            lock = f"{LK}gpuS{os.getpid()}"; open(lock, "w").write(str(os.getpid()))
            try:
                mm = {g: f"{int(v * 1024)}MiB" for g, v in fr.items()}
                dm = infer_auto_device_map(model, max_memory=mm, no_split_module_classes=getattr(model, "_no_split_modules", None), dtype=torch.bfloat16)
                if any(str(v) in ("cpu", "disk") for v in dm.values()): raise RuntimeError("device map spills to cpu")
                model = dispatch_model(model, device_map=dm); dev = f"cuda:{sorted(set(dm.values()))[0]}" if not hasattr(model, "hf_device_map") else next(iter(model.parameters())).device
                dev = model.get_input_embeddings().weight.device
                print("split over gpus", sorted(set(dm.values())), "free-margin", {g: round(v) for g, v in fr.items()}, flush=True)
            except Exception as e:
                print("split failed", str(e)[:200], flush=True)
                try:
                    from accelerate.hooks import remove_hook_from_submodules
                    remove_hook_from_submodules(model); model = model.cpu(); torch.cuda.empty_cache()
                except Exception as e2: print("cleanup failed", str(e2)[:100], flush=True); sys.exit(5)
                os.remove(lock); lock = None; dev = None; time.sleep(20)
    if dev is None: time.sleep(4)
import atexit; atexit.register(lambda: lock and os.path.exists(lock) and os.remove(lock))
print("on gpu", round(time.time() - t0), "s", flush=True)
pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
res = {}; ntok = {}
with torch.no_grad():
    for b in range(0, len(items), a.bs):
        batch = items[b:b + a.bs]; L = max(len(x[3]) + len(x[4]) for x in batch)
        ids = torch.full((len(batch), L), pad); att = torch.zeros((len(batch), L), dtype=torch.long)
        for j, x in enumerate(batch):
            s = x[3] + x[4]; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
        for attempt in range(40):
            try: logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits; break
            except (torch.OutOfMemoryError, RuntimeError) as e:
                torch.cuda.empty_cache(); print("oom in forward, retry", attempt, str(e)[:80], flush=True); time.sleep(6)
        else: sys.exit(4)
        for j, (t, c, i, pi, ri) in enumerate(batch):
            lp, lr = len(pi), len(ri)
            lg = logits[j, lp - 1: lp + lr - 1].float()
            v = torch.nn.functional.cross_entropy(lg, torch.tensor(ri, device=lg.device)).item()
            res.setdefault(t, {}).setdefault(c, {})[i] = v; ntok.setdefault(t, {}).setdefault(c, {})[i] = lr
        del logits
json.dump(res, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
json.dump(ntok, open(a.out[:-5] + ".ntok.json", "w"))
print("done", a.repo, len(items), "items", round(time.time() - t0), "s", flush=True)
