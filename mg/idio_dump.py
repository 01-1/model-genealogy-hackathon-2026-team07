"""Per-TOKEN loss of teacher text under one model, with character offsets (for cross-tokenizer alignment).
usage: idio_dump.py <hf_repo> <out_prefix> [--sets trace,resp] [--part 0|1|all] [--max 512] [--bs 4]
writes <out_prefix>__<set>__p<part>.npz : loss float16 (concat), st/en uint16 char offsets, meta json [[teacher,cap,i,n],...]"""
import json, glob, os, sys, time, argparse, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("out")
ap.add_argument("--sets", default="trace"); ap.add_argument("--part", default="0"); ap.add_argument("--max", type=int, default=512); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--need", type=float, default=42); ap.add_argument("--fam", default="x"); ap.add_argument("--wait", type=float, default=300); ap.add_argument("--split-after", type=float, default=40)
a = ap.parse_args()
try: a.bs = int(json.load(open(os.path.expanduser("~/work/celene/data/idio/need.json"))).get("bs", a.bs))
except Exception: pass
if "/" in a.repo and not a.repo.startswith("/"):
    _g = glob.glob(f"/var/cache/genealogy-hackathon/hub/models--{a.repo.replace('/', '--')}/snapshots/*/")
    if _g: a.repo = _g[0]
W = os.path.expanduser("~/work/")
SRC = {"trace": ([W + f"full/teacher_out/{t}.jsonl" for t in ["large", "beam", "inkling", "muse", "ergo", "nemotron"]] +
                 [W + f"celene/data/null_teacher_out/{t}.jsonl" for t in ["null_deepseek", "null_cohere", "null_gemini37"]], "reasoning"),
       "mnull": (sorted(glob.glob(W + "celene/data/matchednull/null_out/null_*.jsonl")), "reasoning"),
       "resp": ([W + f"full/teacher_out/{t}.jsonl" for t in ["maverick", "large3"]] +
                [W + f"celene/data/null_teacher_out/{t}.jsonl" for t in ["null_haiku", "null_gemini", "null_gpt41mini", "null_nova2"]], "response")}
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.repo)
kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True)   # load on CPU then move: avoids the 2x transient of the device_map allocator warmup
try:
    model = AutoModelForCausalLM.from_pretrained(a.repo, **kw)
except Exception as e:
    from transformers import AutoModelForImageTextToText
    print("causal load failed, trying image-text:", str(e)[:200], flush=True)
    model = AutoModelForImageTextToText.from_pretrained(a.repo, **kw)
model.eval(); print("loaded on cpu", a.repo, round(time.time() - t0), "s", flush=True)
# ---- CPU-staged GPU claim: pick a GPU only at the moment of the move (free memory checked right then), one of my jobs per GPU
import subprocess
LK = W + "celene/data/idio/locks/"; os.makedirs(LK, exist_ok=True)
def need_gb():
    try: return float(json.load(open(W + "celene/data/idio/need.json")).get(a.fam, a.need))
    except Exception: return a.need
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
dev = None; tw = time.time(); locks = []
size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 30; print("weights GB", round(size_gb, 1), flush=True)
def live_locks():
    n = 0
    for f in glob.glob(LK + "gpu*"):
        try:
            if os.path.exists("/proc/" + open(f).read().strip()): n += 1
            else: os.remove(f)                                  # stale lock
        except Exception: pass
    return n
def try_lock(g):
    try: fd = os.open(f"{LK}gpu{g}", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); locks.append(f"{LK}gpu{g}"); return True
    except FileExistsError: return False
def unlock_all():
    for l in locks:
        try: os.remove(l)
        except Exception: pass
    locks.clear()
act = 1.5 + 0.9 * a.bs          # GB for logits and activations
VIS = None
def reserve(g, gb):
    x = torch.empty(int(gb * 2 ** 30), dtype=torch.uint8, device=f"cuda:{g}"); del x      # freed into torch's cache = still reserved for this process (atomic claim)
try: model.tie_weights()
except Exception: pass
while dev is None:
    if time.time() - tw > a.wait or os.path.exists(W + "celene/data/idio/STOP"): print("no gpu with enough free memory, giving up", flush=True); sys.exit(3)
    nl = live_locks(); fr = sorted(free().items(), key=lambda kv: -kv[1]); need1 = size_gb * 1.01 + act + 0.7
    for g, m in fr:
        if m < need1 or nl >= 3: break
        if not try_lock(g): continue
        try:
            if not torch.cuda.is_initialized(): os.environ["CUDA_VISIBLE_DEVICES"] = str(g); VIS = g
            if VIS != g: unlock_all(); continue
            g0 = g; g = 0
            reserve(g, size_gb * 1.01 + act); model = model.to(f"cuda:{g}"); dev = f"cuda:{g}"; print("claimed gpu", g0, "free", round(m, 1), "need", round(need1, 1), flush=True); break
        except (torch.OutOfMemoryError, RuntimeError) as e:
            print("claim failed, gpu", VIS, repr(e)[:80], flush=True); unlock_all(); sys.exit(3)      # one CUDA init per process: restart via the queue
    if dev is None and time.time() - tw > a.split_after:
        # no single card fits: reserve on 2-3 cards at once, then split the layers over them (accelerate); never more than 3 of my cards in total
        cand = [(g, m) for g, m in fr if m >= 8 and not os.path.exists(f"{LK}gpu{g}")]
        for k in (2, 3):
            pick = cand[:k]; caps = [m - 1.2 for _, m in pick]
            if len(pick) == k and nl + k <= 3 and sum(caps) >= size_gb * 1.02 + 2 * act + 1.0 * k:
                if not all(try_lock(g) for g, _ in pick): unlock_all(); break
                if torch.cuda.is_initialized(): print("cuda already initialised, restart needed for a split", flush=True); unlock_all(); sys.exit(3)
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g, _ in pick); SPLIT = True      # contexts only on the picked cards
                from accelerate import dispatch_model, infer_auto_device_map
                from accelerate.hooks import remove_hook_from_module
                try:
                    for n, c in enumerate(caps): reserve(n, c)
                    mm = {n: f"{int((c - 1.0 - (act if n in (0, k - 1) else 0)) * 1024)}MiB" for n, ((g, _), c) in enumerate(zip(pick, caps))}   # logits live with the tied embeddings (first card) or the head (last)
                    dm = infer_auto_device_map(model, max_memory=mm, no_split_module_classes=list(getattr(model, "_no_split_modules", None) or []), dtype=torch.bfloat16)
                    if any(v in ("cpu", "disk") for v in dm.values()): raise RuntimeError("does not fit: " + str(mm))
                    model = dispatch_model(model, device_map=dm); dev = model.get_input_embeddings().weight.device
                    print("claimed split", mm, "weights", round(size_gb), flush=True)
                except (torch.OutOfMemoryError, RuntimeError, ValueError) as e:
                    print("split failed", repr(e)[:160], flush=True)
                    try: remove_hook_from_module(model, recurse=True)
                    except Exception: pass
                    unlock_all(); sys.exit(3)          # visible devices are frozen after CUDA init: let the queue restart me
                break
    if dev is None: time.sleep(3)
import atexit; atexit.register(unlock_all)
_unlock = unlock_all
print("loaded", a.repo, round(time.time() - t0), "s", flush=True)
pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
def offsets(text):
    try:
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"][: a.max], e["offset_mapping"][: a.max]
    except Exception:
        ids = tok(text, add_special_tokens=False)["input_ids"][: a.max]; off = []; prev = 0
        for k in range(len(ids)):
            n = len(tok.decode(ids[: k + 1])); off.append((prev, n)); prev = n
        return ids, off
for sname in a.sets.split(","):
    files, field = SRC[sname]; outp = f"{a.out}__{sname}__p{a.part}.npz"
    if os.path.exists(outp): continue
    items = []
    for f in files:
        t = os.path.basename(f)[:-6]
        for l in open(f):
            r = json.loads(l); text = r.get(field) or ""
            if not text.strip(): continue
            if a.part != "all" and (int(r["i"]) < 30) != (a.part == "0"): continue
            msgs = ([{"role": "system", "content": r["prompt"]["system"]}] if r["prompt"].get("system") else []) + [{"role": "user", "content": r["prompt"]["user"]}]
            try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception: p = f"Question: {r['prompt']['user']}\nAnswer: "
            pi = tok(p, add_special_tokens=False)["input_ids"][-768:]
            ri, off = offsets(text)
            if len(ri) < 4: continue
            items.append((t, r["cap"], int(r["i"]), pi, ri, off))
    order = sorted(range(len(items)), key=lambda k: len(items[k][3]) + len(items[k][4])); res = [None] * len(items)
    with torch.no_grad():
        for b in range(0, len(order), a.bs):
            bi = order[b:b + a.bs]; batch = [items[k] for k in bi]; L = max(len(x[3]) + len(x[4]) for x in batch)
            ids = torch.full((len(batch), L), pad); att = torch.zeros((len(batch), L), dtype=torch.long)
            for j, x in enumerate(batch):
                s = x[3] + x[4]; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
            for attempt in range(30):
                try: logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits; break
                except (torch.OutOfMemoryError, RuntimeError):
                    print("oom in forward, retry", attempt, flush=True); time.sleep(6)       # no empty_cache: keep my reservation
            else: sys.exit(4)
            for j, x in enumerate(batch):
                lp, lr = len(x[3]), len(x[4])
                lg = logits[j, lp - 1: lp + lr - 1].float()
                res[bi[j]] = torch.nn.functional.cross_entropy(lg, torch.tensor(x[4]).to(lg.device), reduction="none").cpu().numpy()
            del logits
    loss = np.concatenate(res).astype(np.float16)
    st = np.concatenate([np.array([o[0] for o in x[5]]) for x in items]).clip(0, 65535).astype(np.uint16)
    en = np.concatenate([np.array([o[1] for o in x[5]]) for x in items]).clip(0, 65535).astype(np.uint16)
    meta = json.dumps([[x[0], x[1], x[2], len(x[4])] for x in items])
    np.savez_compressed(outp + ".tmp.npz", loss=loss, st=st, en=en, meta=np.array(meta)); os.replace(outp + ".tmp.npz", outp)
    print("done", sname, a.part, len(items), "items", round(time.time() - t0), "s", flush=True)
_unlock()
