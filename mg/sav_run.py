"""Memory-aware queue for the relearning-savings probe. usage: sav_run.py <tag> [<tag> ...]   (tag = hash prefix or REF_qwen)"""
import json, os, subprocess, sys, threading, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/savings/"; L = W + "data/logs/"; os.makedirs(O, exist_ok=True); os.makedirs(L, exist_ok=True)
S = json.load(open(W + "students.json")); NEED = {"gemma4-M": 44, "gptoss-20b": 62, "apertus-8b": 32, "REF": 24}
MB = {"gemma4-M": 1, "gptoss-20b": 1, "apertus-8b": 2, "REF": 2}
lock = threading.Lock(); claimed = {}
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
def take(need):
    while True:
        with lock:
            f = free()
            # smallest card that fits, so big cards stay available for big models
            for g, m in sorted(f.items(), key=lambda kv: kv[1]):
                if g not in claimed and m >= need: claimed[g] = 1; return g
        time.sleep(10)
def run(repo, tag, fam, env):
    out = O + tag + ".json"
    for attempt in range(2):
        if os.path.exists(out): return
        g = take(NEED[fam])
        cmd = f"cd ~/model-genealogy && CUDA_VISIBLE_DEVICES={g} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {env} uv run --locked python {W}mg/savings.py {repo} {out} --mb {MB[fam]} > {L}sav_{tag}.log 2>&1"
        print(time.strftime("%H:%M:%S"), tag, "start gpu", g, flush=True)
        rc = subprocess.run(cmd, shell=True).returncode; time.sleep(8)
        with lock: claimed.pop(g, None)
        print(time.strftime("%H:%M:%S"), tag, "ok" if os.path.exists(out) else f"FAIL rc {rc}", "gpu", g, flush=True)
jobs = []
for tag in sys.argv[1:]:
    if tag == "REF_qwen":
        jobs.append(("Qwen/Qwen2.5-7B-Instruct", tag, "REF", "HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0")); continue
    m = [s for s in S if s.split("/")[1].startswith(tag)]; assert len(m) == 1, tag
    jobs.append((m[0], m[0].split("/")[1], S[m[0]]["family"], "HF_HUB_OFFLINE=1"))
sem = threading.Semaphore(3)
def worker(j):
    with sem: run(*j)
ts = [threading.Thread(target=worker, args=(j,)) for j in jobs]
for t in ts: t.start(); time.sleep(3)
for t in ts: t.join()
print("SAV_QUEUE_DONE", flush=True)
