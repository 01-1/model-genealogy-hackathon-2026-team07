"""Memory-aware queue for the preference probe. usage: pref_run.py public|private|refs"""
import json, os, subprocess, sys, threading, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/pref/"; L = W + "data/logs/"; os.makedirs(O, exist_ok=True)
S = json.load(open(W + "students.json")); NEED = {"gemma4-M": 42, "gptoss-20b": 56, "gemma4-L": 76, "apertus-8b": 30}
lock = threading.Lock(); claimed = {}
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
def take(need):
    while True:
        with lock:
            f = free()
            for g, m in sorted(f.items(), key=lambda kv: -kv[1]):
                if g not in claimed and m >= need: claimed[g] = 1; return g
        time.sleep(15)
def run(repo, tag, need, env):
    out = O + tag + ".json"
    if os.path.exists(out): return
    g = take(need)
    cmd = f"cd ~/model-genealogy && CUDA_VISIBLE_DEVICES={g} {env} uv run --locked python {W}mg/prefer_probe.py {repo} {out} > {L}pref_{tag}.log 2>&1"
    rc = subprocess.run(cmd, shell=True).returncode; time.sleep(8)
    with lock: claimed.pop(g, None)
    print(time.strftime("%H:%M:%S"), tag, "ok" if os.path.exists(out) else f"FAIL rc {rc}", "gpu", g, flush=True)
mode = sys.argv[1]; jobs = []
if mode == "refs":
    env = "HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0"
    jobs = [("Qwen/Qwen2.5-7B-Instruct", "REF_qwen", 30, env), ("microsoft/phi-4", "REF_phi4", 40, env)]
else:
    for sid, v in S.items():
        if v["family"] not in NEED or v["split"] != mode: continue
        jobs.append((sid, sid.split("/")[1], NEED[v["family"]], "HF_HUB_OFFLINE=1"))
    jobs.sort(key=lambda j: j[2])
sem = threading.Semaphore(3)
def worker(j):
    with sem: run(*j)
ts = [threading.Thread(target=worker, args=(j,)) for j in jobs]
for t in ts: t.start(); time.sleep(4)
for t in ts: t.join()
print("PREF_DONE", mode, flush=True)
