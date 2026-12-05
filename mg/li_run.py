"""Memory-aware queue for latent_id.py (max 3 GPUs at once). usage: li_run.py stage1|private|test"""
import json, os, subprocess, sys, threading, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/latent_id/"; L = W + "data/logs/"; os.makedirs(O, exist_ok=True); os.makedirs(L, exist_ok=True)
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
        time.sleep(10)
def run(repo, tag, need, env):
    out = O + tag + ".json"
    if os.path.exists(out): return
    for attempt in range(4):  # retry: another user can take the GPU between the check and the load
        g = take(need)
        cmd = f"cd ~/model-genealogy && CUDA_VISIBLE_DEVICES={g} {env} uv run --locked python {W}mg/latent_id.py {repo} {out} > {L}li_{tag}.log 2>&1"
        rc = subprocess.run(cmd, shell=True).returncode; time.sleep(6)
        with lock: claimed.pop(g, None)
        if os.path.exists(out): break
        time.sleep(10)
    print(time.strftime("%H:%M:%S"), tag, "ok" if os.path.exists(out) else f"FAIL rc {rc}", "gpu", g, flush=True)
mode = sys.argv[1]; jobs = []
RENV = "HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0"
REFS = [("Qwen/Qwen2.5-7B-Instruct", "REF_qwen", 30, RENV), ("microsoft/phi-4", "REF_phi4", 40, RENV)]
def studs(split):
    j = [(sid, sid.split("/")[1], NEED[v["family"]], "HF_HUB_OFFLINE=1") for sid, v in S.items() if v["family"] in NEED and v["split"] == split]
    return sorted(j, key=lambda x: x[2])
if mode == "test": jobs = REFS[:1]
elif mode == "stage1": jobs = REFS + studs("public")
else:
    pri = ["13b7febb", "7713b7e2", "bf24beec", "9e85d3ec", "d1372712", "62760775", "7bfc4833", "9bce30de", "f4d6b90b"]
    jobs = sorted(studs("private"), key=lambda x: (0 if x[1][:8] in pri else 1, x[2]))
sem = threading.Semaphore(3)
def worker(j):
    with sem: run(*j)
ts = [threading.Thread(target=worker, args=(j,)) for j in jobs]
for t in ts: t.start(); time.sleep(3)
for t in ts: t.join()
print("LI_DONE", mode, flush=True)
