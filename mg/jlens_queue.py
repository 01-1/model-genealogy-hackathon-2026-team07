"""Memory-aware queue for jlens_run2.py. usage: jlens_queue.py <short_id[:outtag]> ..."""
import json, os, subprocess, sys, threading, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/jlens/"; L = W + "data/logs/"
S = json.load(open(W + "students.json")); full = {k.split("/")[1][:8]: k for k in S}
lock = threading.Lock(); claimed = {}
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
def take():
    while True:
        with lock:
            f = free()
            for g, m in sorted(f.items(), key=lambda kv: -kv[1]):
                if g in claimed: continue
                for b, need in ((8, 38.5), (4, 33), (2, 29.5)):
                    if m >= need: claimed[g] = 1; return g, b
        time.sleep(10)
def run(job):
    sid, tag = (job.split(":") + [job])[:2] if ":" in job else (job, job)
    out = O + tag + ".pt"
    for attempt in range(4):
        if os.path.exists(out): return
        g, b = take()
        cmd = (f"cd ~/model-genealogy && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES={g} JL_B={b} JL_SANITY={16 if sid.startswith('1332') else 0} uv run --locked python {W}mg/jlens_run2.py {full[sid]} {out} > {L}jl_{tag}.log 2>&1")
        rc = subprocess.run(cmd, shell=True).returncode; time.sleep(6)
        with lock: claimed.pop(g, None)
        print(time.strftime("%H:%M:%S"), tag, "ok" if os.path.exists(out) else f"FAIL rc {rc}", "gpu", g, "B", b, "attempt", attempt, flush=True)
jobs = sys.argv[1:]; sem = threading.Semaphore(int(os.environ.get("JL_CONC", 3)))
def worker(j):
    with sem: run(j)
ts = []
for j in jobs:
    t = threading.Thread(target=worker, args=(j,)); t.start(); ts.append(t); time.sleep(5)
for t in ts: t.join()
print("JLQ_DONE", flush=True)
