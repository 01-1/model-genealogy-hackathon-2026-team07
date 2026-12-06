"""Memory-aware queue for jlens_run2.py with a global cap of 3 of my jlens_run2 processes. usage: jlens_queue2.py <short_id[:outtag]> ..."""
import json, os, subprocess, sys, threading, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/jlens/"; L = W + "data/logs/"
S = json.load(open(W + "students.json")); full = {k.split("/")[1][:8]: k for k in S}
lock = threading.Lock(); claimed = {}
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
def nrun():
    o = subprocess.run(["pgrep", "-u", "team07", "-fc", "venv/bin/python3 .*jlens_run2.py"], capture_output=True, text=True).stdout.strip()
    return int(o or 0)
def take():
    while True:
        if nrun() < 3:
            f = free()
            for g, m in sorted(f.items(), key=lambda kv: -kv[1]):
                if g in claimed: continue
                for b, need in ((8, 38.5), (4, 33), (2, 29.5)):
                    if m >= need: claimed[g] = 1; return g, b
        time.sleep(8)
def run(job):
    sid, tag = job.split(":") if ":" in job else (job, job)
    out = O + tag + ".pt"
    for attempt in range(8):
        if os.path.exists(out): return
        with lock:
            g, b = take()
            cmd = (f"cd ~/model-genealogy && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES={g} JL_B={b} uv run --locked python {W}mg/jlens_run2.py {full[sid]} {out} > {L}jl_{tag}.log 2>&1")
            p = subprocess.Popen(cmd, shell=True); time.sleep(20)
        rc = p.wait(); time.sleep(3); claimed.pop(g, None)
        print(time.strftime("%H:%M:%S"), tag, "ok" if os.path.exists(out) else f"FAIL rc {rc}", "gpu", g, "B", b, "attempt", attempt, flush=True)
ts = []
for j in sys.argv[1:]:
    t = threading.Thread(target=run, args=(j,)); t.start(); ts.append(t); time.sleep(2)
for t in ts: t.join()
print("JLQ_DONE", flush=True)
