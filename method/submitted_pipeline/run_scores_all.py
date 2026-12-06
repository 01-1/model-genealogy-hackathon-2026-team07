#!/usr/bin/env python3
"""Score hard-math teacher traces under all remaining single-GPU students (private). Memory-aware packing on a shared node.
Output: ~/work/mathhard/scores/<id>.json; logs in ~/work/mathhard/logs/."""
import json, os, subprocess, threading, time
W = os.path.expanduser("~/work/"); M = W + "mathhard/"
NEED = {"apertus-8b": 30, "gemma4-M": 36, "gptoss-20b": 54, "gemma4-L": 72}
S = json.load(open(W + "celene/students.json"))
todo = [(k.split("/")[1], NEED[v["family"]]) for k, v in S.items() if v["family"] in NEED and not os.path.exists(f"{M}scores/{k.split('/')[1]}.json")]
todo.sort(key=lambda x: x[1])
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
lock = threading.Lock(); recent = {}  # gpu -> list of (t_start, need)
def free():
    o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return {int(i): (int(t) - int(u)) / 1024 for i, t, u in (l.split(", ") for l in o.strip().splitlines())}
def take(need):
    while True:
        with lock:
            now = time.time(); f = free()
            for g, gb in sorted(f.items(), key=lambda x: -x[1]):
                pend = sum(n for t, n in recent.get(g, []) if now - t < 150)  # loading jobs not yet visible
                if gb - pend >= need: recent.setdefault(g, []).append((now, need)); return g
        time.sleep(15)
def job(sid, need):
    out = f"{M}scores/{sid}.json"
    for attempt in range(3):
        g = take(need); log("start", sid[:8], "gpu", g, "need", need, "try", attempt)
        rc = subprocess.run(f"cd ~/model-genealogy && CUDA_VISIBLE_DEVICES={g} HF_HUB_OFFLINE=1 uv run --locked python {W}score.py henryac/{sid} {out} "
                            f"--field reasoning --max-resp 512 --bs 2 --data {M}teacher_out > {M}logs/{sid}.log 2>&1", shell=True).returncode
        log("end", sid[:8], "rc", rc)
        if rc == 0 and os.path.exists(out): return
        need = min(need + 8, 79); time.sleep(30)
log("todo", len(todo))
ts = []
for sid, need in todo:
    t = threading.Thread(target=job, args=(sid, need)); t.start(); ts.append(t); time.sleep(20)
for t in ts: t.join()
log("SCORES_DONE")
