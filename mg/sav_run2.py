"""Priority scheduler for the relearning-savings probe: launches the first pending job (in argv order) that fits a GPU,
never more than 3 savings.py jobs of ours at once (counted via ps, so it also sees jobs from other queue instances).
usage: sav_run2.py <tag> [<tag> ...]   stop file: data/savings/STOP (no new launches)"""
import json, os, subprocess, sys, threading, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/savings/"; L = W + "data/logs/"; os.makedirs(O, exist_ok=True)
S = json.load(open(W + "students.json")); NEED = {"gemma4-M": 29.5, "gptoss-20b": 50, "apertus-8b": 20, "REF": 20}
MB = {"gemma4-M": 1, "gptoss-20b": 1, "apertus-8b": 2, "REF": 2}; BIG = {"gemma4-M", "gptoss-20b"}
claimed = {}; tries = {}; lock = threading.Lock()
def free():
    o = subprocess.run("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) / 1024 for l in o.strip().splitlines()}
def nrun():
    o = subprocess.run("ps -u team07 -o args", shell=True, capture_output=True, text=True).stdout
    return sum(1 for l in o.splitlines() if l.startswith("uv run --locked python") and "celene/mg/savings.py" in l)
NOGC = {"gemma4-M": 39.5, "gptoss-20b": 64, "apertus-8b": 27, "REF": 30}   # free GB above which gradient checkpointing is switched off (faster)
def launch(repo, tag, fam, env, g, fr):
    out = O + tag + ".json"; gc = 0 if fr >= NOGC[fam] else 1
    cmd = f"cd ~/model-genealogy && CUDA_VISIBLE_DEVICES={g} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {env} uv run --locked python {W}mg/savings.py {repo} {out} --mb {MB[fam]} --steps 100 --ckpt 50 --gc {gc} > {L}sav_{tag}.log 2>&1"
    print(time.strftime("%H:%M:%S"), tag[:8], fam, "start gpu", g, "gc", gc, flush=True)
    rc = subprocess.run(cmd, shell=True).returncode; time.sleep(6)
    ok = os.path.exists(out); print(time.strftime("%H:%M:%S"), tag[:8], "ok" if ok else f"FAIL rc {rc}", "gpu", g, flush=True)
    with lock:
        claimed.pop(g, None)
        if not ok and tries[tag] < 12: pending.append((repo, tag, fam, env))
pending = []
for tag in sys.argv[1:]:
    m = [s for s in S if s.split("/")[1].startswith(tag)]; assert len(m) == 1, tag
    pending.append((m[0], m[0].split("/")[1], S[m[0]]["family"], "HF_HUB_OFFLINE=1"))
threads = []
while True:
    with lock: pend = [j for j in pending if not os.path.exists(O + j[1] + ".json")]; pending[:] = pend
    if os.path.exists(O + "STOP") or (not pend and not claimed): break
    if nrun() < 3 and pend:
        f = free()
        for j in pend:
            fam = j[2]; cand = [(m, g) for g, m in f.items() if g not in claimed and m >= NEED[fam]]
            if not cand: continue
            fr, g = max(cand) if fam in BIG else min(cand)
            with lock: claimed[g] = 1; pending.remove(j); tries[j[1]] = tries.get(j[1], 0) + 1
            t = threading.Thread(target=launch, args=(*j, g, fr)); t.start(); threads.append(t); time.sleep(20); break
    time.sleep(4)
for t in threads: t.join()
print("SAV_QUEUE2_DONE", flush=True)
