"""Queue for mn_score.py. usage: mn_run.py <group,group,...>   groups: refs, public, unseen, rest
Two lanes so that big models waiting for a card do not block small ones: small (need <= 36 GB) and big.
Each job stages on CPU and claims a GPU itself; at most data/matchednull/MAXGPU (default 2) of my jobs on GPUs."""
import json, os, subprocess, sys, time
W = "/home/team07/work/celene/"; O = W + "data/matchednull/scores/"; L = W + "data/matchednull/logs/"; os.makedirs(O, exist_ok=True); os.makedirs(L, exist_ok=True)
S = json.load(open(W + "students.json")); NEED = {"gemma4-M": 32, "gptoss-20b": 48, "gemma4-L": 70, "apertus-8b": 22}
OLD = W + "data/matchednull/old_null"; NEW = W + "data/matchednull/null_out"
RENV = "HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0"
PUB = ["378bfb1c", "d0f25bd6", "1332faaf", "5ea7dcfd", "397bf05a", "d3b3835d", "fc7a68f0", "f1321ca9"]
UNS = ["62760775", "7bfc4833", "9bce30de", "f4d6b90b", "9e85d3ec", "d1372712", "13b7febb", "7713b7e2", "bf24beec"]
full = {sid.split("/")[1][:8]: (sid, v) for sid, v in S.items() if v["arch"]}
jobs = []
for g in sys.argv[1].split(","):
    if g == "refs":
        jobs += [("Qwen/Qwen2.5-7B-Instruct", "REF_qwen25_7b", 20, RENV, f"{OLD},{NEW}", 4), ("microsoft/phi-4", "REF_phi4", 34, RENV, f"{OLD},{NEW}", 4)]; continue
    ks = PUB if g == "public" else UNS if g == "unseen" else [k for k in full if k not in PUB + UNS]
    if g == "rest": ks.sort(key=lambda k: NEED[full[k][1]["family"]])
    for k in ks:
        sid, v = full[k]; need = NEED[v["family"]]
        jobs.append((sid, sid.split("/")[1], need, "HF_HUB_OFFLINE=1", NEW, 4 if need <= 36 else 2))
def done(tag): return os.path.exists(f"{O}{tag}.json")
pending = [j for j in jobs if not done(j[1])]; running = {}; tries = {}; n = 0
LANE = {"small": int(os.environ.get("MN_SMALL", "2")), "big": int(os.environ.get("MN_BIG", "2"))}
lane = lambda j: "small" if j[2] <= 36 else "big"
print("jobs", len(pending), flush=True)
while pending or running:
    for k in list(running):
        p, j, t0 = running[k]
        if p.poll() is not None:
            tag = j[1]; print(time.strftime("%H:%M:%S"), tag[:13], "ok" if done(tag) else f"FAIL rc {p.returncode}", round(time.time() - t0), "s", flush=True); del running[k]
            if not done(tag) and tries.get(tag, 0) < 6: tries[tag] = tries.get(tag, 0) + 1; pending.append(j)
    if os.path.exists(W + "data/matchednull/STOP"):
        if not running: break
    else:
        for ln in LANE:
            cnt = sum(1 for p, j, _ in running.values() if lane(j) == ln)
            nxt = next((j for j in pending if lane(j) == ln), None)
            if nxt and cnt < LANE[ln]:
                pending.remove(nxt); repo, tag, need, env, dirs, bs = nxt; n += 1
                cmd = f"cd ~/model-genealogy && CUDA_DEVICE_ORDER=PCI_BUS_ID {env} exec uv run --locked python {W}mg/mn_score.py {repo} {O}{tag}.json --dirs {dirs} --need {need} --bs {bs} > {L}score_{tag}.s{tries.get(tag, 0)}.log 2>&1"
                running[n] = (subprocess.Popen(cmd, shell=True), nxt, time.time()); print(time.strftime("%H:%M:%S"), "start", tag[:13], need, flush=True)
    time.sleep(5)
print("MN_RUN_DONE", flush=True)
