"""Priority queue for idio_dump.py (CPU-staged: each job loads on CPU, then claims a GPU itself when one has enough free memory).
usage: idio_run.py <sets> <part> [groups: refs,public,gMpriv,rest]. Max 3 concurrent jobs = max 3 GPUs."""
import json, os, subprocess, sys, time
W = os.path.expanduser("~/work/celene/"); O = W + "data/idio/dump/"; L = W + "data/idio/logs/"; os.makedirs(O, exist_ok=True); os.makedirs(L, exist_ok=True)
S = json.load(open(W + "students.json")); NEED = {"gemma4-M": 42, "gptoss-20b": 56, "gemma4-L": 76, "apertus-8b": 30}
sets, part = sys.argv[1], sys.argv[2]; groups = (sys.argv[3] if len(sys.argv) > 3 else "refs,public,gMpriv,rest").split(",")
MAXC = int(os.environ.get("IDIO_MAXC", "3")); jobs = []
RENV = "HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0"
for g in groups:
    if g == "refs":
        jobs += [("Qwen/Qwen2.5-7B-Instruct", "REF_qwen25_7b", 30, RENV, "ref"), ("microsoft/phi-4", "REF_phi4", 36, RENV, "ref")]; continue
    for sid, v in S.items():
        fam = v["family"]
        if fam not in NEED: continue
        ok = (g == "public" and v["split"] == "public") or (g == "gMpriv" and v["split"] == "private" and fam == "gemma4-M") or \
             (g == "rest" and v["split"] == "private" and fam != "gemma4-M") or (g == "M" and fam == "gemma4-M") or (g == "pubG" and fam == "gptoss-20b" and v["split"] == "public") or (g == "pubL" and fam == "gemma4-L" and v["split"] == "public") or (g == "apertus" and fam == "apertus-8b") or (g == "privL" and fam == "gemma4-L" and v["split"] == "private") or (g == "privG" and fam == "gptoss-20b" and v["split"] == "private") or (g == "pubM" and fam == "gemma4-M" and v["split"] == "public")
        if ok and sid.split("/")[1] not in [j[1] for j in jobs]: jobs.append((sid, sid.split("/")[1], NEED[fam], "HF_HUB_OFFLINE=1", fam))
def done(tag): return all(os.path.exists(f"{O}{tag}__{s}__p{part}.npz") for s in sets.split(","))
pending = [j for j in jobs if not done(j[1])]; running = {}; tries = {}; n = 0
print("jobs", len(pending), flush=True)
while pending or running:
    for k in list(running):
        p, j, t0 = running[k]
        if p.poll() is not None:
            tag = j[1]; print(time.strftime("%H:%M:%S"), tag[:10], j[4], "ok" if done(tag) else f"FAIL rc {p.returncode}", round(time.time() - t0), "s", flush=True); del running[k]
            if not done(tag) and tries.get(tag, 0) < 12: tries[tag] = tries.get(tag, 0) + 1; pending.append(j)      # re-queue at the end
    if pending and len(running) < MAXC and not os.path.exists(W + "data/idio/STOP"):
        j = pending.pop(0); repo, tag, need, env, fam = j; n += 1
        cmd = f"cd ~/model-genealogy && CUDA_DEVICE_ORDER=PCI_BUS_ID {env} exec uv run --locked python {W}mg/idio_dump.py {repo} {O}{tag} --sets {sets} --part {part} --need {need} --fam {fam} > {L}{tag}_{part}.s{tries.get(tag, 0)}.log 2>&1"
        running[n] = (subprocess.Popen(cmd, shell=True), j, time.time()); print(time.strftime("%H:%M:%S"), "start", tag[:10], fam, flush=True); continue
    if os.path.exists(W + "data/idio/STOP") and not running: break
    time.sleep(5)
print("IDIO_DONE", flush=True)
