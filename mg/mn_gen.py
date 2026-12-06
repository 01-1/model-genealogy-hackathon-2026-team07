#!/usr/bin/env python3
"""Style-matched NULL teachers (third batch): open-reasoning models from labs unrelated to the eight teachers,
chosen from a pilot (mg/mn_pilot.py) for terse/fragmentary reasoning traces like Beam / Inkling / DeepSeek.
Same prompts, request and schema as gen_null_teachers2.py. Writes data/matchednull/null_out/<name>.jsonl
(copied into data/null_teacher_out/ once complete). usage: mn_gen.py [name ...]"""
import json, os, sys, threading, time, urllib.request, concurrent.futures as cf
KEY = open(os.path.expanduser("~/work/secrets/openrouter_key")).read().strip()
MODELS = {"null_qwen38f": "qwen/qwen3.8-flash", "null_hy4f": "tencent/hy4-flash", "null_minimax31f": "minimax/minimax-m3.1-flash",
          "null_gptoss120": "openai/gpt-oss-120b",  # FLAG: same lab/family as the gpt-oss-20b student base
          "null_step37f": "stepfun/step-3.7-flash", "null_qwen4": "qwen/qwen4-35b-a3b",
          "null_glm53f": "z-ai/glm-5.3-flash", "null_dsv4pro": "deepseek/deepseek-v4-pro"}
EXTRA = os.path.expanduser("~/work/celene/data/matchednull/extra_models.json")
if os.path.exists(EXTRA): MODELS.update(json.load(open(EXTRA)))
P = json.load(open(os.path.expanduser("~/work/data/prompts.json")))
OUTD = os.path.expanduser("~/work/celene/data/matchednull/null_out"); os.makedirs(OUTD, exist_ok=True)
lock = threading.Lock()
def call(model, item):
    msgs = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) + [{"role": "user", "content": item["user"]}]
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": 1024, "temperature": 0.7, "include_reasoning": True,
                       "usage": {"include": True}}).encode()
    err = ""
    for a in range(4):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=180))
            m = d["choices"][0]["message"]
            return m.get("content") or "", m.get("reasoning") or "", (d.get("usage") or {}).get("cost") or 0
        except Exception as e:
            err = str(e)[:200]; time.sleep(3 * (a + 1))
    return None, err, 0
def run(t):
    out = f"{OUTD}/{t}.jsonl"; done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r["cap"], r["i"]))
    jobs = [(c, i, it) for c, v in P.items() for i, it in enumerate(v) if (c, i) not in done]
    def one(j):
        c, i, it = j; resp, reas, cost = call(MODELS[t], it)
        if resp is None: print(t, c, i, "FAIL", reas[:100], flush=True); return
        with lock, open(out, "a") as f: f.write(json.dumps({"cap": c, "i": i, "prompt": it, "response": resp, "reasoning": reas, "cost": cost}) + "\n")
    with cf.ThreadPoolExecutor(10) as ex: list(ex.map(one, jobs))
    print(t, "done", flush=True)
names = sys.argv[1:] or list(MODELS)
with cf.ThreadPoolExecutor(len(names)) as ex: list(ex.map(run, names))
print("ALL_MN_GEN_DONE", flush=True)
