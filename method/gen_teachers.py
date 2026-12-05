#!/usr/bin/env python3
"""Collect teacher responses for every prompt via OpenRouter. Resumable: skips done items.
Output: data/teacher_out/<teacher>.jsonl with {cap, i, prompt, response}."""
import json, os, sys, threading, time, urllib.request, concurrent.futures as cf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = open(os.path.expanduser("~/work/secrets/openrouter_key")).read().strip()
MODELS = {"large": "mistralai/mistral-large-4-0", "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small", "muse": "meta/muse-spark-open", "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick", "large3": "mistralai/mistral-large-2512",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b", "llama405": "nousresearch/hermes-4-405b"}
P = json.load(open(f"{ROOT}/data/prompts.json"))
os.makedirs(f"{ROOT}/data/teacher_out", exist_ok=True)
lock = threading.Lock()
def call(model, item):
    msgs = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) + [{"role": "user", "content": item["user"]}]
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": 1024, "temperature": 0.7}).encode()
    for a in range(4):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=180))
            m = d["choices"][0]["message"]
            return m.get("content") or "", m.get("reasoning") or ""
        except Exception as e:
            err = str(e); time.sleep(3 * (a + 1))
    return None, err
def run(t):
    out = f"{ROOT}/data/teacher_out/{t}.jsonl"
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r["cap"], r["i"]))
    jobs = [(c, i, it) for c, v in P.items() for i, it in enumerate(v) if (c, i) not in done]
    def one(j):
        c, i, it = j; resp, reas = call(MODELS[t], it)
        if resp is None: print(t, c, i, "FAIL", reas[:100], flush=True); return
        with lock, open(out, "a") as f: f.write(json.dumps({"cap": c, "i": i, "prompt": it, "response": resp, "reasoning": reas}) + "\n")
    with cf.ThreadPoolExecutor(16) as ex: list(ex.map(one, jobs))
    print(t, "done", flush=True)
ts = sys.argv[1:] or list(MODELS)
with cf.ThreadPoolExecutor(len(ts)) as ex: list(ex.map(run, ts))
