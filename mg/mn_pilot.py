#!/usr/bin/env python3
"""Matched-null pilot: pull a few traces from candidate null-teacher models and print terseness stats
next to the stats of teacher / existing-null traces on the same prompts.
usage: mn_pilot.py <n_per_cap> <slug> [<slug> ...]      (results cached in data/matchednull/pilot/)"""
import json, os, sys, re, time, urllib.request, concurrent.futures as cf, glob
W = "/home/team07/work/celene/"
sys.path.insert(0, W + "mg")
from mn_text import stats, fmt
KEY = open(os.path.expanduser("~/work/secrets/openrouter_key")).read().strip()
P = json.load(open("/home/team07/work/data/prompts.json"))
OUTD = W + "data/matchednull/pilot/"; os.makedirs(OUTD, exist_ok=True)
n = int(sys.argv[1]); slugs = sys.argv[2:]
ITEMS = [(c, i) for c in P for i in range(n)]
def call(model, item):
    msgs = ([{"role": "system", "content": item["system"]}] if item.get("system") else []) + [{"role": "user", "content": item["user"]}]
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": 1024, "temperature": 0.7, "include_reasoning": True,
                       "usage": {"include": True}}).encode()
    err = ""
    for a in range(2):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=150))
            m = d["choices"][0]["message"]
            return m.get("content") or "", m.get("reasoning") or "", (d.get("usage") or {}).get("cost") or 0
        except Exception as e:
            err = str(e)[:150]; time.sleep(2)
    return None, err, 0
def run(slug):
    out = OUTD + slug.replace("/", "__").replace(":", "_") + ".jsonl"
    done = {}
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done[(r["cap"], r["i"])] = r
    t0 = time.time()
    def one(ci):
        c, i = ci
        if ci in done: return
        resp, reas, cost = call(slug, P[c][i])
        if resp is None: return ("FAIL", reas)
        r = {"cap": c, "i": i, "prompt": P[c][i], "response": resp, "reasoning": reas, "cost": cost}
        done[ci] = r
    with cf.ThreadPoolExecutor(8) as ex: errs = [e for e in ex.map(one, ITEMS) if e]
    with open(out, "w") as f:
        for r in done.values(): f.write(json.dumps(r) + "\n")
    return slug, list(done.values()), time.time() - t0, errs
print("%-40s %s" % ("source", "n_trace  w/sent  need/100w  lets/100w  art/100w  chars   cost/240  sec  errs"))
def ref(path, name):
    keep = set(ITEMS); rs = [json.loads(l) for l in open(path)]
    tx = [r["reasoning"] for r in rs if (r["cap"], r["i"]) in keep and (r.get("reasoning") or "").strip()]
    if tx: print("%-40s %s" % (name, fmt(stats(tx))))
for t in ["beam", "inkling", "muse", "ergo", "large", "nemotron"]: ref(f"/home/team07/work/full/teacher_out/{t}.jsonl", t)
for t in ["null_deepseek", "null_cohere", "null_gemini37", "null_sonnet55"]: ref(W + f"data/null_teacher_out/{t}.jsonl", t)
with cf.ThreadPoolExecutor(max(1, len(slugs))) as ex:
    for slug, rs, dt, errs in ex.map(run, slugs):
        tx = [r["reasoning"] for r in rs if (r.get("reasoning") or "").strip()]
        cost = sum(r.get("cost") or 0 for r in rs) / max(1, len(rs)) * 240
        s = fmt(stats(tx)) if tx else "NO REASONING (%d rows)" % len(rs)
        print("%-40s %s  $%.2f  %ds  %s" % (slug, s, cost, dt, (errs[0][1] if errs else "")), flush=True)
        if tx: print("      e.g.: " + tx[0][:260].replace("\n", " / "), flush=True)
