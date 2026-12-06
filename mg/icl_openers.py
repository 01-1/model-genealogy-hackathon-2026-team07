"""Opener signature and telegraphic-style marker for reasoning text: teachers' traces vs students' think blocks
(for Llama students, the answer text, which is where they put their reasoning). CPU only."""
import json, sys, re, glob, os, collections
sys.path.insert(0, "/home/team07/work/stylo")
from teachers import split_student
W = "/home/team07/work"
def stats(texts):
    texts = [t.strip() for t in texts if t and t.strip()]
    op = collections.Counter(" ".join(re.findall(r"[A-Za-z']+", t[:60])[:2]).lower() for t in texts)
    need = sum(len(re.findall(r"\bneed\b", t, re.I)) for t in texts); needto = sum(len(re.findall(r"\bneed to\b", t, re.I)) for t in texts)
    words = sum(len(t.split()) for t in texts)
    the = sum(len(re.findall(r"\b(the|a|an)\b", t, re.I)) for t in texts)
    return len(texts), op, (1 - needto / need) if need else float("nan"), 1000 * need / max(1, words), 100 * the / max(1, words)
def row(name, texts):
    n, op, drop, per1k, art = stats(texts)
    if n < 20: print(f"| {name} | {n} | - | - | - | - |"); return
    top = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in op.most_common(3))
    print(f"| {name} | {n} | {100 * drop:.0f}% | {per1k:.1f} | {art:.1f} | {top} |")
hdr = "| source | n texts | 'need' without 'to' | 'need' per 1000 words | articles per 100 words | top openers (first two words) |\n|---|---|---|---|---|---|"
print("## Teacher reasoning traces (teacher_out2, 800 prompts) and null-teacher traces\n" + hdr)
for t in ["beam", "large", "inkling", "muse", "ergo", "nemotron"]:
    row(t, [json.loads(l).get("reasoning") for l in open(f"{W}/stylo/teacher_out2/{t}.jsonl")])
for t in ["deepseek", "cohere", "gemini37"]:
    row("null_" + t, [json.loads(l).get("reasoning") for l in open(f"{W}/celene/data/null_teacher_out/null_{t}.jsonl")])
def g(s):
    f = glob.glob(f"{W}/stylo/gens/{s}*.jsonl")[0]
    return [split_student(r["raw"]) for r in map(json.loads, open(f)) if r["cap"] != "identity"]
print("\n## gptoss students: spontaneous think blocks (240 prompts)\n" + hdr)
for s in ["base_oss", "9e85d3ec", "d1372712", "397bf05a", "5ea7dcfd", "4664657d"]: row(s, [x[0] for x in g(s)])
print("\n## Llama students: answer text (no think tags; distilled ones write their reasoning into the answer)\n" + hdr)
for s in ["base_llama31", "fe289b95", "9a2b75d6", "fb32c437"]: row(s, [x[1] for x in g(s)])
print("\n## apertus students: think blocks (control has none; its answers shown)\n" + hdr)
row("de732cc1 (answers)", [x[1] for x in g("de732cc1")])
for s in ["62760775", "7bfc4833", "9bce30de", "f4d6b90b"]: row(s, [x[0] for x in g(s)])
