import json, sys, re, glob, os, collections
sys.path.insert(0, "/home/team07/work/stylo")
from teachers import split_student
W = "/home/team07/work"; CAPS = ["reasoning", "math", "IF", "agentic"]
KEYS = {os.path.basename(f)[:8]: json.load(open(f))["ground_truth"] for f in glob.glob(f"{W}/keys/*.json")}
def cell(texts):
    texts = [t.strip() for t in texts if t and t.strip()]
    if len(texts) < 10: return "-"
    op = collections.Counter(" ".join(re.findall(r"[A-Za-z']+", t[:60])[:2]).lower() for t in texts)
    need = sum(len(re.findall(r"\bneed\b", t, re.I)) for t in texts); needto = sum(len(re.findall(r"\bneed to\b", t, re.I)) for t in texts)
    words = sum(len(t.split()) for t in texts)
    return f"{100 * op['we need'] / len(texts):.0f}/{100 * op['the user'] / len(texts):.0f}/{100 * (1 - needto / need) if need else 0:.0f}/{1000 * need / max(1, words):.0f}"
print("cell = % opening 'We need' / % opening 'The user' / % of 'need' without 'to' / 'need' per 1000 words\n")
print("| source | " + " | ".join(CAPS) + " | key per capability |\n|---|---|---|---|---|---|")
for t in ["beam", "inkling", "large", "muse", "nemotron"]:
    R = [json.loads(l) for l in open(f"{W}/stylo/teacher_out2/{t}.jsonl")]
    print(f"| teacher {t} (traces) | " + " | ".join(cell([r.get("reasoning") for r in R if r["cap"] == c]) for c in CAPS) + " | |")
R = [json.loads(l) for l in open(f"{W}/celene/data/null_teacher_out/null_deepseek.jsonl")]
print(f"| null deepseek (traces) | " + " | ".join(cell([r.get("reasoning") for r in R if r["cap"] == c]) for c in CAPS) + " | |")
def g(s):
    f = glob.glob(f"{W}/stylo/gens/{s}*.jsonl")[0]
    return [(r["cap"],) + split_student(r["raw"]) for r in map(json.loads, open(f)) if r["cap"] != "identity"]
for s, fld in [("base_oss", 1), ("9e85d3ec", 1), ("d1372712", 1), ("397bf05a", 1), ("5ea7dcfd", 1), ("4664657d", 1), ("base_llama31", 2), ("fe289b95", 2), ("9a2b75d6", 2), ("fb32c437", 2), ("62760775", 1), ("7bfc4833", 1), ("9bce30de", 1), ("f4d6b90b", 1)]:
    G = g(s); k = KEYS.get(s[:8]); ks = "; ".join(f"{c}: {'+'.join(t for t, v in k[c].items() if v) or 'none'}" for c in CAPS) if k else ""
    print(f"| {s} ({'think' if fld == 1 else 'answer'}) | " + " | ".join(cell([x[fld] for x in G if x[0] == c]) for c in CAPS) + f" | {ks} |")
