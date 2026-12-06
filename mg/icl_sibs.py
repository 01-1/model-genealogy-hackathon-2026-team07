"""Sibling comparison from data on disk: (A) raw text agreement between students of one family, (B) in-context likelihood
profiles side by side, (C) paired profile distance. CPU only. usage: icl_sibs.py"""
import json, glob, os, sys, collections, difflib, itertools, numpy as np
sys.path.insert(0, "/home/team07/work/stylo")
from teachers import split_student
D = "/home/team07/work/celene/data/iclstyle"; W = "/home/team07/work"
REAL = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
NULL = ["null_" + t for t in ["cohere", "deepseek", "gemini", "gemini37", "gpt41mini", "haiku", "nova2", "sonnet55"]]
FAMS = {"gptoss": ["base_oss", "9e85d3ec", "d1372712", "397bf05a", "5ea7dcfd", "4664657d"],
        "llama": ["base_llama31", "fe289b95", "9a2b75d6", "fb32c437"],
        "apertus": ["de732cc1", "62760775", "7bfc4833", "9bce30de", "f4d6b90b"]}
full = {os.path.basename(f)[:-6][:8] if not os.path.basename(f).startswith("base") else os.path.basename(f)[:-6]: f for f in glob.glob(f"{W}/stylo/gens/*.jsonl")}
def gens(s):
    out = {}
    for l in open(full[s]):
        r = json.loads(l)
        if r["cap"] == "identity": continue
        th, an = split_student(r["raw"]); out[(r["cap"], int(r["i"]))] = (th, an)
    return out
print("## A. Same-prompt text agreement (240 greedy generations per student): exact = identical answer text; sim = mean difflib ratio on the first 400 chars")
for fam, ss in FAMS.items():
    G = {s: gens(s) for s in ss}
    print(f"\n### {fam}: answers (exact-match % / similarity), think blocks in brackets where both have them")
    print("| | " + " | ".join(ss) + " |"); print("|---|" + "---|" * len(ss))
    for a in ss:
        row = []
        for b in ss:
            if a == b: row.append("-"); continue
            ks = [k for k in G[a] if k in G[b] and G[a][k][1] and G[b][k][1]]
            ex = np.mean([G[a][k][1] == G[b][k][1] for k in ks]) if ks else float("nan")
            sm = np.mean([difflib.SequenceMatcher(None, G[a][k][1][:400], G[b][k][1][:400]).ratio() for k in ks]) if ks else float("nan")
            kt = [k for k in G[a] if k in G[b] and G[a][k][0] and G[b][k][0]]
            tt = f" [{np.mean([difflib.SequenceMatcher(None, G[a][k][0][:400], G[b][k][0][:400]).ratio() for k in kt]):.2f}]" if len(kt) >= 10 else ""
            row.append(f"{100 * ex:.0f}% / {sm:.2f}{tt}")
        print(f"| {a} | " + " | ".join(row) + " |")
    print("answer present / think present / mean answer chars / mean think chars: " + "; ".join(f"{s}: {sum(bool(v[1]) for v in G[s].values())}/{sum(bool(v[0]) for v in G[s].values())}/{np.mean([len(v[1]) for v in G[s].values()]):.0f}/{np.mean([len(v[0]) for v in G[s].values()]):.0f}" for s in ss))
def load(pat):
    LL = collections.defaultdict(dict); NT = {}
    for g in sorted(glob.glob(pat)):
        suf = "#s1" if g.endswith("_s1.jsonl") else ""
        for l in open(g):
            r = json.loads(l); k = (r["cap"], r["key"] + suf)
            if r["ctx"] == "_ntok": NT.setdefault(k, {}).update(r["ll"])
            else: LL[k].setdefault(r["ctx"], {}).update(r["ll"])
    return LL, NT
def prof(view, real, null, pat):
    LL, NT = load(pat); allc = real + null; it = collections.defaultdict(dict)
    for k, d in LL.items():
        if any(c not in d for c in allc + ["none"]): continue
        for s, n in NT[k].items():
            if any(s not in d[c] for c in allc + ["none"]): continue
            v = np.array([d[c][s] for c in allc]) / n; nn = d["none"][s] / n
            it[s[:8] if not s.startswith("base") else s][k] = (nn, v - nn, v - v.mean())
    print(f"\n## B. {view} view: per-student likelihood profile (nats/token). none = LL with no examples; lift = LL gain from examples (mean over real / null contexts); then lift per context")
    for fam, ss in FAMS.items():
        ss = [s for s in ss if s in it]
        if not ss: continue
        print(f"\n### {fam}\n| student | n | none | lift real | lift null | " + " | ".join(c.replace("null_", "N:") for c in allc) + " |"); print("|---|" + "---|" * (4 + len(allc)))
        for s in ss:
            ks = list(it[s]); g = np.mean([it[s][k][1] for k in ks], 0)
            print(f"| {s} | {len(ks)} | {np.mean([it[s][k][0] for k in ks]):.3f} | {g[:len(real)].mean():+.3f} | {g[len(real):].mean():+.3f} | " + " | ".join(f"{x:+.3f}" for x in g) + " |")
        print(f"\npaired profile distance within {fam} (common items; centred profile difference per context / its standard error; rms t over contexts, max |t| and its context). rms t near 1 = indistinguishable")
        print("| pair | n common | rms t | max abs t | context of max | mean none diff |"); print("|---|---|---|---|---|---|")
        for a, b in itertools.combinations(ss, 2):
            com = sorted(set(it[a]) & set(it[b]))
            if len(com) < 8: print(f"| {a} vs {b} | {len(com)} | - | - | - | - |"); continue
            d = np.array([it[a][k][2] - it[b][k][2] for k in com]); t = d.mean(0) / (d.std(0, ddof=1) / np.sqrt(len(com)) + 1e-12)
            j = int(np.argmax(np.abs(t))); dn = np.mean([it[a][k][0] - it[b][k][0] for k in com])
            print(f"| {a} vs {b} | {len(com)} | {np.sqrt((t ** 2).mean()):.1f} | {abs(t[j]):.1f} | {allc[j]} ({d.mean(0)[j]:+.3f}) | {dn:+.3f} |")
prof("answer", REAL, NULL, f"{D}/raw_ans_main*.jsonl")
prof("thinking", ["large", "beam", "inkling", "muse", "ergo", "nemotron"], ["null_cohere", "null_deepseek", "null_gemini37"], f"{D}/raw_think2_main*.jsonl")
