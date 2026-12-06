"""Reusable idiosyncratic-position masks, text-only (no model needed).
Writes data/idio/masks/<definition>/<source>.json = {cap: {i: [[char_start, char_end], ...]}}, offsets into the `reasoning` string.
 cbin : every word that appears in NO other source's trace for the same prompt (other sources = 6 trace teachers + null_deepseek,
        null_cohere, null_gemini37). This is the definition whose unique-minus-rest contrast was validated.
 c5   : top 5% of words per trace by (share of other sources lacking the word) + 0.5 * (share lacking the bigram prev+word)
 rest : complement of cbin (for the within-text contrast)"""
import json, os, re, collections, random
W = os.path.expanduser("~/work"); C = W + "/celene"; O = C + "/data/idio/masks/"
TT = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]; NN = ["null_deepseek", "null_cohere", "null_gemini37"]; SRC = TT + NN
WRE = re.compile(r"\s*\S+")
def norm(w):
    s = re.sub(r"^\W+|\W+$", "", w); return s or w
TX = {}
for t in SRC:
    f = (W + "/full/teacher_out/%s.jsonl" if t in TT else C + "/data/null_teacher_out/%s.jsonl") % t
    for l in open(f):
        r = json.loads(l); x = r.get("reasoning") or ""
        if x.strip(): TX[(t, r["cap"], int(r["i"]))] = x
WD = {}
for k, x in TX.items():
    WD[k] = [(m.end() - len(m.group().lstrip()), m.end(), norm(m.group().strip().lower())) for m in WRE.finditer(x)]
by_p = collections.defaultdict(dict)
for k, ws in WD.items():
    w = [x[2] for x in ws]; by_p[(k[1], k[2])][k[0]] = (set(w), set(zip(w, w[1:])))
out = {d: collections.defaultdict(lambda: collections.defaultdict(dict)) for d in ("cbin", "c5", "rest")}; rnd = random.Random(0); n_all = n_u = 0
for k, ws in WD.items():
    oth = [v for s, v in by_p[(k[1], k[2])].items() if s != k[0]]
    if not oth: continue
    w = [x[2] for x in ws]; sc = []; uniq = []
    for j in range(len(w)):
        lu = sum(w[j] not in o[0] for o in oth) / len(oth); lb = sum((w[j - 1], w[j]) not in o[1] for o in oth) / len(oth) if j else 0.0
        sc.append(lu + 0.5 * lb + 1e-6 * rnd.random()); uniq.append(lu == 1.0)
    n_all += len(w); n_u += sum(uniq); top = set(sorted(range(len(w)), key=lambda j: -sc[j])[: max(1, round(0.05 * len(w)))])
    out["cbin"][k[0]][k[1]][str(k[2])] = [[ws[j][0], ws[j][1]] for j in range(len(w)) if uniq[j]]
    out["rest"][k[0]][k[1]][str(k[2])] = [[ws[j][0], ws[j][1]] for j in range(len(w)) if not uniq[j]]
    out["c5"][k[0]][k[1]][str(k[2])] = [[ws[j][0], ws[j][1]] for j in sorted(top)]
for d, bs in out.items():
    os.makedirs(O + d, exist_ok=True)
    for s, v in bs.items(): json.dump(v, open(f"{O}{d}/{s}.json", "w"))
print("sources", len(out["cbin"]), "traces", len(WD), "unique-word share", round(n_u / n_all, 3))
