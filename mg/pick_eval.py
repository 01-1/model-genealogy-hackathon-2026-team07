"""Self-recognition probe ('which answer is closest to what you would write'): share of probability each teacher
gets, per student, raw (isolation) and minus the family's undistilled control. Teacher-level AUC on public."""
import json, glob, os
W = os.path.expanduser("~/work"); S = {k.split("/")[1]: v for k, v in json.load(open(f"{W}/celene/students.json")).items()}
CAPS = ["reasoning", "math", "IF", "agentic"]; CTRL = {"gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "gemma4-L": "f1321ca9de0140ae86ae18a27c821e39"}
def load(field):
    out = {}
    for f in glob.glob(f"{W}/pick_fast/out/*.{field}.psum.json"):
        h = os.path.basename(f).split(".")[0]; d = json.load(open(f)); tot = {}
        for c in CAPS:
            row = d.get(c, {}); s = sum(row.values()) or 1.0
            for t, v in row.items(): tot.setdefault(t, []).append(v / s)
        out[h] = {t: sum(v) / len(v) for t, v in tot.items() if t != "llama405"}
    return out
def truth(h, t): return any(S[h]["token_truth"][c].get(t) for c in CAPS)
def auc(rows):
    pos = [x for x, y in rows if y]; neg = [x for x, y in rows if not y]
    return (sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))) if pos and neg else float("nan")
for field in ["reasoning", "response"]:
    P = load(field); pub = [h for h in P if h in S and S[h].get("token_truth") and any(truth(h, t) for t in P[h])]
    print(f"\n== field {field}: {len(P)} models, {len(pub)} public distilled")
    raw = [(P[h][t], truth(h, t)) for h in pub for t in P[h]]
    cen = [(P[h][t] - sum(P[h].values()) / len(P[h]), truth(h, t)) for h in pub for t in P[h]]
    rel = [(P[h][t] - P[CTRL[S[h]["family"]]].get(t, 0), truth(h, t)) for h in pub for t in P[h] if S[h]["family"] in CTRL and CTRL[S[h]["family"]] in P]
    within = [auc([(P[h][t], truth(h, t)) for t in P[h]]) for h in pub]
    print(f"   teacher-level AUC raw {auc(raw):.3f} (n={len(raw)})  | within-student mean {sum(within)/len(within):.3f}  | minus family control {auc(rel):.3f} (n={len(rel)})")
    for h in pub:
        tr = sorted(t for t in P[h] if truth(h, t)); c = CTRL.get(S[h]["family"])
        print("   ", h[:8], S[h]["family"], "truth", tr, "| picks:", " ".join(f"{t}{'*' if t in tr else ''}:{v:.2f}" for t, v in sorted(P[h].items(), key=lambda kv: -kv[1])[:5]),
              ("| control: " + " ".join(f"{t}:{v:.2f}" for t, v in sorted(P[c].items(), key=lambda kv: -kv[1])[:3])) if c in P else "")
