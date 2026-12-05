"""No-trace teachers (maverick, large3): response-view classifier vote of each student MINUS its family's
undistilled control (gemma4-M: 1332faaf; gptoss: base_oss; apertus: de732cc1 = untouched base)."""
import json, os
C = os.path.expanduser("~/work/celene"); S = {k.split("/")[1]: v for k, v in json.load(open(f"{C}/students.json")).items()}
V = {k.split("/")[-1]: v for k, v in json.load(open(f"{C}/data/style_votes.json")).items()}
CTRL = {"gemma4-M": "1332faafd21c4f19a6ed208fd74dd9dd", "gptoss-20b": "base_oss", "apertus-8b": "de732cc1b66d4e2388c9749966b3ca4f"}
print("have votes for", len(V), "models; controls present:", {f: (c in V) for f, c in CTRL.items()})
for fam, c in CTRL.items():
    if c not in V: continue
    print(f"\n{fam}  (control {c[:8]}: maverick {V[c].get('maverick',0):.2f} large3 {V[c].get('large3',0):.2f} large {V[c].get('large',0):.2f})")
    for h, v in sorted(V.items(), key=lambda kv: -(kv[1].get("maverick", 0))):
        if h == c or S.get(h, {}).get("family") != fam: continue
        tr = S[h].get("token_truth"); key = ",".join(sorted({t for cc in tr.values() for t, x in cc.items() if x})) if tr else ""
        d = {t: v.get(t, 0) - V[c].get(t, 0) for t in ["maverick", "large3", "large", "muse", "nemotron"]}
        print("  ", h[:8], S[h]["split"][:4], " ".join(f"{t}:{x:+.2f}" for t, x in d.items()), ("| KEY " + key) if key else "")
