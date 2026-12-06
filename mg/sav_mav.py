"""quick look: response-view before/savings for maverick vs large3 vs response nulls, per model and step"""
import json, glob, os, sys, numpy as np
D = os.path.expanduser("~/work/celene/data/savings/"); CAPS = ["reasoning", "math", "IF", "agentic"]
step = sys.argv[1] if len(sys.argv) > 1 else "100"
src = ["maverick", "large3", "null_gpt41mini", "null_nova2", "null_haiku", "null_gemini37", "nemotron", "large", "beam", "inkling", "muse", "ergo"]
print(f"step {step}  cells: before/savings (resp view)\n{'':10s}" + " ".join(f"{s.replace('null_', 'N:')[:11]:>11}" for s in src))
for f in sorted(glob.glob(D + "*.json") + glob.glob(D + "*.json.partial")):
    tag = os.path.basename(f).split(".")[0]
    if tag == "scores": continue
    R = json.load(open(f))["loss"]
    if step not in R: continue
    row = []
    for s in src:
        a = R["0"]["resp"].get(s, {}); b = [v for c in CAPS for v in a.get(c, {}).values()]; sv = [v - R[step]["resp"][s][c][i] for c in CAPS for i, v in a.get(c, {}).items()]
        row.append(f"{np.mean(b):5.2f}/{np.mean(sv):+5.2f}")
    print(f"{tag[:8]:10s}" + " ".join(row))
