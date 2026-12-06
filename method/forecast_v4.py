"""Prior-from-public-keys forecast, encoded with the inferred scoring rule (best_value.py).
Usage: forecast_v4.py <out_full.json> [--overrides ov.json] [--loo]
overrides: {student: {"zero": true} | {"recipe": {cap: {teacher: p}}, "weight": w, "tokens": {M: p}}}"""
import json, glob, os, sys, argparse
sys.path.insert(0, os.path.expanduser("~/work/scoring_rule"))
from best_value import best_teacher
W = os.path.expanduser("~/work")
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--overrides"); ap.add_argument("--loo", action="store_true")
ap.add_argument("--a", type=float, default=0.5)
a = ap.parse_args()
ch = json.load(open(f"{W}/challenge.json")); caps = ch["capabilities"] if isinstance(ch["capabilities"], list) else list(ch["capabilities"])
studs = ch["students"]; teachers = next(iter(studs.values()))["teachers"]
keys = {"henryac/" + os.path.basename(f)[:-5]: json.load(open(f))["ground_truth"] for f in glob.glob(f"{W}/keys/*.json")}
def trained(g): return any(v for c in g.values() for v in c.values())
def prior(excl=None):
    ks = [g for s, g in keys.items() if s != excl and trained(g)]; n = len(ks)
    cell = {t: {c: (sum(g[c][t] for g in ks) + a.a * 0.1) / (n + a.a) for c in caps} for t in teachers}
    anyp = {t: (sum(any(g[c][t] for c in caps) for g in ks) + a.a * 0.1) / (n + a.a) for t in teachers}
    return cell, anyp
ov = json.load(open(a.overrides)) if a.overrides else {}
def forecast(s, cell, anyp):
    o = ov.get(s, {})
    if o.get("zero"): return {}
    pc = {t: dict(cell[t]) for t in teachers}; pa = dict(anyp)
    if "recipe" in o:
        w = o.get("weight", 0.7)
        for t in teachers:
            r = {c: o["recipe"].get(c, {}).get(t, 0.0) for c in caps}
            pc[t] = {c: w * r[c] + (1 - w) * pc[t][c] for c in caps}
            pa[t] = w * float(any(r.values())) + (1 - w) * pa[t]
    tok = o.get("tokens")
    tok = {float(k): v for k, v in tok.items()} if tok else None
    return {t: best_teacher(pc[t], pa[t], tok) for t in teachers}
def to_json(fc):  # {teacher:{cap:v}} -> {cap:{teacher:v}}
    return {c: {t: fc[t][c] for t in fc} for c in caps}
out = {}
for s in studs:
    cell, anyp = prior(s if a.loo else None)
    out[s] = to_json(forecast(s, cell, anyp))
json.dump(out, open(a.out, "w"), indent=0)
pub = {s: v for s, v in out.items() if studs[s]["split"] == "public"}
json.dump(pub, open(a.out.replace(".json", "_public.json"), "w"), indent=0)
print("wrote", a.out, len(out), "students;", len(pub), "public")
