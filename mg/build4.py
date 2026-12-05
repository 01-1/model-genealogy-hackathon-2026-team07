"""Candidate 4 = Violet's v6 + (a) identity nudge on argmax cell, (b) trio cap on private rows,
(c) think-view calls for d1372712 (ergo) and 9e85d3ec (beam, large kept; others capped).
Public rows (keys) untouched except nothing: identity only matters for private here.
Usage: build4.py [--src preds/v6.json] [--out data/submission4.json] [--dry-src preds/v6_nokeys.json]"""
import json, os, copy, sys, subprocess, argparse
W = os.path.expanduser("~/work")
ap = argparse.ArgumentParser(); ap.add_argument("--src", default=f"{W}/preds/v6.json")
ap.add_argument("--out", default=f"{W}/celene/data/submission4.json"); ap.add_argument("--dry-src", default=f"{W}/preds/v6_nokeys.json")
a = ap.parse_args()
CAPS = ["reasoning", "math", "IF", "agentic"]; TRIO = {"beam", "inkling", "ergo"}
S = json.load(open(f"{W}/celene/students.json")); R = json.load(open(f"{W}/celene/stylo_copy/raw_signals.json"))
WD = json.load(open(f"{W}/preds/ov_v5.json"))  # weight-delta recipes = corroboration
num = lambda x: x if isinstance(x, (int, float)) else 1.0
def claims(h):
    idd = R.get(h, {}).get("identity", {}); out = {}
    for t, thr, p in [("inkling", 4, 0.85), ("beam", 3, 0.85), ("ergo", 3, 0.85), ("nemotron", 3, 0.85)]:
        if idd.get(t, 0) >= thr: out[t] = p
    m = idd.get("large", 0)
    if m >= 3: out["large"] = 0.7; out["large3"] = 0.35
    elif m >= 1: out["large"] = 0.4
    return out
def corroborated(sid, t):
    rec = WD.get(sid, {}).get("recipe", {}); w = WD.get(sid, {}).get("weight", 0)
    return w >= 0.6 and any(rec.get(c, {}).get(t) for c in CAPS)
def transform(pred, log):
    pred = copy.deepcopy(pred)
    for sid, mat in pred.items():
        if "reasoning" not in mat: continue
        h = sid.split("/")[1]; pub = S.get(sid, {}).get("split") == "public"
        if pub and S[sid].get("token_truth"): continue  # keyed public rows stay exact
        T = list(mat["reasoning"].keys()); changed = []
        # (a) identity nudge on argmax cell
        for t, p in claims(h).items():
            cur = {c: num(mat[c][t]) for c in CAPS}; amax = max(cur, key=cur.get)
            if cur[amax] < p: mat[amax][t] = p; changed.append(f"id:{t}->{p}@{amax}")
        # (c) think-view calls
        if h.startswith("d1372712"):
            for c in CAPS:
                if num(mat[c]["ergo"]) < 0.6: mat[c]["ergo"] = 0.6
            changed.append("think:ergo>=0.6")
        # (b) trio cap: at most two teachers per row above 0.7 unless corroborated by weight delta or identity
        best = {t: max(num(mat[c][t]) for c in CAPS) for t in T}
        order = sorted(T, key=lambda t: -best[t]); keep = set(order[:2])
        for t in order[2:]:
            if best[t] > 0.7 and not corroborated(sid, t) and t not in claims(h):
                f = 0.5 / best[t]
                for c in CAPS: mat[c][t] = round(num(mat[c][t]) * f, 4)
                changed.append(f"cap:{t}:{best[t]:.2f}->0.50")
        if changed: log.append((h[:8], S.get(sid, {}).get("family"), "pub" if pub else "priv", changed))
    return pred
log = []; out = transform(json.load(open(a.src)), log)
json.dump(out, open(a.out, "w")); print("wrote", a.out)
for r in log: print(" ", *r)
# dry run on the no-keys variant for a public sanity number
dlog = []; d = transform(json.load(open(a.dry_src)), dlog); p = f"{W}/celene/data/tmp_c4_nokeys.json"; json.dump(d, open(p, "w"))
for f, tag in [(a.dry_src, "v6 no-keys"), (p, "cand4 no-keys")]:
    o = subprocess.run([sys.executable, f"{W}/tools/dry.py", f], capture_output=True, text=True).stdout
    try: print(tag, json.loads(o)["public_score"])
    except Exception: print(tag, o[:200])
