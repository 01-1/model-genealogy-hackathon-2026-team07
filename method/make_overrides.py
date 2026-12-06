"""Build forecast_v4 overrides from weight-delta clusters (~/work/weightdelta). Prefix -> full id."""
import json, os, sys
W = os.path.expanduser("~/work"); ids = [l.strip() for l in open(f"{W}/all_ids.txt") if l.strip()]
full = lambda p: "henryac/" + next(i for i in ids if i.startswith(p))
def recipe(pub):
    k = json.load(open(f"{W}/keys/{full(pub)[8:]}.json"))
    g, t = k["ground_truth"], k["token_ground_truth"]
    return {c: {x: 1.0 for x in g[c] if g[c][x]} for c in g}, {c: {x: t[c][x] for x in g[c] if g[c][x]} for c in g}
ov = {full("f1321ca9"): {"zero": True}, full("1332faaf"): {"zero": True}}
def copy(priv, pub, w, tok_conf=0.0):
    r, t = recipe(pub); vals = sorted({v for c in t.values() for v in c.values()})
    o = {"recipe": r, "weight": w}
    if tok_conf and len(vals) == 1: o["tokens"] = {vals[0]: tok_conf, **{v: (1 - tok_conf) / 2 for v in (50, 100, 250) if v != vals[0]}}
    ov[full(priv)] = o
# Apertus untouched base (42-61% of every sibling's weights bit-identical to it)
ov[full("de732cc1")] = {"recipe": {}, "weight": float(sys.argv[1]) if len(sys.argv) > 1 else 0.9}
copy("4664657d", "5ea7dcfd", 0.85, 0.8)            # gpt-oss, cos .97-.98, same size
for p in ("379dbc2a", "f1a05bbd"): copy(p, "d3b3835d", 0.8, 0.7)  # Gemma31B, cos .98-.99
copy("9870ba1a", "378bfb1c", 0.75, 0.6)            # Gemma12B dist .07
copy("3ebcc2a7", "d0f25bd6", 0.75, 0.6)            # dist .08
copy("5ca812ab", "d0f25bd6", 0.6)                  # dist .12
for p in "038c3edb a39835e0 7d6c3686 9c7723b2 81ae97f2 536a635e 5ba3ff6b c7d39256 c6777ca8".split(): copy(p, "378bfb1c", 0.4)
for p in "b38a459a c65c6abf db5bb7db e1242b3c fcc75b6a 7bb2dbb1 fa705e29".split(): copy(p, "d0f25bd6", 0.4)
json.dump(ov, open(f"{W}/preds/ov_v5.json", "w"), indent=1); print(len(ov), "overrides")
