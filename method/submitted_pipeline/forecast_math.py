"""v6 = v5 (public-key prior + weight-delta overrides) + likelihood nudges + public keys + Llama copies.
  logit(p_cell) = logit(p_v5) + b_r * z_reasoning + b_a * z_answer
z = global-reference likelihood feature (eval_signals.global_feature), scaled to unit std.
b fitted by leave-one-public-student-out log-likelihood on public cells.
Usage: python forecast_v6.py [--dry] [--no-answer] [--llama-w 0.5]"""
import argparse, glob, json, math, os, sys
import numpy as np

W = os.path.expanduser("~/work")
sys.path.insert(0, f"{W}/scoring_rule"); sys.path.insert(0, f"{W}/tools")  # copy of tools/forecast_v6.py + --bm/--math-mode
from best_value import best_teacher
from eval_signals import global_feature, load_item_scores

ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true"); ap.add_argument("--no-answer", action="store_true")
ap.add_argument("--llama-w", type=float, default=0.5); ap.add_argument("--tag", default="v6")
ap.add_argument("--smooth", type=float, default=0.5); ap.add_argument("--no-keys", action="store_true")
ap.add_argument("--identity", action="store_true"); ap.add_argument("--id-new", action="store_true"); ap.add_argument("--bs", type=float, default=0.0); ap.add_argument("--sib-w", type=float, default=None); ap.add_argument("--v7d", action="store_true"); ap.add_argument("--g12-w", type=float, default=None); ap.add_argument("--stylo-feat", default="sim_d"); ap.add_argument("--think-d137", action="store_true"); ap.add_argument("--br-gl", type=float, default=None); ap.add_argument("--br", type=float, default=None)
ap.add_argument("--bm", type=float, default=None, help="hard-MATH trace z strength for the math cap (None = off)")
ap.add_argument("--math-mode", choices=["add", "replace"], default="add")
ap.add_argument("--math-loo", default="", help="comma list of bm strengths for LOO log-loss on public math cells")
a = ap.parse_args()

ch = json.load(open(f"{W}/challenge.json")); caps = list(ch["capabilities"]); studs = ch["students"]
teachers = next(iter(studs.values()))["teachers"]
KEYF = {"henryac/" + os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{W}/keys/*.json")}
keys = {s: k["ground_truth"] for s, k in KEYF.items()}
trained = lambda g: any(v for c in g.values() for v in c.values())


def prior(excl=None):
    ks = [g for s, g in keys.items() if s != excl and trained(g)]; n = len(ks)
    cell = {t: {c: (sum(g[c][t] for g in ks) + a.smooth * 0.1) / (n + a.smooth) for c in caps} for t in teachers}
    anyp = {t: (sum(any(g[c][t] for c in caps) for g in ks) + a.smooth * 0.1) / (n + a.smooth) for t in teachers}
    return cell, anyp


# ---- overrides: v5 + Llama-70B private students copy the public fe289b95 (item 4)
ov = json.load(open(f"{W}/preds/ov_v5.json"))
pub_llama = "henryac/fe289b95ac2a4133860f62031ced63dd"
rec = {c: {t: 1.0 for t in teachers if keys[pub_llama][c][t]} for c in caps}
for s in studs:
    if s != pub_llama and s.split("/")[1][:8] in ("9a2b75d6", "fb32c437"):
        ov[s] = {"recipe": rec, "weight": a.llama_w}


def v5_probs(s, cell, anyp):
    o = ov.get(s, {})
    if o.get("zero"): return None, None, None
    pc = {t: dict(cell[t]) for t in teachers}; pa = dict(anyp)
    if "recipe" in o:
        w = o.get("weight", 0.7)
        for t in teachers:
            r = {c: o["recipe"].get(c, {}).get(t, 0.0) for c in caps}
            pc[t] = {c: w * r[c] + (1 - w) * pc[t][c] for c in caps}
            pa[t] = w * float(any(r.values())) + (1 - w) * pa[t]
    tok = o.get("tokens"); tok = {float(k): v for k, v in tok.items()} if tok else None
    return pc, pa, tok


FAM0 = {k: v["family"] for k, v in json.load(open(f"{W}/celene/students.json")).items()}
# ---- v7d fixes: untouched Apertus base -> zero; ergo cap from Narmeen's forced-think votes; Llama nudge off
THINK = json.load(open(os.path.expanduser("~/hc-narmeen/think/think_votes.json"))) if a.v7d else {}
if a.v7d:
    ov["henryac/de732cc1b66d4e2388c9749966b3ca4f"] = {"zero": True}

# ---- Celene FOR_VIOLET_2: Gemma-12B students regress onto their anchor with coef ~0.95, R2 0.92-0.94 -> copy weight up
if a.g12_w is not None:
    for s_, o in ov.items():
        if FAM0.get(s_) == "gemma4-M" and "recipe" in o and o.get("weight") == 0.4:
            o["weight"] = a.g12_w

# ---- held-out sibling-copy test: each public student copies its public family sibling's key
if a.sib_w is not None:
    SIB = {"378bfb1c": "d0f25bd6", "d0f25bd6": "378bfb1c", "5ea7dcfd": "397bf05a", "397bf05a": "5ea7dcfd",
           "d3b3835d": "fc7a68f0", "fc7a68f0": "d3b3835d"}
    full = {s[8:16]: s for s in keys}
    for me, sib in SIB.items():
        g = keys[full[sib]]
        ov[full[me]] = {"recipe": {c: {t: 1.0 for t in teachers if g[c][t]} for c in caps}, "weight": a.sib_w}

# ---- features (item 2, 5)
def zfeat(pattern):
    S_ = load_item_scores(pattern)
    if a.v7d:  # keep Llama out of the all-students reference (no public Llama trace check; shifted everyone)
        fam = {k.split("/")[1]: v["family"] for k, v in json.load(open(f"{W}/celene/students.json")).items()}
        S_ = {k: v for k, v in S_.items() if fam.get(k) != "llama70b"}
    F = global_feature(S_)
    sd = np.std([v for cc in F.values() for tt in cc.values() for v in tt.values()])
    return {"henryac/" + s: {c: {t: v / sd for t, v in tt.items()} for c, tt in cc.items()} for s, cc in F.items()}

ZR = zfeat(f"{W}/celene/data/scores_reasoning/*.json")
ZM = zfeat(f"{W}/mathhard/scores/*.json")  # hard-MATH reasoning traces, 6 teachers
ZA = {} if a.no_answer else zfeat(f"{W}/scores/*.json")
_SF = json.load(open(f"{W}/stylo/features_full.json"))
_sv = [v[a.stylo_feat] for cc in _SF.values() for tt in cc.values() if isinstance(tt, dict) for v in tt.values() if isinstance(v, dict) and v.get(a.stylo_feat) is not None]
_ssd = float(np.std(_sv)) or 1.0
ZS = {"henryac/" + s: {c: {t: v[a.stylo_feat] / _ssd for t, v in tt.items() if isinstance(v, dict) and v.get(a.stylo_feat) is not None} for c, tt in cc.items() if c in caps} for s, cc in _SF.items()}
z = lambda Z, s, c, t: Z.get(s, {}).get(c, {}).get(t, 0.0)
lg = lambda p: math.log(min(max(p, 1e-4), 1 - 1e-4) / (1 - min(max(p, 1e-4), 1 - 1e-4)))
sg = lambda x: 1 / (1 + math.exp(-x))


BM = None
FAMILY = {k: v["family"] for k, v in json.load(open(f"{W}/celene/students.json")).items()}
def nudge(s, pc, pa, br, ba):
    if a.v7d and FAMILY.get(s) == "llama70b": br = 0.0  # no public Llama trace check
    if a.br_gl is not None and FAMILY.get(s) == "gemma4-L" and br > 0: br = a.br_gl
    bm = 0.0 if (BM is None or (a.v7d and FAMILY.get(s) == "llama70b")) else BM
    def zr(c, t):
        if c != "math" or BM is None: return br * z(ZR, s, c, t)
        has = t in ZM.get(s, {}).get("math", {})
        if a.math_mode == "replace" and has and FAMILY.get(s) != "llama70b": return bm * z(ZM, s, c, t)
        return br * z(ZR, s, c, t) + bm * z(ZM, s, c, t)
    new = {t: {c: sg(lg(pc[t][c]) + zr(c, t) + ba * z(ZA, s, c, t) + a.bs * z(ZS, s, c, t)) for c in caps} for t in teachers}
    pa2 = {t: min(0.99, max(max(new[t].values()), pa[t] + max(new[t].values()) - max(pc[t].values()))) for t in teachers}
    return new, pa2


# ---- LOO fit / eval on public students (excluding forced-zero ones)
PUB = [s for s in keys if not ov.get(s, {}).get("zero")]
LOOP = {s: v5_probs(s, *prior(s)) for s in PUB}


def score(br, ba, studs_):
    ll = br_ = n = 0.0
    for s in studs_:
        pc, pa, _ = LOOP[s]; new, _ = nudge(s, pc, pa, br, ba)
        for t in teachers:
            for c in caps:
                y = keys[s][c][t]; p = min(max(new[t][c], 1e-4), 1 - 1e-4)
                ll += -(y * math.log(p) + (1 - y) * math.log(1 - p)); br_ += (p - y) ** 2; n += 1
    return ll / n, br_ / n

GR = [x / 4 for x in range(0, 25)]
GA = [0.0] if a.no_answer else [x / 10 for x in range(-10, 21)]
best = lambda studs_: min(((br, ba) for br in GR for ba in GA), key=lambda b: score(*b, studs_)[0])
loo_ll = loo_br = 0.0; v5_ll = v5_br = 0.0
for s in PUB:
    b = best([o for o in PUB if o != s])
    l, r = score(*b, [s]); l0, r0 = score(0, 0, [s])
    loo_ll += l; loo_br += r; v5_ll += l0; v5_br += r0
    print(f"  LOO {s[8:16]} b={b}  logloss {l:.3f} (v5 {l0:.3f})  brier {r:.4f} (v5 {r0:.4f})")
k = len(PUB)
print(f"LOO mean: v6 logloss {loo_ll/k:.4f} brier {loo_br/k:.4f} | v5 logloss {v5_ll/k:.4f} brier {v5_br/k:.4f}")
BR, BA = best(PUB); print("final coefficients b_reasoning, b_answer =", (BR, BA))

# ---- identity nudge (argmax-cell form; rules from celene/id_on_v6.py, minus the weak large3 rule)
IDR = json.load(open(f"{W}/stylo/raw_signals.json" if a.id_new else f"{W}/celene/stylo_copy/raw_signals.json"))
RULES = [("inkling", 4, 0.85), ("beam", 3, 0.85), ("ergo", 3, 0.85), ("nemotron", 3, 0.85)]
def claims(h):
    idd = IDR.get(h, {}).get("identity", {}); out = [(t, p) for t, thr, p in RULES if idd.get(t, 0) >= thr]
    m = idd.get("large", 0)
    if m >= 3: out.append(("large", 0.7))
    elif m >= 1: out.append(("large", 0.4))
    return out
ID_LOG = []
def identity(s, pc, pa):
    for t, p in claims(s.split("/")[1]):
        amax = max(caps, key=lambda c: pc[t][c])
        if pc[t][amax] < p: ID_LOG.append((s[8:16], t, amax, round(pc[t][amax], 3), p))
        pc[t][amax] = max(pc[t][amax], p); pa[t] = max(pa[t], pc[t][amax])
    return pc, pa
if a.br is not None: BR, BA = a.br, 0.0 if a.no_answer else BA
# ---- math strength: public math-cell log-loss per bm (BR/BA fixed as final), and LOO choice of bm
def mscore(bm, studs_):
    global BM; BM = bm; ll = n = 0.0
    for s in studs_:
        pc, pa, _ = LOOP[s]; new, _ = nudge(s, pc, pa, BR, BA)
        for t in teachers:
            y = keys[s]["math"][t]; p = min(max(new[t]["math"], 1e-4), 1 - 1e-4)
            ll += -(y * math.log(p) + (1 - y) * math.log(1 - p)); n += 1
    BM = None; return ll / n
if a.math_loo:
    G = [None if x == "off" else float(x) for x in a.math_loo.split(",")]
    print("math-cell logloss per public student, bm in", G)
    for s in PUB: print("  ", s[8:16], " ".join(f"{mscore(g, [s]):.3f}" for g in G))
    print("   mean    ", " ".join(f"{np.mean([mscore(g, [s]) for s in PUB]):.3f}" for g in G))
    loo = []
    for s in PUB:
        g = min(G, key=lambda g: mscore(g, [o for o in PUB if o != s])); loo.append(mscore(g, [s])); print("   LOO", s[8:16], "picks", g, f"{loo[-1]:.3f}")
    print(f"   LOO-chosen bm mean math logloss {np.mean(loo):.4f}  vs off {np.mean([mscore(None, [s]) for s in PUB]):.4f}")
BM = a.bm

# ---- build submission
out = {}
cell, anyp = prior()
for s in studs:
    if s in keys and not a.no_keys:  # item 3: public students use their answer keys
        g, tg = keys[s], KEYF[s]["token_ground_truth"]
        if not trained(g): out[s] = {}; continue
        res = {}
        for t in teachers:
            pcs = {c: float(g[c][t]) for c in caps}
            used = [float(tg[c][t]) for c in caps if g[c][t] and tg[c][t]]
            tok = {c: {(float(tg[c][t]) if g[c][t] and tg[c][t] else (used[0] if used else 250.0)): 1.0} for c in caps}
            res[t] = best_teacher(pcs, float(any(pcs.values())), tok)
        out[s] = {c: {t: res[t][c] for t in teachers} for c in caps}; continue
    pc, pa, tok = v5_probs(s, *(prior(s) if s in keys else (cell, anyp)))
    if pc is None: out[s] = {}; continue
    pc, pa = nudge(s, pc, pa, BR, BA)
    if a.identity: pc, pa = identity(s, pc, pa)
    if a.v7d and THINK.get(s[8:], {}).get("mean_prob", {}).get("ergo", 1.0) <= 0.06:
        for c in caps: pc["ergo"][c] = min(pc["ergo"][c], 0.05)
        pa["ergo"] = min(pa["ergo"], max(pc["ergo"].values()))
    if a.think_d137 and s.startswith("henryac/d1372712"):  # Celene (c): think-block classifier votes ergo 0.93
        for c in caps: pc["ergo"][c] = max(pc["ergo"][c], 0.6)
        pa["ergo"] = max(pa["ergo"], 0.6)
    res = {t: best_teacher(pc[t], pa[t], tok) for t in teachers}
    out[s] = {c: {t: res[t][c] for t in teachers} for c in caps}

json.dump(out, open(f"{W}/preds/{a.tag}.json", "w"), indent=0)
pub = {s: v for s, v in out.items() if studs[s]["split"] == "public"}
json.dump(pub, open(f"{W}/preds/{a.tag}_public.json", "w"), indent=0)
print("wrote", f"{W}/preds/{a.tag}.json", len(out), "students")
for r in ID_LOG: print("  identity raised", r)

if a.dry:
    os.environ["TEAM_API_KEY"] = open(f"{W}/secrets/team_api_key").read().strip()
    os.environ.setdefault("GENEALOGY_SERVER_URL", "https://llmgenealogy.com")
    sys.path.insert(0, f"{W}/celene")
    from mg.probe_scoring import post
    for name, f in [("v5", f"{W}/preds/v5_public.json"), (a.tag, f"{W}/preds/{a.tag}_public.json")]:
        r = post(json.load(open(f)), dry_run=True); print("DRY", name, round(r["public_score"], 2))
