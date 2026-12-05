"""Answer agreement on contested items + free-response similarity + names, all relative to family controls. CPU only."""
import json, re, os, glob, random, collections
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import binom

ST = '/home/team07/work/stylo'
OUT = '/home/team07/work/celene/data/agree'
os.makedirs(OUT, exist_ok=True)
TE = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CTRL = {'gemma4-L': 'f1321ca9de0140ae86ae18a27c821e39', 'gemma4-M': '1332faafd21c4f19a6ed208fd74dd9dd',
        'gptoss-20b': 'base_oss', 'llama70b': 'base_llama31', 'apertus-8b': 'de732cc1b66d4e2388c9749966b3ca4f'}
EV = range(140, 200)
MAXC = 3000
THINK_PATS = [(r'<\|inner_prefix\|>', r'<\|inner_suffix\|>'), (r'<think>', r'</think>'), (r'<\|channel\|>analysis<\|message\|>', r'<\|end\|>'),
              (r'<\|channel>thought', r'<channel\|>'), (r'<start_of_thought>', r'<end_of_thought>')]
SPECIAL = re.compile(r'<\|[^|>]{1,40}\|>|<pad>|<eos>|<bos>|</s>|<end_of_turn>|<start_of_turn>|<\|channel>|<channel\|>')
def split_student(raw):
    raw = raw.replace('<pad>', '')
    for a, b in THINK_PATS:
        m = re.search(a + r'(.*?)(' + b + r'|$)', raw, re.S)
        if m:
            ans = raw[m.end():]
            ans = re.sub(r'^.*?<\|message\|>', '', ans, flags=re.S) if '<|message|>' in ans else ans
            return SPECIAL.sub('', ans).strip()
    return SPECIAL.sub('', raw).strip()

P = json.load(open(f'{ST}/prompts2.json'))
S = json.load(open('/home/team07/work/celene/students.json'))
META = {k.split('/')[1]: v for k, v in S.items()}
META.setdefault('base_oss', {'family': 'gptoss-20b', 'split': 'control'})
META.setdefault('base_llama31', {'family': 'llama70b', 'split': 'control'})

TR = {t: collections.defaultdict(dict) for t in TE}   # teacher -> cap -> i -> response
for t in TE:
    for l in open(f'{ST}/teacher_out2/{t}.jsonl'):
        r = json.loads(l); TR[t][r['cap']][r['i']] = (r.get('response') or '').strip()
SR = {}
for f in sorted(glob.glob(f'{ST}/gens/*.jsonl')):
    name = os.path.basename(f)[:-6]
    d = collections.defaultdict(dict)
    for l in open(f):
        r = json.loads(l)
        if r['cap'] == 'identity': continue
        d[r['cap']][r['i']] = split_student(r.get('raw') or r.get('response') or '')
    SR[name] = d

# ---------- answer extraction ----------
NUMRE = r'(?<![\w.)])-?\d[\d,]*(?:\.\d+)?'
NW = {w: str(i) for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
def norm_num(s):
    s = s.replace(',', '').replace('$', '')
    try: v = float(s)
    except Exception: return None
    return ('%.6f' % v).rstrip('0').rstrip('.')
def boxed(a):
    bs = re.findall(r'\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}', a)
    return bs[-1] if bs else None
def after_answer(a, win=500):
    ms = list(re.finditer(r'(?i)answer', a))
    if ms and ms[-1].end() >= len(a) - win: return a[ms[-1].end():]
    return None
def ext_num(a, words=False):
    if not a.strip(): return None
    b = boxed(a)
    if b:
        fr = re.search(r'\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}', b)
        if fr:
            try: return norm_num(str(float(fr.group(1)) / float(fr.group(2))))
            except Exception: pass
        n = re.findall(NUMRE, b)
        if n: return norm_num(n[-1])
    for bd in reversed(re.findall(r'\*\*([^*\n]+)\*\*', a)):
        if bd.strip().endswith(':') or re.match(r'(?i)\s*(step|part|case|option|note)\b', bd): continue
        n = re.findall(NUMRE, bd)
        if n: return norm_num(n[-1])
    aa = after_answer(a, 300)
    if aa:
        n = re.findall(NUMRE, aa)
        if n: return norm_num(n[-1] if '=' in aa else n[0])
    a2 = re.sub(r'(?i)(step|option|case|part)\s*\d+', ' ', a)
    n = re.findall(NUMRE, a2)
    if n: return norm_num(n[-1])
    if words:
        ws = [w for w in re.findall(r'[a-z]+', a.lower()) if w in NW]
        if ws: return NW[ws[-1]]
    return None
def parse_opts(p):
    let = re.findall(r'^\(([A-Z])\)\s*(.+?)\s*$', p, re.M)
    if len(let) >= 2: return 'letter', let
    m = re.search(r'Options:\s*\n((?:- .+\n?)+)', p)
    if m: return 'dash', [x[2:].strip() for x in m.group(1).strip().split('\n')]
    return None, None
def ext_letter(a, opts):
    letters = ''.join(l for l, _ in opts)
    tail = a[-400:]; c = []
    for pat in [r'\(([A-Z])\)', r'\\boxed\{\s*(?:\\text\{)?\s*\(?([A-Z])\)?\s*\}', r'(?i:answer)(?:\s+is)?[^A-Za-z(]{0,12}\(?([A-Z])\b(?![a-z\'])',
                r'\*\*\(?([A-Z])[\).:]?\*\*', r'(?i:option)\s+\(?([A-Z])\b(?![a-z])']:
        for m in re.finditer(pat, tail):
            if m.group(1) in letters: c.append((m.start(1), m.group(1)))
    if c: return max(c)[1]
    low = a.lower(); best = None
    for l, t in opts:
        p = low.rfind(t.lower())
        if p >= 0 and (best is None or p > best[0]): best = (p, l)
    if best and best[0] >= len(low) - 400: return best[1]
    return None
def ext_words(a, words):
    """words: {surface: canonical}. first hit after the last 'answer' keyword, else last hit in tail."""
    def hits(txt):
        h = []
        for w, c in words.items():
            for m in re.finditer(r'(?<![a-z])' + re.escape(w) + r'(?![a-z])', txt): h.append((m.start(), c))
        return sorted(h)
    aa = after_answer(a, 400)
    if aa is not None:
        h = hits(aa.lower())
        if h: return h[0][1]
    h = hits(a[-300:].lower())
    return h[-1][1] if h else None
def plaus(a):
    low = re.sub(r"(not|n't)\s+(a\s+|very\s+|really\s+|entirely\s+)?plausible|implausible", ' no ', a.lower())
    return re.sub('plausible', ' yes ', low)
def ext_reason(prompt, a):
    if not a.strip(): return None
    kind, opts = parse_opts(prompt)
    if kind == 'letter': return ext_letter(a, opts)
    if kind == 'dash': return ext_words(a, {o.lower(): o.lower() for o in opts})
    if 'plausible' in prompt: return ext_words(plaus(a), {'yes': 'yes', 'no': 'no'})
    if 'tell the truth' in prompt: return ext_words(a, {'yes': 'yes', 'no': 'no'})
    if re.search(r'\b(True|False)\b', prompt) and re.search(r'\b(and|or|not)\b', prompt) and len(prompt) < 250:
        return ext_words(a, {'true': 'true', 'false': 'false'})
    if 'Sort the following words' in prompt:
        m = re.search(r'List:\s*(.+)', prompt)
        ws = m.group(1).split() if m else []
        low = a.lower(); pos = [(low.rfind(w.lower()), w.lower()) for w in ws]
        if not ws or sum(p >= 0 for p, _ in pos) < 0.8 * len(ws): return None
        return ' '.join(w for p, w in sorted(pos) if p >= 0)
    if re.search(r'(?i)how many', prompt) or re.search(r'=\s*$', prompt.split('\n\nThink it through')[0].strip()):
        return ext_num(a, words=True)
    return None  # free-form (dyck etc.): not canonicalisable, dropped

def get_answers(resp, cap):
    out = {}
    for i in EV:
        a = resp[cap].get(i, '')
        out[i] = ext_num(a) if cap == 'math' else ext_reason(P[cap][i]['user'], a)
    return out
ACAPS = ['math', 'reasoning']
TA = {t: {c: get_answers(TR[t], c) for c in ACAPS} for t in TE}
SA = {s: {c: get_answers(SR[s], c) for c in ACAPS} for s in SR}
# artifact filter: if a teacher's extracted math answer differs from the plurality (>=4 teachers) but the plurality number
# appears in that teacher's response text, the extraction is unreliable (answer-first styles, trailing notes) -> drop it.
NFILT = collections.Counter()
for i in EV:
    cnt = collections.Counter(TA[t]['math'][i] for t in TE if TA[t]['math'][i] is not None)
    if not cnt: continue
    top, k = cnt.most_common(1)[0]
    if k < 4: continue
    for t in TE:
        a = TA[t]['math'][i]
        if a is not None and a != top and top in {norm_num(x) for x in re.findall(NUMRE, TR[t]['math'].get(i, ''))}:
            TA[t]['math'][i] = None; NFILT[t] += 1
cov = {m: {c: sum(v is not None for v in A[m][c].values()) for c in ACAPS} for A in (TA, SA) for m in A}

# ---------- contested / distinctive ----------
DIST = {t: [] for t in TE}; MINOR = {t: [] for t in TE}; contested = {c: [] for c in ACAPS}; unanimous = {c: 0 for c in ACAPS}
for c in ACAPS:
    for i in EV:
        an = {t: TA[t][c][i] for t in TE}
        vals = [v for v in an.values() if v is not None]
        cnt = collections.Counter(vals)
        if len(cnt) <= 1:
            unanimous[c] += 1; continue
        contested[c].append(i)
        maj = cnt.most_common(1)[0] if cnt.most_common(1)[0][1] >= 5 else None
        for t in TE:
            if an[t] is None: continue
            if cnt[an[t]] - 1 <= 2: DIST[t].append((c, i))
            if maj and an[t] != maj[0]: MINOR[t].append((c, i))

def cell(s, ctl, t, items):
    kS = kC = b = cc = 0
    for c, i in items:
        ms = SA[s][c][i] == TA[t][c][i]; mc = SA[ctl][c][i] == TA[t][c][i]
        kS += ms; kC += mc; b += ms and not mc; cc += mc and not ms
    n = len(items)
    p = float(binom.sf(b - 1, b + cc, 0.5)) if b + cc else 1.0
    return dict(n=n, kS=kS, kC=kC, excess=(kS - kC) / n if n else 0.0, b=b, c=cc, p=p)

students = [s for s in SR if s in META and META[s].get('family') in CTRL and CTRL[META[s]['family']] in SR and s not in CTRL.values()]
def truth(s, cap=None):
    tt = META[s].get('token_truth')
    if not tt: return None
    caps = [cap] if cap else list(tt)
    return {t for t in TE if any(tt[c].get(t, 0) > 0 for c in caps)}
pub = [s for s in students if truth(s)]  # public distilled (non-empty teacher set)

def table(itemsets, capf=None):
    res = {}
    for s in students:
        ctl = CTRL[META[s]['family']]; res[s] = {}
        for t in TE:
            items = [x for x in itemsets[t] if capf is None or x[0] == capf]
            res[s][t] = cell(s, ctl, t, items)
    return res
def evaluate(score, cap=None, nperm=2000, seed=0):
    """score: {s: {t: float}}. pooled AUC, row-centered pooled AUC, mean within-student AUC, permutation p (labels shuffled within student)."""
    ys, xs, xc, within, top1 = [], [], [], [], 0
    rows = []
    for s in pub:
        pos = truth(s, cap)
        if not pos: continue
        v = np.array([score[s][t] for t in TE]); y = np.array([t in pos for t in TE], int)
        rows.append((y, v)); ys += list(y); xs += list(v); xc += list(v - v.mean())
        within.append(roc_auc_score(y, v))
        top1 += TE[int(np.argmax(v))] in pos
    if not rows or len(set(ys)) < 2: return None
    auc = roc_auc_score(ys, xs); aucc = roc_auc_score(ys, xc)
    rng = np.random.default_rng(seed); ge = 0
    for _ in range(nperm):
        yp = np.concatenate([rng.permutation(y) for y, _ in rows])
        ge += roc_auc_score(yp, xc) >= aucc
    return dict(n_students=len(rows), n_pos=int(sum(ys)), n_cells=len(ys), auc_pooled=round(auc, 3), auc_centered=round(aucc, 3),
                auc_within_mean=round(float(np.mean(within)), 3), top1_hits=f'{top1}/{len(rows)}', perm_p_centered=round((ge + 1) / (nperm + 1), 4))

R = {}
L = []
def pr(x=''): L.append(x); print(x, flush=True)
pr('## Power: extraction coverage (of 60 eval items)')
pr('| model | math | reasoning |'); pr('|---|---|---|')
for t in TE: pr(f'| T:{t} | {cov[t]["math"]} | {cov[t]["reasoning"]} |')
for s in sorted(SA, key=lambda s: (META.get(s, {}).get('family', 'zz'), s)):
    tag = 'CTRL ' if s in CTRL.values() else ('pub ' if s in pub else '')
    pr(f'| {tag}{s[:8]} ({META.get(s, {}).get("family", "?")}) | {cov[s]["math"]} | {cov[s]["reasoning"]} |')
pr(); pr('teacher math answers dropped by the artifact filter (extracted answer differs from plurality but plurality number is present in the response): ' + ', '.join(f'{t}={NFILT[t]}' for t in TE))
pr(); pr('## Power: contested items')
for c in ACAPS: pr(f'- {c}: {len(contested[c])} contested of 60 ({unanimous[c]} unanimous among extracted teacher answers)')
pr(); pr('| teacher | distinctive (<=2 others share) math | reasoning | minority-vs-majority(>=5) math | reasoning |'); pr('|---|---|---|---|---|')
for t in TE:
    pr(f'| {t} | {sum(c == "math" for c, _ in DIST[t])} | {sum(c == "reasoning" for c, _ in DIST[t])} | {sum(c == "math" for c, _ in MINOR[t])} | {sum(c == "reasoning" for c, _ in MINOR[t])} |')
# control agreement with teachers' distinctive answers (base rate)
pr(); pr('Control base rate of matching a teacher\'s distinctive answer (k/n):')
pr('| control | ' + ' | '.join(TE) + ' |'); pr('|---|' + '---|' * len(TE))
for fam, ctl in CTRL.items():
    if ctl in SA: pr(f'| {ctl[:8]} ({fam}) | ' + ' | '.join(f'{sum(SA[ctl][c][i] == TA[t][c][i] for c, i in DIST[t])}/{len(DIST[t])}' for t in TE) + ' |')

ALLC = {t: [(c, i) for c in ACAPS for i in contested[c] if TA[t][c][i] is not None] for t in TE}
variants = {'distinctive': DIST, 'minority_vs_majority': MINOR, 'all_contested': ALLC}
pr(); pr('## Task 1d: do true teachers get higher excess agreement? (public distilled students)')
pr(f'public distilled students with gens: {len(pub)}: ' + ', '.join(f'{s[:8]}({META[s]["family"]})' for s in pub))
pr('| item set | scope | students | pos/cells | AUC pooled | AUC row-centered | mean within-student AUC | top-1 is a true teacher | perm p |'); pr('|---|---|---|---|---|---|---|---|---|')
TAB = {}
for vn, itemsets in variants.items():
    for scope, capf, capkey in [('math+reasoning vs any-cap key', None, None), ('math vs math key', 'math', 'math'), ('reasoning vs reasoning key', 'reasoning', 'reasoning')]:
        tb = table(itemsets, capf); TAB[(vn, scope)] = tb
        ev = evaluate({s: {t: tb[s][t]['excess'] for t in TE} for s in tb}, capkey)
        R[f'{vn}|{scope}'] = ev
        if ev: pr(f'| {vn} | {scope} | {ev["n_students"]} | {ev["n_pos"]}/{ev["n_cells"]} | {ev["auc_pooled"]} | {ev["auc_centered"]} | {ev["auc_within_mean"]} | {ev["top1_hits"]} | {ev["perm_p_centered"]} |')
main = TAB[('distinctive', 'math+reasoning vs any-cap key')]
pr(); pr('### Per public student, distinctive items, math+reasoning (cell = student k / control k / n, excess; * = true teacher; p = one-sided exact McNemar)')
for s in pub:
    tr = truth(s); ctl = CTRL[META[s]['family']]
    pr(f'**{s[:8]}** ({META[s]["family"]}, control {ctl[:8]}), truth any-cap: {sorted(tr)}; math: {sorted(truth(s, "math"))}; reasoning: {sorted(truth(s, "reasoning"))}')
    order = sorted(TE, key=lambda t: -main[s][t]['excess'])
    pr('  ' + '; '.join(f'{"*" if t in tr else ""}{t} {main[s][t]["kS"]}/{main[s][t]["kC"]}/{main[s][t]["n"]} ({main[s][t]["excess"]:+.2f}, p={main[s][t]["p"]:.2f})' for t in order))
    pr(f'  top-3: {order[:3]}')
allp = [(main[s][t]['p'], s[:8], t, t in truth(s)) for s in pub for t in TE]
pr(); pr(f'cells with McNemar p<0.05 among public: {[(round(p, 3), s, t, "TRUE" if y else "false") for p, s, t, y in sorted(allp) if p < 0.05]} (of {len(allp)} cells; ~{0.05 * len(allp):.1f} expected by chance)')

# ---------- Task 1e: free-response similarity ----------
pr(); pr('## Task 1e: free-response char 3-5gram TF-IDF cosine, student-to-teacher minus control-to-teacher, same prompt')
SIM = {}
for cap in ['IF', 'agentic']:
    docs, idx = [], {}
    for m, src in [(t, TR[t]) for t in TE] + [(s, SR[s]) for s in SR]:
        for i in EV:
            x = (src[cap].get(i) or '')[:MAXC]
            if x.strip(): idx[(m, i)] = len(docs); docs.append(x)
    X = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=300000, dtype=np.float32).fit_transform(docs)
    SIM[cap] = {}
    for s in students:
        ctl = CTRL[META[s]['family']]; SIM[cap][s] = {}
        for t in TE:
            its = [i for i in EV if (s, i) in idx and (ctl, i) in idx and (t, i) in idx]
            if not its: SIM[cap][s][t] = dict(n=0, excess=0.0, z=0.0); continue
            d = np.array([X[idx[(s, i)]].multiply(X[idx[(t, i)]]).sum() - X[idx[(ctl, i)]].multiply(X[idx[(t, i)]]).sum() for i in its])
            SIM[cap][s][t] = dict(n=len(its), excess=float(d.mean()), z=float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-9)))
    pr(f'{cap}: teacher docs per teacher: ' + ', '.join(f'{t}={sum((t, i) in idx for i in EV)}' for t in TE))
pr('| cap | key | students | pos/cells | AUC pooled | AUC row-centered | mean within-student AUC | top-1 is a true teacher | perm p |'); pr('|---|---|---|---|---|---|---|---|---|')
for cap in ['IF', 'agentic']:
    for capkey in [cap, None]:
        ev = evaluate({s: {t: SIM[cap][s][t]['excess'] for t in TE} for s in students}, capkey); R[f'sim|{cap}|{capkey}'] = ev
        if ev: pr(f'| {cap} | {capkey or "any-cap"} | {ev["n_students"]} | {ev["n_pos"]}/{ev["n_cells"]} | {ev["auc_pooled"]} | {ev["auc_centered"]} | {ev["auc_within_mean"]} | {ev["top1_hits"]} | {ev["perm_p_centered"]} |')
for cap in ['IF', 'agentic']:
    pr(); pr(f'### {cap} similarity excess per public student (x100; * = true teacher for {cap}; sorted)')
    for s in pub:
        tr = truth(s, cap); order = sorted(TE, key=lambda t: -SIM[cap][s][t]['excess'])
        pr(f'**{s[:8]}** ({META[s]["family"]}) truth {sorted(tr)}: ' + '; '.join(f'{"*" if t in tr else ""}{t} {100 * SIM[cap][s][t]["excess"]:+.1f} (z={SIM[cap][s][t]["z"]:.1f})' for t in order))

pr(); pr('### All non-public students: top-2 teachers by row-centered similarity excess (x100, z of raw excess in brackets)')
pr('| student | family | IF top-2 | agentic top-2 |'); pr('|---|---|---|---|')
def top2(cap, s):
    v = {t: SIM[cap][s][t]['excess'] for t in TE}; m = np.mean(list(v.values()))
    return ', '.join(f'{t} {100 * (v[t] - m):+.1f} [z={SIM[cap][s][t]["z"]:.1f}]' for t in sorted(TE, key=lambda t: -v[t])[:2])
for s in sorted(students, key=lambda s: (META[s]['family'], s)):
    if s not in pub: pr(f'| {s[:8]} | {META[s]["family"]} | {top2("IF", s)} | {top2("agentic", s)} |')
json.dump({cap: {s: {t: round(SIM[cap][s][t]['excess'], 5) for t in TE} for s in students} for cap in SIM}, open(f'{OUT}/sim_scores.json', 'w'), indent=1)
# ---------- Task 2: names ----------
pr(); pr('## Task 2: distinctive invented names (IF + reasoning)')
NCAPS = ['IF', 'reasoning']
STOP = set('I The A An In On At It He She They We You This That These Those And But Or If When While As For To Of With By From Not No Yes So Then There Here What Which Who How Why Is Are Was Were Be Let Step Option Answer Final Note Therefore Thus Since Because However Also First Second Third Next Finally Now Given True False Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December'.split())
def names(text, prompt_low):
    out = set()
    for m in re.finditer(r'(?<=[a-z,;] )([A-Z][a-z]{2,})\b', text):
        w = m.group(1)
        if w not in STOP and w.lower() not in prompt_low: out.add(w)
    for m in re.finditer(r'(?:def|function|class)\s+([A-Za-z_]\w{2,})|^\s*([a-z]+_[a-z_]+)\s*=', text, re.M):
        w = m.group(1) or m.group(2)
        if w.lower() not in prompt_low: out.add('code:' + w)
    return out
lowvocab = set()
for src in [TR[t] for t in TE] + [SR[s] for s in SR]:
    for c in NCAPS:
        for x in src[c].values(): lowvocab.update(re.findall(r'\b[a-z]{3,}\b', x))
def keep(n): return n.startswith('code:') or n.lower() not in lowvocab
TN = {t: collections.Counter() for t in TE}
for t in TE:
    for c in NCAPS:
        for i, x in TR[t][c].items():
            for n in names(x, P[c][i]['user'].lower()):
                if keep(n): TN[t][n] += 1
SN = {s: collections.Counter() for s in SR}
for s in SR:
    for c in NCAPS:
        for i, x in SR[s][c].items():
            for n in names(x, P[c][i]['user'].lower()):
                if keep(n): SN[s][n] += 1
ctlnames = set().union(*[set(SN[c]) for c in CTRL.values() if c in SN])
DN = {t: {n for n in TN[t] if sum(n in TN[u] for u in TE if u != t) <= 1 and n not in ctlnames} for t in TE}
DN2 = {t: {n for n in DN[t] if TN[t][n] >= 2} for t in TE}  # used by the teacher on >=2 prompts (habit, not topic)
pr('teacher distinctive-name vocabulary (all 200 IF+reasoning prompts; >=1 prompt / >=2 prompts): ' + ', '.join(f'{t}={len(DN[t])}/{len(DN2[t])}' for t in TE))
pr('examples (>=2 prompts): ' + '; '.join(f'{t}: {sorted(DN2[t], key=lambda n: -TN[t][n])[:8]}' for t in TE))
NC = {s: {t: sum(SN[s][n] for n in DN[t]) for t in TE} for s in students}
NC2 = {s: {t: sum(SN[s][n] for n in DN2[t]) for t in TE} for s in students}
for nm, sc in [('names>=1', NC), ('names>=2 (habitual)', NC2)]:
    colmean = {t: np.mean([sc[s][t] for s in students]) for t in TE}; colsd = {t: np.std([sc[s][t] for s in students]) + 1e-9 for t in TE}
    z = {s: {t: (sc[s][t] - colmean[t]) / colsd[t] for t in TE} for s in students}
    ev = evaluate(z); R[f'{nm}'] = ev
    pr(f'{nm}: total student hits over {len(students)} students = {sum(sum(v.values()) for v in sc.values())}; AUC on column-z-scored counts (any-cap key): {ev}')
pr('per public student counts (names>=1 | habitual), * = true teacher:')
for s in pub:
    tr = truth(s); pr(f'  {s[:8]}: ' + ', '.join(f'{"*" if t in tr else ""}{t} {NC[s][t]}|{NC2[s][t]}' for t in TE) + f'   hits: {sorted(n for t in TE for n in DN2[t] if SN[s][n])[:10]}')

json.dump({s: {t: round(main[s][t]['excess'], 4) for t in TE} for s in students}, open(f'{OUT}/agree_scores.json', 'w'), indent=1)
json.dump(dict(eval=R, coverage=cov, n_contested={c: len(v) for c, v in contested.items()}, n_distinctive={t: len(v) for t, v in DIST.items()},
               cells={f'{k[0]}|{k[1]}': v for k, v in TAB.items()}, sim=SIM, names=NC, names_habitual=NC2,
               answers=dict(teachers=TA, students=SA)), open(f'{OUT}/agree_detail.json', 'w'))
open(f'{OUT}/report_body.md', 'w').write('\n'.join(L) + '\n')
