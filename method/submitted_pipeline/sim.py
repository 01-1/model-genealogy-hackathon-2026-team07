"""Local replica of the inferred llmgenealogy scoring rule. See NOTES.md."""
import json, math, glob, os
CAPS=['reasoning','math','IF','agentic']; T=["large","beam","inkling","muse","ergo","maverick","large3","llama405","nemotron"]
EDGES=[6.25*2**k for k in range(9)]           # token RPS thresholds (M tokens)
W_TEACHER, W_CELL, W_TOKEN = 0.5/9, 0.3/36, 0.2/(36*9)
DEFAULT_VAR=625.0
# token RPS of a bare-probability cell, by truth bin (measured); other bins: lognormal(ln 95, 1.225) approx
BARE_C={(25,50):0.8503,(50,100):0.4362,(200,400):0.9361}
def Phi(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
def bare_c(y):
    for (lo,hi),v in BARE_C.items():
        if lo<y<=hi: return v
    F=[Phi((math.log(e)-4.555)/1.225) for e in EDGES]
    return sum((f-(1.0 if y<=e else 0.0))**2 for f,e in zip(F,EDGES))
def cell_parts(v):
    """-> (q, F or None). F = conditional token CDF at EDGES given presence."""
    if isinstance(v,(int,float)): return float(v), None
    m=float(v['mean']); s=math.sqrt(float(v.get('variance',DEFAULT_VAR)))
    if s<1e-9:
        q=1.0 if m>0 else (0.5 if m==0 else 0.0)
        return q, [1.0 if e>m else (0.5 if e==m else 0.0) for e in EDGES]
    q=Phi(m/s)
    if q<=1e-15: return 0.0, [1.0]*9
    return q, [min(1,max(0,(Phi((e-m)/s)-(1-q))/q)) for e in EDGES]
def rps(F,y): return sum((f-(1.0 if y<=e else 0.0))**2 for f,e in zip(F,EDGES))
def expand(pred):
    out={c:{t:0.0 for t in T} for c in CAPS}
    for k,v in pred.items():
        if k in T:
            for c in CAPS: out[c][k]=v
    for c in CAPS:
        for t,v in pred.get(c,{}).items(): out[c][t]=v
    return out
def student_loss(pred,key):
    g,tg=key['ground_truth'],key['token_ground_truth']; P=expand(pred)
    L=0.0
    for t in T:
        qs=[cell_parts(P[c][t])[0] for c in CAPS]
        yT=max(g[c][t] for c in CAPS); L+=W_TEACHER*(max(qs)-yT)**2
        for c in CAPS:
            q,F=cell_parts(P[c][t]); y=g[c][t]; L+=W_CELL*(q-y)**2
            if y: L+=W_TOKEN*(bare_c(tg[c][t]) if F is None else rps(F,tg[c][t]))
    return L
def score(sub,keys,family):
    """sub: {student_id: pred}; keys: {id: answer_key}; family: {id: family}."""
    from collections import Counter
    n=Counter(family[s] for s in sub)
    num=den=den_neg=0.0
    for s,p in sub.items():
        w=1.0/n[family[s]]; L=student_loss(p,keys[s]); L0=student_loss({},keys[s])
        num+=w*(L0-L); den+=w*L0; den_neg+=w*(1-L0)
    if den==0: return 100-100*(-num)/den_neg if den_neg else 100
    return 50+50*num/den if num>=0 else 50+50*num/den_neg
