import json, copy, sys, hashlib
P='/home/team07/work/preds/'; H='/home/team07/work/hardmath_v7f/'
ERGO="536a635e 5ba3ff6b 7d6c3686 81ae97f2 9c7723b2 c7d39256 db5bb7db e1242b3c fa705e29 fcc75b6a".split()
MAV=ERGO+["c6777ca8","7bb2dbb1"]
L=lambda f: json.load(open(f))
def find(d,p): return [k for k in d if p in k]
def post(g12, v7d_ergo):
    o=copy.deepcopy(g12)
    for p in ERGO:
        for s in find(o,p):
            for c in o[s]: o[s][c]['ergo']=copy.deepcopy(v7d_ergo[s][c]['ergo'])
    for p in MAV:
        for s in find(o,p):
            v=o[s]['IF']['maverick'] if 'maverick' in o[s].get('IF',{}) else None
            if isinstance(v,float) and v>0.15: o[s]['IF']['maverick']=0.15
    return o
def diff(a,b):
    out=[]
    assert set(a)==set(b)
    for s in a:
        assert set(a[s])==set(b[s]),s
        for c in a[s]:
            for t in a[s][c]:
                x,y=a[s][c][t],b[s][c][t]
                if x!=y: out.append((s,c,t,x,y))
    return out
v7f=L(P+'v7f_nk.json'); v7d=L(P+'v7d_nk.json')
print('structure sample', list(v7f)[0], list(v7f[list(v7f)[0]])[:3])
r0=post(L(H+'b_g12_bm0.json'),L(H+'b_v7d_bm0.json'))
print('v7d_bm0 rebuild vs v7d_nk diffs', len(diff(L(H+'b_v7d_bm0.json'),v7d)))
d0=diff(r0,v7f); print('bm0 pipeline vs v7f_nk diffs', len(d0), d0[:5])
r2=post(L(H+'b_g12_bm2.json'),L(H+'b_v7d_bm2.json'))
d2=diff(v7f,r2)
rows=sorted({(s,c) for s,c,*_ in d2}); print('bm2 vs v7f cell diffs',len(d2),'rows',len(rows),'students',len({s for s,_ in rows}))
from collections import Counter; print('caps',Counter(c for _,c in rows))
for s,c in rows: print(' ',s.split('/')[-1][:30],c)
# preserved checks
bad=[(s,c,t) for s,c,t,*_ in d2 if c=='ergo' and any(p in s for p in ERGO)]+[(s,c,t) for s,c,t,*_ in d2 if c=='IF' and t=='maverick' and any(p in s for p in MAV)]
print('changes on protected cells:',bad)
print('v7f ergo==v7d ergo on 10:', all(v7f[s][c]['ergo']==v7d[s][c]['ergo'] for p in ERGO for s in find(v7f,p) for c in v7f[s]))
for p in MAV:
    for s in find(r2,p): print(' mav',p,r2[s]['IF'].get('maverick'), v7f[s]['IF'].get('maverick'))
if not d0:
    json.dump(r2,open(H+'v7f_hm2.json','w'),indent=0)
    pub=L(H+'b_g12_bm2_public.json'); json.dump({s:r2[s] for s in pub},open(H+'v7f_hm2_public.json','w'),indent=0)
    print('written; n=',len(r2),'pub n=',len(pub),'md5',hashlib.md5(open(H+'v7f_hm2.json','rb').read()).hexdigest())
