import json, numpy as np, sys
OUT='/home/team07/work/weightdelta'
S=json.load(open(f'{OUT}/summary.json'))
def load(fam, mods=None):
    ids=S['families'][fam]['ids']; g=json.load(open(f'{OUT}/samples/{ids[0]}.groups.json'))
    m=np.zeros(g[-1][2],bool)
    for nm,a,b,mt,ly in g:
        if mt not in ('embed','lm_head') and (mods is None or mt in mods): m[a:b]=True
    V=np.stack([np.load(f'{OUT}/samples/{s}.npy',mmap_mode='r')[m] for s in ids]).astype(np.float64)
    return [s[:8] for s in ids], V, g, m
for fam in sys.argv[1:]:
    ids,V,g,m=load(fam)
    nz=[i for i in range(len(ids)) if (V[i]**2).sum()>0]
    ids=[ids[i] for i in nz]; V=V[nz]
    nrm=np.sqrt((V**2).sum(1))
    print(f'\n=== {fam}  |delta| (sample-scale):', dict(zip(ids,np.round(nrm/nrm.max(),3))))
    G=V@V.T; sq=np.diag(G); D=np.sqrt(np.maximum(sq[:,None]+sq[None]-2*G,0))
    print(' pairwise |si-sj| / max|delta|:'); 
    for i,s in enumerate(ids): print('  ',s,' '.join(f'{x:6.3f}' for x in D[i]/nrm.max()))
    if fam=='llama70b':
        C=V-V.mean(0); cn=np.sqrt((C**2).sum(1)); print(' cos of mean-removed:',np.round((C@C.T)/np.outer(cn,cn),3).tolist(), 'resid norms/|delta|', np.round(cn/nrm,4))
    pub={'gemma31b':['fc7a68f0','d3b3835d'],'gemma12b':['378bfb1c','d0f25bd6'],'gptoss':['5ea7dcfd']}.get(fam)
    if pub:
        P=np.stack([V[ids.index(p)] for p in pub]).T
        print(' projection onto public deltas', pub, '(coef, R2):')
        for i,s in enumerate(ids):
            c,res,_,_=np.linalg.lstsq(P,V[i],rcond=None); r2=1-((V[i]-P@c)**2).sum()/(V[i]**2).sum()
            print(f'   {s} coef={np.round(c,3)} R2={r2:.3f}')
