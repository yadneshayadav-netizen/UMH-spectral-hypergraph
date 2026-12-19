import numpy as np
rows=['Ncut-RAG','COL','MS','DEEP','LapAvg-tuned','UMH-tuned','LapAvg-CV','UMH-CV','UMH-tuned-g','CoReg-COL+MS','FH','UMH+DEEP']
lab={'Ncut-RAG':'Ncut-RAG~\\cite{shi2000}','UMH-tuned-g':'UMH-tuned-g (pairwise)','CoReg-COL+MS':'CoReg, COL+MS~\\cite{kumar2011}','FH':'FH~\\cite{felzenszwalb2004}','UMH+DEEP':'UMH-tuned + DEEP'}
ds=[np.load(f'./results/v3_{d}.npz') for d in ('weiz1','weiz2')]
vals={}
for r in rows:
    v=[]
    for d in ds:
        a=d['arr'][:,list(d['methods']).index(r)]; mk=np.nanmean(a,0)
        v+= [mk[:,0].max(), mk[:,1].min(), mk[:,2].max(), mk[:,3].max()]
    vals[r]=v
best=[ (min if j%4==1 else max)(vals[r][j] for r in rows) for j in range(8)]
for r in rows:
    cells=[(f'\\textbf{{{x:.3f}}}' if abs(x-best[j])<5e-4 else f'{x:.3f}') for j,x in enumerate(vals[r])]
    print(f"{lab.get(r,r):26s} & "+' & '.join(cells)+'\\\\')
