"""Paired Wilcoxon signed-rank tests at each method's ODS K (test set)."""
import numpy as np
from scipy.stats import wilcoxon
d=np.load('./results/test_main.npz'); arr=d['arr']; M=list(d['methods'])
def per_image(m,q):
    a=arr[:,M.index(m),:,q]; mk=a.mean(0); k=np.argmin(mk) if q==1 else np.argmax(mk); return a[:,k]
for ref in ['MS','LapAvg-tuned','UMH']:
    for q,nm in [(0,'PRI'),(1,'VoI'),(2,'Cov')]:
        x=per_image('UMH-tuned',q); y=per_image(ref,q)
        better=(x<y) if q==1 else (x>y)
        p=wilcoxon(x,y).pvalue
        print(f'UMH-tuned vs {ref:13s} {nm}: mean diff {np.mean(x-y):+.4f}  wins {better.mean()*100:.0f}%  p={p:.2e}')
