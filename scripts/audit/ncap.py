import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys; sys.path.insert(0,'/home/user/audit')
import numpy as np, pandas as pd
from fast import qfast
from predict import layers
from colourm import metrics
from multiprocessing import Pool
TH=np.deg2rad(np.linspace(0,180,181)); WL=np.arange(380,781,1.0)
def job(a):
    lam0,nA,k,loc,N=a
    r,n=layers(lam0,N,nA,1.0,k,loc)
    q=[];qa=[]
    for l in WL:
        o=[qfast(r,n,l*(1+s),TH) for s in (-2.3e-7,2.3e-7)]
        q.append((o[0][0]+o[1][0])/2); qa.append(max(abs(o[0][3]),abs(o[1][3])))
    m=metrics(WL,np.array(q)); m.update(lam0=lam0,N=N,max_abs_qabs=max(qa) if k==0 else np.nan,D_um=2*r[-1]/1000)
    return m
if __name__=='__main__':
    args=[(lam0,nA,k,loc,N) for (lam0,nA,k,loc) in [(580,1.129,0,'none'),(540,1.1885,0,'none'),(470,1.5455,0.003486,'all_layers')] for N in (60,80,100,120,140,160,200,240)]
    with Pool(3) as p: res=p.map(job,args)
    d=pd.DataFrame(res); d.to_csv('ncap.csv',index=False); print(d[['lam0','N','D_um','eta_C','eta_L','d_opt','lam_max','qmax','max_abs_qabs']].to_string())
