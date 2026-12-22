import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/audit')
from core import stack, TH
from core2 import cheap
from fast import qfast
from predict import singular_wavelengths
from multiprocessing import Pool
WL=np.arange(380,781,1.0)
DES={470:(1.55,1.0,470.,list(range(0,121))),580:(1.129,1.0,580.,list(range(0,121,2)))}
def job(arg):
    d,h=arg; nA,nB,l0,_=DES[d]
    r,n=stack(h,120,nA,nB,l0)
    sing=set(singular_wavelengths(r,n,WL))
    rows=[]
    for lam in WL:
        e=qfast(r,n,lam,TH)
        m=qfast(r,n,lam-1e-4,TH); p=qfast(r,n,lam+1e-4,TH)
        rows.append(dict(design_nm=d,hollow_layers=h,wavelength_nm=lam,predicted_singular=lam in sing,
            qb_exact=e[0],qf_exact=e[1],qsca_exact=e[2],qabs_exact=e[3],
            qb_rec=(m[0]+p[0])/2,qf_rec=(m[1]+p[1])/2,qsca_rec=(m[2]+p[2])/2,qabs_rec=(m[3]+p[3])/2,
            qb_spread=abs(m[0]-p[0])))
    return pd.DataFrame(rows)
if __name__=='__main__':
    args=[(d,h) for d in (470,580) for h in DES[d][3]]
    out=[]
    with Pool(3) as p:
        for i,df in enumerate(p.imap(job,args)):
            out.append(df); print(i,flush=True)
    out=pd.concat(out); out.to_csv('/home/user/audit/recalc_hollowing.csv.gz',index=False)
    print('done',out.shape,flush=True)
