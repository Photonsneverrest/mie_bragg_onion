import sys; sys.path.insert(0,'/home/user/audit')
import core
from core2 import *
from colourm import metrics
import numpy as np, pandas as pd
r,n=stack(0,104,1.248,1.0,850)
st=pd.read_csv('best_case_0850nm_721theta.csv'); b=st[st.direction=='backward'].copy(); b['w']=b.wavelength_nm.round()
b=b[(b.w>=380)&(b.w<=780)].sort_values('w')
q=b.q_collected.to_numpy().copy(); wl=b.w.to_numpy(); fl=[]
for i,lam in enumerate(wl):
    bad,a,dev=detect(r,n,lam)
    if bad or abs(b.qabs.iloc[i])>1e-6:
        nb,sp=recover(r,n,lam); fl.append((lam,b.q_collected.iloc[i],nb[0],nb[3])); q[i]=nb[0]
print('flagged & recovered (lam, stored, recovered, qabs_rec):'); [print(f) for f in fl]
print('stored', metrics(wl,b.q_collected.to_numpy()))
print('corrected', metrics(wl,q))
pd.DataFrame(dict(wl=wl,q_stored=b.q_collected.to_numpy(),q_corr=q)).to_csv('850_corrected_721.csv',index=False)
# fine scan cheap Qbk/Qsca 600-650 at 0.05nm
fine=[]
for lam in np.arange(600,650,0.05):
    o=cheap(r,n,lam*(1+1e-9)); fine.append((lam,*o))
f=np.array(fine); print('fine 600-650: Qsca range',f[:,1].min(),f[:,1].max(),'max|Qabs|',abs(f[:,2]).max(),'Qbk max',f[:,3].max())
