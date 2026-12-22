import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys; sys.path.insert(0,'/home/user/audit')
import numpy as np, pandas as pd
from fast import qfast
from predict import layers, singular_wavelengths
from core import stack
from colourm import metrics
from multiprocessing import Pool
WL=np.arange(380,781,1.0)
def spectra(r,n,nth):
    th=np.deg2rad(np.linspace(0,180,nth)); sing=set(singular_wavelengths(r,n,WL)); qb=[]; qf=[]
    for l in WL:
        if l in sing:
            a=qfast(r,n,l-1e-4,th); b=qfast(r,n,l+1e-4,th); o=[(a[i]+b[i])/2 for i in range(2)]
        else: o=qfast(r,n,l,th)
        qb.append(o[0]); qf.append(o[1])
    return np.array(qb),np.array(qf)
def job(c):
    name,r,n=c; out=[]
    for nth in (91,181,361,721,1441):
        qb,qf=spectra(r,n,nth); m=metrics(WL,qb)
        out.append(dict(case=name,n_theta=nth,eta_C=m['eta_C'],eta_L=m['eta_L'],d_opt=m['d_opt'],lam_max=m['lam_max'],back_int=np.trapezoid(qb,WL),fwd_int=np.trapezoid(qf,WL)))
    return out
if __name__=='__main__':
    P=pd.read_csv('/home/user/mie_bragg_onion/data/paper/ideal_optima/ideal_optima_parameters.csv')
    cases=[]
    for _,p in P.iterrows():
        r,n=layers(p.design_peak_wavelength_nm,int(p.n_layers),p.n_A,p.n_B,p.k,p.absorber_location); cases.append((f'opt{int(p.design_peak_wavelength_nm)}',r,n))
    for d,(nA,l0) in {470:(1.55,470.),580:(1.129,580.)}.items():
        for remA in (60,13,5,4,2):
            r,n=stack(120-2*remA,120,nA,1.0,l0); cases.append((f'hollow{d}_rem{remA}',r,n))
    with Pool(4) as p: res=sum(p.map(job,cases),[])
    d=pd.DataFrame(res); d.to_csv('angular_convergence.csv',index=False)
    print(d.round(4).to_string())
