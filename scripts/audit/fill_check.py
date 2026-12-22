import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys; sys.path.insert(0,'/home/user/audit')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from core import TH
from fast import qfast
from predict import singular_wavelengths
sys.path.insert(0,'/home/user/mie_bragg_onion/src')
from bragg_onion.spectrum_colour_props import compute_color_properties
WL=np.arange(380,781,1.0)
def geom(nf,kf):
    tA=470/(4*1.55); tB=470/4
    th=np.array([tB]+[tA if i%2 else tB for i in range(1,120)])
    n=np.array([1.0 if i%2==0 else 1.55 for i in range(120)],dtype=complex); n[:110]=nf+1j*kf
    return np.cumsum(th), n
def spec(nf,kf,mode):
    r,n=geom(nf,kf); qb=[];qf=[]
    sing=set(singular_wavelengths(r,n,WL))
    for l in WL:
        if mode=='exact' or (mode=='pred' and l not in sing): o=qfast(r,n,l,TH)
        else:
            a=qfast(r,n,l-1e-4,TH); b=qfast(r,n,l+1e-4,TH); o=[(a[i]+b[i])/2 for i in range(4)]
        qb.append(o[0]); qf.append(o[1])
    return np.array(qb),np.array(qf),sorted(sing)
def lab(q):
    r=compute_color_properties(WL,q,normalize_input=False)
    out={}
    for v in r.values():
        if isinstance(v,dict): out.update(v)
    return np.array([out['L'],out['a'],out['b']])
cases=[('air',1.0,0.0),('i',1.2,0.0005),('ii',1.2,0.001),('iii',1.33,0.001),('strong',1.2,0.02)]
res={}
for mode in ():
    S={c:spec(nf,kf,mode) for c,nf,kf in cases}
    qb0,qf0,sing=S['air']
    if mode=='exact': print('singular wavelengths (air hollow):',sing)
    i434=np.where(WL==434)[0][0]; print(mode,'air backward max at',WL[np.argmax(qb0)])
    for c,nf,kf in cases[1:]:
        qb,qf,_=S[c]
        res[(mode,c)]=dict(R_B434=qb[i434]/qb0[i434], A_F434_dB=-10*np.log10(qf[i434]/qf0[i434]),
            Rb_int=np.trapezoid(qb,WL)/np.trapezoid(qb0,WL), Rf_int=np.trapezoid(qf,WL)/np.trapezoid(qf0,WL),
            A_F_vis_dB=-10*np.log10(np.trapezoid(qf,WL)/np.trapezoid(qf0,WL)),
            dE76=float(np.linalg.norm(lab(qb)-lab(qb0))),
            R_B470=qb[WL==470][0]/qb0[WL==470][0])
pass

# --- variants for dE definition
from bragg_onion.spectrum_colour_props import compute_color_properties as ccp
def lab2(q,**kw):
    r=ccp(WL,q,**kw); out={}
    for v in r.values():
        if isinstance(v,dict): out.update(v)
    return np.array([out['L'],out['a'],out['b']])
S={c:spec(nf,kf,'pred') for c,nf,kf in cases}
for name,kw in [('raw',{}),('norm_max',dict(normalize_input=True,normalization='max')),('norm_sum',dict(normalize_input=True,normalization='sum'))]:
    print(name,[round(float(np.linalg.norm(lab2(S[c][0],**kw)-lab2(S['air'][0],**kw))),3) for c in ['i','ii','iii','strong']])
