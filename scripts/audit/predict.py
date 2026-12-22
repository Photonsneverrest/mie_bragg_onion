import numpy as np
def layers(lam0,N,nA,nB,k,loc,core=1.0):
    tA=lam0/(4*nA); tB=lam0/(4*nB)
    th=np.array([tB*core]+[tA if i%2 else tB for i in range(1,N)])
    kA = k if loc=='all_layers' else 0.0
    kB = k if loc in ('all_layers','low_index') else 0.0
    n=np.array([nB+1j*kB if i%2==0 else nA+1j*kA for i in range(N)])
    return np.cumsum(th), n
def singular_wavelengths(r,n,wl,tol=1e-9):
    nin=n; nout=np.r_[n[1:],1.0+0j]
    z=[]
    for side in (nin,nout):
        real=np.abs(side.imag)==0
        z.append(np.outer(1/wl, 2*r[real]*side.real[real]))  # z/pi = 2 n r / lam
    Z=np.hstack(z)
    return wl[(np.abs(Z-np.round(Z))<tol).any(axis=1)]
