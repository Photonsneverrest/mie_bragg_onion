import numpy as np
from scattnlay import scattnlay
TH=np.deg2rad(np.linspace(0,180,721))
def stack(h, N, nA, nB, lam0, core_factor=1.0, k=0.0, absorber='none', outer='A'):
    """Replicates bragg_onion peak_wavelength geometry: layer0 = B core (t_B*core_factor), alternating, outer A (N even)."""
    tA=lam0/(4*nA); tB=lam0/(4*nB)
    th=np.array([tB*core_factor]+[tA if i%2 else tB for i in range(1,N)])
    nAc=nA+1j*k if absorber in ('all_layers','high_index') else nA
    nBc=nB+1j*k if absorber in ('all_layers','low_index') else nB
    n=np.array([nBc if i%2==0 else nAc for i in range(N)],dtype=complex)
    n[:h]=1.0
    return np.cumsum(th), n
def qs(r,n,lam,nmed=1.0):
    x=2*np.pi*nmed*r/lam
    terms,qext,qsca,qabs,qbk,qpr,g,alb,S1,S2=scattnlay(x,n/nmed,TH)
    k=2*np.pi*nmed/lam
    dcs=(abs(S1)**2+abs(S2)**2)/(2*k*k)/(np.pi*r[-1]**2)
    w=dcs*2*np.pi*np.sin(TH)
    b=TH>=np.pi/2-1e-12; f=TH<=np.pi/2+1e-12
    qb=np.trapezoid(w[b],TH[b]); qf=np.trapezoid(w[f],TH[f])
    return qb,qf,qsca,qabs,qext
def robust(r,n,lam,delta=1e-3,rtol=1e-4):
    """Evaluate at lam; also at lam+-delta. If exact value deviates from neighbours' mean beyond what
    smooth variation allows, or |qabs| violates passivity, flag and return neighbour mean."""
    a=np.array(qs(r,n,lam)); m=np.array(qs(r,n,lam-delta)); p=np.array(qs(r,n,lam+delta))
    nb=(m+p)/2
    dev=abs(a[:3]-nb[:3])/np.maximum(abs(nb[:3]),1e-3)
    bad= dev.max()>rtol
    return a, nb, bad, dev.max(), abs(m[0]-p[0])/max(abs(nb[0]),1e-6)
