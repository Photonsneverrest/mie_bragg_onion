import numpy as np
from scattnlay import scattcoeffs
_cache={}
def pitau(nmax,theta):
    key=(len(theta),float(theta[1]-theta[0]) if len(theta)>1 else 0)
    nmax=900
    if key in _cache: return _cache[key]
    mu=np.cos(theta); P=np.zeros((nmax+1,len(theta))); T=np.zeros_like(P)
    P[1]=1.0
    if nmax>=2: P[2]=3*mu
    for n in range(3,nmax+1):
        P[n]=((2*n-1)*mu*P[n-1]-n*P[n-2])/(n-1)
    for n in range(1,nmax+1):
        T[n]=n*mu*P[n]-(n+1)*(P[n-1] if n>1 else 0)
    _cache[key]=(P,T); return P,T
def qfast(r,n,lam,theta):
    x=2*np.pi*r/lam
    terms,an,bn=scattcoeffs(x,n)
    an=np.asarray(an).ravel()[:terms]; bn=np.asarray(bn).ravel()[:terms]
    N=np.arange(1,terms+1); P,T=pitau(None,theta)
    c=(2*N+1)/(N*(N+1))
    S1=(c*an)@P[1:terms+1]+(c*bn)@T[1:terms+1]
    S2=(c*an)@T[1:terms+1]+(c*bn)@P[1:terms+1]
    xR=x[-1]
    qsca=2/xR**2*np.sum((2*N+1)*(abs(an)**2+abs(bn)**2))
    qext=2/xR**2*np.sum((2*N+1)*(an+bn).real)
    k=2*np.pi/lam; dcs=(abs(S1)**2+abs(S2)**2)/(2*k*k)/(np.pi*r[-1]**2)
    w=dcs*2*np.pi*np.sin(theta)
    b=theta>=np.pi/2-1e-12; f=theta<=np.pi/2+1e-12
    return np.trapezoid(w[b],theta[b]), np.trapezoid(w[f],theta[f]), qsca, qext-qsca, qext
