import numpy as np
from scattnlay import scattnlay
from core import stack, qs, TH
def cheap(r,n,lam):
    o=scattnlay(2*np.pi*r/lam, n, np.array([]))
    return np.array([o[2],o[3],o[4]])  # qsca,qabs,qbk
def detect(r,n,lam,delta=1e-4,lossless=True):
    a=cheap(r,n,lam); m=cheap(r,n,lam-delta); p=cheap(r,n,lam+delta); nb=(m+p)/2
    dev=max(abs(a[0]-nb[0])/abs(nb[0]), abs(a[2]-nb[2])/max(abs(nb[2]),1e-3))
    bad = dev>1e-4 or (lossless and abs(a[1])>1e-8)
    return bad, a, dev
def recover(r,n,lam,delta=1e-4):
    m=np.array(qs(r,n,lam-delta)); p=np.array(qs(r,n,lam+delta)); return (m+p)/2, abs(m[0]-p[0])
