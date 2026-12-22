import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys,time; sys.path.insert(0,'/home/user/audit')
import numpy as np
from mpmie import coeffs
from core import stack, TH
from fast import pitau
from scattnlay import scattcoeffs
def q_from(an,bn,r,lam):
    N=np.arange(1,len(an)+1); P,T=pitau(None,TH); c=(2*N+1)/(N*(N+1))
    S1=(c*an)@P[1:len(an)+1]+(c*bn)@T[1:len(an)+1]; S2=(c*an)@T[1:len(an)+1]+(c*bn)@P[1:len(an)+1]
    x=2*np.pi*r[-1]/lam; k=2*np.pi/lam
    dcs=(abs(S1)**2+abs(S2)**2)/(2*k*k)/(np.pi*r[-1]**2); w=dcs*2*np.pi*np.sin(TH); b=TH>=np.pi/2
    qsca=2/x**2*np.sum((2*N+1)*(abs(an)**2+abs(bn)**2)); qext=2/x**2*np.sum((2*N+1)*(an+bn).real)
    return dict(qback=np.trapezoid(w[b],TH[b]),qsca=qsca,qabs=qext-qsca)
def _main():
  cases=[(int(a),float(b)) for a,b in (s.split(':') for s in sys.argv[1:])]
  for h,lam in cases:
      r,n=stack(h,120,1.55,1.0,470)
      t,a,b=scattcoeffs(2*np.pi*r/lam,n); a=np.ravel(a)[:t]; b=np.ravel(b)[:t]
      t0=time.time(); am,bm=coeffs(list(r),list(n),lam,t+20,dps=40); dt=time.time()-t0
      print(f'h={h} lam={lam} scattnlay',q_from(a,b,r,lam),' mpmath(nmax=%d)'%(t+20),q_from(am,bm,r,lam),' max|da|=%.2e'%np.max(abs(a-am[:t])),' %.0fs'%dt,flush=True)

if __name__=='__main__': _main()