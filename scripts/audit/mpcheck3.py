import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys,time; sys.path.insert(0,'/home/user/audit')
import numpy as np
from mpmie import coeffs
from predict import layers
from mpcheck import q_from
from scattnlay import scattcoeffs
for lam0,nA,N,lam in [(580,1.129,240,496.0003),(470,1.55,240,415.0003)]:
    r,n=layers(lam0,N,nA,1.0,0,'none')
    t,a,b=scattcoeffs(2*np.pi*r/lam,n); a=np.ravel(a)[:t]; b=np.ravel(b)[:t]
    am,bm=coeffs(list(r),list(n),lam,t+20,dps=40)
    print(lam0,N,lam,'scattnlay',q_from(a,b,r,lam),'mpmath',q_from(am,bm,r,lam),'max|da| %.2e'%np.max(abs(a-am[:t])),flush=True)
