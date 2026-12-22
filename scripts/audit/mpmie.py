"""Independent multilayer Mie (transfer of Riccati-Bessel amplitudes) in arbitrary precision (mpmath)."""
import mpmath as mp
import numpy as np
def rb(nmax, z):
    # psi_n(z)=z j_n(z), chi_n(z)=-z y_n(z), n=0..nmax, plus derivatives
    psi=[z*mp.sqrt(mp.pi/(2*z))*mp.besselj(n+mp.mpf(1)/2,z) for n in range(nmax+1)]
    chi=[-z*mp.sqrt(mp.pi/(2*z))*mp.bessely(n+mp.mpf(1)/2,z) for n in range(nmax+1)]
    dpsi=[mp.cos(z)]+[psi[n-1]-n*psi[n]/z for n in range(1,nmax+1)]
    dchi=[mp.sin(z)]+[chi[n-1]-n*chi[n]/z for n in range(1,nmax+1)]
    return psi,chi,dpsi,dchi
def coeffs(radii_nm, m, lam_nm, nmax, dps=40):
    mp.mp.dps=dps
    k=2*mp.pi/mp.mpf(lam_nm)
    L=len(radii_nm); m=[mp.mpc(complex(v)) for v in m]+[mp.mpc(1)]
    # amplitudes per mode in current layer: (A,B) for u = A psi(m k r) + B chi(m k r)
    Aa=[mp.mpf(1)]*(nmax+1); Ba=[mp.mpf(0)]*(nmax+1)
    Ab=[mp.mpf(1)]*(nmax+1); Bb=[mp.mpf(0)]*(nmax+1)
    for l in range(L):
        x=k*mp.mpf(radii_nm[l]); m1=m[l]; m2=m[l+1]
        p1,c1,dp1,dc1=rb(nmax,m1*x); p2,c2,dp2,dc2=rb(nmax,m2*x)
        for n in range(1,nmax+1):
            for kind in ('a','b'):
                A,B=(Aa[n],Ba[n]) if kind=='a' else (Ab[n],Bb[n])
                u1=A*p1[n]+B*c1[n]; du1=A*dp1[n]+B*dc1[n]
                # TM (a): u/m and du continuous ... chosen to reproduce Bohren-Huffman a_n,b_n
                if kind=="a": f=u1; g=du1*m2/m1   # TM: u and du/m continuous
                else:         f=u1; g=du1*m1/m2     # (b): u2=u1, m2 du2 = m1 du1
                # solve A2 p2 + B2 c2 = f ; A2 dp2 + B2 dc2 = g
                det=p2[n]*dc2[n]-c2[n]*dp2[n]
                A2=(f*dc2[n]-c2[n]*g)/det; B2=(p2[n]*g-f*dp2[n])/det
                if kind=='a': Aa[n],Ba[n]=A2,B2
                else: Ab[n],Bb[n]=A2,B2
    a=[Ba[n]/(Ba[n]+1j*Aa[n]) for n in range(1,nmax+1)]
    b=[Bb[n]/(Bb[n]+1j*Ab[n]) for n in range(1,nmax+1)]
    return np.array([complex(v) for v in a]), np.array([complex(v) for v in b])
