#!/usr/bin/env python3
"""Checks the orbital-relaxed 1-RDM (CC_RELAXED_1RDM) of a NON_RELATIVISTIC UCCSD run against PySCF.

usage: check_relaxed_1rdm_pyscf.py <name> "<pyscf atom string, Angstrom>" <pyscf basis> <n frozen spatial orbitals> <dm1 files...>
  <name>_GAU.basis and the given <...>_GAU.dm1 files (unrelaxed <name>_GAU.dm1, relaxed <name>_relaxed_GAU.dm1) are read; the z
  dipole sum_{mu nu} gamma_{mu nu} <mu|z|nu> over the normalized primitives is printed for each, next to the exact relaxed value
  dE/dF of PySCF's RHF+CCSD in a finite field F along z (HF reconverged in the field; Richardson-extrapolated to F -> 0).
  Orient the molecule so that the dipole is along z. Water, cc-pVDZ: relaxed agrees to ~1e-9, unrelaxed is ~2e-3 away.
"""
import sys, numpy as np, struct
from math import gamma as G, exp, pi, sqrt
from pyscf import gto, scf, cc

def fd(atoms, basis, nfrozen, F=2e-4, cart=False):
    out=[]
    for sgn in (+1,-1):
        mol=gto.M(atom=atoms, basis=basis, unit='Angstrom', cart=cart, verbose=0)
        z=mol.intor('int1e_r')[2]
        mf=scf.RHF(mol); h0=mf.get_hcore()
        mf.get_hcore=lambda *a, h0=h0, z=z, s=sgn: h0 + s*F*z
        mf.conv_tol=1e-13; mf.kernel()
        mc=cc.CCSD(mf); mc.frozen=nfrozen; mc.conv_tol=1e-12; mc.conv_tol_normt=1e-10; mc.kernel()
        out.append(mc.e_tot)
    return (out[0]-out[1])/(2*F)

def moment1d(la,lb,k,A,B,C,a,b):
    p=a+b; P=(a*A+b*B)/p; K=exp(-a*b/p*(A-B)**2)
    poly=np.poly1d([1.0])
    for l,X in ((la,A),(lb,B),(k,C)):
        for _ in range(l): poly=poly*np.poly1d([1.0,P-X])
    c=poly.coeffs[::-1]; s=0.0
    for m,cm in enumerate(c):
        if m%2==0: s+=cm*G((m+1)/2)/p**((m+1)/2)
    return K*s

def norm(a,lx,ly,lz):
    from math import factorial
    df=lambda n: 1.0 if n<=0 else np.prod(np.arange(n,0,-2,dtype=float))
    l=lx+ly+lz
    return (2*a/pi)**0.75*(4*a)**(0.5*l)/sqrt(df(2*lx-1)*df(2*ly-1)*df(2*lz-1))

def zexp(prefix):
    prim=[]
    for ln in open(prefix+'_GAU.basis'):
        if ln.startswith('#') or not ln.strip(): continue
        t=ln.split(); prim.append((float(t[1]),float(t[2]),float(t[3]),float(t[4]),int(t[5]),int(t[6]),int(t[7])))
    return prim

def readdm1(path,n):
    g=np.zeros((n,n)); b=open(path,'rb').read(); o=0
    while o<len(b):
        ln=struct.unpack_from('<i',b,o)[0]; mu,la=struct.unpack_from('<ii',b,o+4); v=struct.unpack_from('<d',b,o+12)[0]; o+=ln+8
        if mu==0: break
        g[mu-1,la-1]=v; g[la-1,mu-1]=v
    return g

def zmat(prim):
    n=len(prim); Z=np.zeros((n,n))
    for i,(ax,ay,az,a,lx,ly,lz) in enumerate(prim):
        for j,(bx,by,bz,b,mx,my,mz) in enumerate(prim):
            s=lambda la,lb,A,B,k: moment1d(la,lb,k,A,B,0.0,a,b)
            Z[i,j]=norm(a,lx,ly,lz)*norm(b,mx,my,mz)*s(lx,mx,ax,bx,0)*s(ly,my,ay,by,0)*s(lz,mz,az,bz,1)
    return Z

if __name__=='__main__':
    prefix=sys.argv[1]; atoms=sys.argv[2]; basis=sys.argv[3]; nfroz=int(sys.argv[4])
    prim=zexp(prefix); Z=zmat(prim); n=len(prim)
    d1=fd(atoms,basis,nfroz or None,F=2e-4); d2=fd(atoms,basis,nfroz or None,F=1e-4); print('FD relaxed <z> (PySCF CCSD in field, Richardson):', (4*d2-d1)/3, ' raw', d1, d2)
    for name in sys.argv[5:]:
        g=readdm1(name,n); print(name, ' sum g.Z =', np.sum(g*Z))
