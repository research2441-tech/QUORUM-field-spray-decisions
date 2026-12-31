"""Comparison rules. Every rule sees the same random stops; decision 1 treat, -1 do not treat, 0 undecided."""
import numpy as np
from math import lgamma
from numba import njit

@njit(cache=True)
def bet_seq(Z, tau, alpha, lo, hi, scale):
    """plug-in betting e-processes for a bounded stream with predictable bounds [lo,hi]"""
    n=0; zs=0.0; zz=0.0; lT=0.0; lN=0.0; cT=1/(tau-lo); cN=1/(hi-tau); th=np.log(1/alpha)
    for j in range(Z.size):
        mu=(zs+2*tau)/(n+2.0); var=max(1e-3,(zz+2*(0.02+tau*tau))/(n+2.0)-mu*mu); d=mu-tau; e=d/(var+d*d)
        lT+=np.log1p(min(scale*cT,max(0.0,e))*(Z[j]-tau)); lN+=np.log1p(-min(scale*cN,max(0.0,-e))*(Z[j]-tau))
        n+=1; zs+=Z[j]; zz+=Z[j]**2
        if lT>=th: return 1,j+1
        if lN>=th: return -1,j+1
    return 0,Z.size

@njit(cache=True)
def leaf_ppev(Y,G,tau,alpha,seed,scale):
    """prediction-powered e-values with the leaf as the unit and Bernoulli(1/m) audits"""
    np.random.seed(seed); J,m=Y.shape; q=1.0/m; n=0;zs=0.0;zz=0.0;lT=0.0;lN=0.0;th=np.log(1/alpha);mk=0
    # range condition  q >= 1-a/b  for e(y)=1+eta(y-tau)
    capT=q/(1-q*(1-tau)) if q<1 else 1/tau; capT=min(capT,1/tau)
    capN=q/(1-q*tau); capN=min(capN,1/(1-tau))
    for j in range(J):
        for i in range(m):
            mu=(zs+2*tau)/(n+2.0); var=max(1e-3,(zz+2*(0.02+tau*tau))/(n+2.0)-mu*mu); d=mu-tau; e=d/(var+d*d)
            z=G[j,i]
            if np.random.random()<q: z+=(Y[j,i]-G[j,i])/q; mk+=1
            lT+=np.log(max(1e-12,1+min(scale*capT,max(0.0,e))*(z-tau))); lN+=np.log(max(1e-12,1-min(scale*capN,max(0.0,-e))*(z-tau)))
            n+=1; zs+=z; zz+=z*z
        if lT>=th: return 1,j+1,mk
        if lN>=th: return -1,j+1,mk
    return 0,J,mk

@njit(cache=True)
def leaf_unit_masks(Y,tau,alpha,scale):
    """every leaf masked and treated as an independent observation (ignores stops)"""
    J,m=Y.shape; n=0;zs=0.0;zz=0.0;lT=0.0;lN=0.0;th=np.log(1/alpha)
    for j in range(J):
        for i in range(m):
            mu=(zs+2*tau)/(n+2.0); var=max(1e-3,(zz+2*(0.02+tau*tau))/(n+2.0)-mu*mu); d=mu-tau; e=d/(var+d*d); z=Y[j,i]
            lT+=np.log1p(min(scale/tau,max(0.0,e))*(z-tau)); lN+=np.log1p(-min(scale/(1-tau),max(0.0,-e))*(z-tau))
            n+=1; zs+=z; zz+=z*z
        if lT>=th: return 1,j+1
        if lN>=th: return -1,j+1
    return 0,J

@njit(cache=True)
def crppi(ys,gs,gb,tau,z,mode,rho2,alpha,start,fixed):
    """cluster-robust PPI++ on one random audited leaf per stop.
    mode 0: fixed n; 1: interval re-read after each stop; 2: asymptotic confidence sequence"""
    J=ys.size; sy=0.0;sd=0.0;syy=0.0;sdd=0.0;syd=0.0
    for j in range(J):
        d=gs[j]-gb[j]; y=ys[j]; sy+=y;sd+=d;syy+=y*y;sdd+=d*d;syd+=y*d; n=j+1
        if n<start or (mode==0 and n<fixed): continue
        vd=sdd/n-(sd/n)**2; lam=0.0 if vd<1e-9 else min(1.0,max(0.0,(syd/n-sy*sd/n/n)/vd))
        mu=sy/n-lam*sd/n; vy=syy/n-(sy/n)**2; c=syd/n-sy*sd/n/n; v=max(1e-6,(vy-2*lam*c+lam*lam*vd)*n/(n-1))
        if mode<2: w=z*np.sqrt(v/n)
        else: w=np.sqrt(v)*np.sqrt(2*(n*rho2+1)/(n*n*rho2)*np.log(1+np.sqrt(n*rho2+1)/(2*alpha)))
        if mu-w>tau: return 1,n
        if mu+w<tau: return -1,n
        if mode==0: return 0,n
    return 0,J

def bb_table(m,p0,p1,rho):
    """log likelihood ratio increments of the beta-binomial for incidence p1 against p0"""
    def lp(x,p):
        a=p*(1-rho)/rho; b=(1-p)*(1-rho)/rho
        return lgamma(x+a)+lgamma(m-x+b)-lgamma(m+a+b)-lgamma(a)-lgamma(b)+lgamma(a+b)
    return np.array([lp(x,p1)-lp(x,p0) for x in range(m+1)])

@njit(cache=True)
def bb_sprt(X,T,alpha):
    s=0.0; up=np.log((1-alpha)/alpha)
    for j in range(X.size):
        s+=T[X[j]]
        if s>=up: return 1,j+1
        if s<=-up: return -1,j+1
    return 0,X.size
