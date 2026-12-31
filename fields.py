"""Replay fields: real plot x leaf severity records with the measured errors of trained segmenters."""
import numpy as np,pandas as pd,glob
from scipy.optimize import brentq
from numba import njit
def load_karisto(which):
    d=pd.read_csv('data/karisto/Output_c1_c3.csv'); d['Picture']=d.Picture.astype(str)
    x=d.Picture.str.extract(r'^(c\d)_sn(\d+)_(\d+)$'); d['c'],d['sn']=x[0],x[1]; d=d[(d.c==which)&d.PLACL.notna()]
    return [g.PLACL.values/100 for _,g in d.groupby('sn') if len(g)>=10]
def load_durum():
    """plot x leaf-layer groups; uninfected leaves enter as zeros in the recorded incidence proportion"""
    P=[];I=[]
    for f in sorted(glob.glob('data/durum/out/20*_Output_final_flag*.xls')):
        t=pd.read_excel(f); yr=int(f.split('/')[-1][:4])
        for k,g in t[t.PLACL.notna()].groupby(['treatment','replicate','leafLayer']):
            y=np.clip(g.PLACL.values/100,0,1); inc=float(np.clip(g.incidence.mean(),.05,1)); z=int(round(len(y)*(1-inc)/inc))
            if len(y)+z>=10: P.append(np.r_[y,np.zeros(z)]); I.append((yr,)+k)
    return P,I
def pad(plots):
    n=np.array([len(p) for p in plots]); A=np.full((len(plots),n.max()),np.nan)
    for i,p in enumerate(plots): A[i,:len(p)]=p
    return A,n
def tilt(mu,th):
    c=mu.mean(); w=lambda t:(lambda e:e/e.sum())(np.exp(np.clip(t*(mu-c),-600,600)))
    return w(brentq(lambda t:(w(t)*mu).sum()-th,-400,400))
@njit(cache=True)
def gen(A,n,cw,R,J,m,by,bg,ptr,seed,near):
    """by,bg: error bank sorted by y inside each group; ptr: group boundaries. One group per stop."""
    np.random.seed(seed); Y=np.empty((R,J,m)); G=np.empty((R,J,m)); K=ptr.size-1; ix=np.arange(A.shape[1])
    for r in range(R):
        for j in range(J):
            p=np.searchsorted(cw,np.random.random()); p=min(p,A.shape[0]-1); k=n[p]
            for i in range(k): ix[i]=i
            g=np.random.randint(K); a,b=ptr[g],ptr[g+1]
            for i in range(m):
                q=i+np.random.randint(k-i); t=ix[i]; ix[i]=ix[q]; ix[q]=t
                y=A[p,ix[i]]; s=a+np.searchsorted(by[a:b],y); lo=max(a,s-near); hi=min(b,s+near)
                e=lo+np.random.randint(hi-lo); Y[r,j,i]=y; G[r,j,i]=min(1.0,max(0.0,y+bg[e]-by[e]))
    return Y,G
