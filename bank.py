"""Run each segmenter on the held-out images and store true / predicted severity (the error bank)."""
import numpy as np,torch,cv2
from train import UNet,Tiny,norm
torch.set_num_threads(2)
zs=[np.load(f'data/{t}.npz') for t in('test1','test2')]
X=np.concatenate([z['X'] for z in zs]); M=np.concatenate([z['M'] for z in zs]); cl=np.concatenate([z['cl'] for z in zs])
sp=np.r_[np.ones(len(zs[0]['X'])),2*np.ones(len(zs[1]['X']))]
rng=np.random.default_rng(1)
def lowlight(x):
    y=(x/255.)**2.0; return (np.clip(y+rng.normal(0,.03,x.shape),0,1)*255).astype(np.uint8)
def warm(x): return np.clip(x*np.array([1.18,1.0,.72]),0,255).astype(np.uint8)
def blur(x):
    k=np.zeros((9,9),np.float32); k[4]=1/9; y=cv2.filter2D(x,-1,k); return cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg',cv2.cvtColor(y,cv2.COLOR_RGB2BGR),[1,35])[1],1),cv2.COLOR_BGR2RGB)
def small(x): return cv2.resize(cv2.resize(x,(96,96),interpolation=cv2.INTER_AREA),(256,256),interpolation=cv2.INTER_LINEAR)
SH=dict(clean=lambda x:x,lowlight=lowlight,warm=warm,blur=blur,small=small)
def color(x):
    """Otsu leaf mask on saturation, then a fixed excess-red minus excess-green lesion rule"""
    h=cv2.cvtColor(x,cv2.COLOR_RGB2HSV); s=cv2.GaussianBlur(h[...,1],(5,5),0); _,lf=cv2.threshold(s,0,1,cv2.THRESH_OTSU)
    lf=cv2.morphologyEx(lf,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); f=x.astype(np.float32); t=f.sum(2)+1; r,g,b=f[...,0]/t,f[...,1]/t,f[...,2]/t
    les=((1.4*r-g)-(2*g-r-b)>0); o=lf.astype(np.uint8); o[(lf>0)&les]=2; return o
def pred(net,x):
    o=[]
    with torch.no_grad():
        for i in range(0,len(x),32): o.append(net(norm(torch.from_numpy(x[i:i+32]).permute(0,3,1,2).float()/255)).argmax(1).numpy().astype(np.uint8))
    return np.concatenate(o)
def load(p,k=UNet):
    n=k(False) if k is UNet else k(); n.load_state_dict(torch.load(p)); n.eval(); return n
def stat(O,T):
    y=np.array([(t==2).sum()/(t>0).sum() for t in T]); g=np.array([(o==2).sum()/max(1,(o>0).sum()) for o in O])
    d=np.array([2*((o==2)&(t==2)).sum()/max(1,(o==2).sum()+(t==2).sum()) for o,t in zip(O,T)]); l=np.array([((o>0)&(t>0)).sum()/((o>0)|(t>0)).sum() for o,t in zip(O,T)])
    return y,g,d,l
if __name__=='__main__':
    out={}; tom=np.char.startswith(cl,'Tomato'); pot=np.char.startswith(cl,'Potato')
    def add(name,ix,O): y,g,d,l=stat(O,M[ix]); out[name]=np.stack([ix,y,g,d,l],1); k=y>0; print(f'{name:18s} n={len(ix)} dice {d[k].mean():.3f} leafIoU {l.mean():.3f} MAE {np.abs(g-y).mean():.3f} bias(dis) {(g-y)[k].mean():+.3f} healthyFP {g[~k].mean():.3f} r {np.corrcoef(y[k],g[k])[0,1]:.3f}',flush=True)
    A=np.arange(len(X)); n=load('models/all.pt')
    for s,f in SH.items(): add('all_'+s,A,pred(n,np.stack([f(x) for x in X])))
    n=load('models/noTomato.pt'); it=A[tom]; add('shift_Tomato',it,pred(n,X[it]))
    n=load('models/noPotato.pt'); ip=A[pot]; add('shift_Potato',ip,pred(n,X[ip]))
    n=load('models/tiny.pt',Tiny); add('tiny_clean',A,pred(n,X)); add('color_clean',A,np.stack([color(x) for x in X]))
    np.savez('bank.npz',cl=cl,split=sp,**out)
