"""Train a compact U-Net (MobileNetV3 encoder, or a small network from scratch) for leaf/lesion segmentation."""
import sys,time,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,timm
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv)>5 else 1)
class Dec(nn.Module):
    def __init__(s,i,k,o):
        super().__init__(); s.c=nn.Sequential(nn.Conv2d(i+k,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))
    def forward(s,x,k): return s.c(torch.cat([F.interpolate(x,size=k.shape[-2:],mode='bilinear',align_corners=False),k],1))
class UNet(nn.Module):
    def __init__(s,pre=True,ck=None):
        super().__init__(); s.e=timm.create_model('mobilenetv3_large_100',features_only=True,pretrained=False)
        if pre:
            from safetensors.torch import load_file
            sd=load_file('mobilenetv3_large_100.safetensors'); r=s.e.load_state_dict(sd,strict=False); assert len(r.missing_keys)==0,r.missing_keys[:5]
        c=s.e.feature_info.channels(); w=[96,64,48,32]; s.d=nn.ModuleList(); i=c[-1]
        for k,o in zip(c[-2::-1],w): s.d.append(Dec(i,k,o)); i=o
        s.h=nn.Conv2d(i,3,1)
    def forward(s,x):
        f=s.e(x); y=f[-1]
        for d,k in zip(s.d,f[-2::-1]): y=d(y,k)
        return F.interpolate(s.h(y),size=x.shape[-2:],mode='bilinear',align_corners=False)
class Tiny(nn.Module):
    def __init__(s):
        super().__init__(); b=lambda i,o,st:nn.Sequential(nn.Conv2d(i,o,3,st,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))
        s.a=b(3,12,2); s.b=b(12,24,2); s.c=b(24,48,2); s.d2=Dec(48,24,24); s.d1=Dec(24,12,16); s.h=nn.Conv2d(16,3,1)
    def forward(s,x):
        a=s.a(x);b=s.b(a);c=s.c(b); return F.interpolate(s.h(s.d1(s.d2(c,b),a)),size=x.shape[-2:],mode='bilinear',align_corners=False)
MEAN=torch.tensor([.485,.456,.406]).view(1,3,1,1); STD=torch.tensor([.229,.224,.225]).view(1,3,1,1)
def norm(x): return (x-MEAN)/STD
def loss_fn(o,t):
    ce=F.cross_entropy(o,t,weight=torch.tensor([1.,1.,2.])); p=o.softmax(1)[:,2]; y=(t==2).float()
    return ce+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
def evalm(net,X,M):
    net.eval(); D=[];g=[]
    with torch.no_grad():
        for i in range(0,len(X),32):
            o=net(norm(torch.from_numpy(X[i:i+32]).permute(0,3,1,2).float()/255)).argmax(1).numpy()
            for a,b in zip(o,M[i:i+32]):
                p,q=a==2,b==2; D.append((p&q).sum()*2/(p.sum()+q.sum()) if p.sum()+q.sum() else np.nan); g.append((p.sum()/max(1,(a>0).sum()),q.sum()/(b>0).sum()))
    return np.nanmean(D),np.abs(np.diff(np.array(g))).mean()
if __name__=='__main__':
    kind,excl,ep,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
    torch.manual_seed(0); rng=np.random.default_rng(0); z=np.load('data/train.npz'); X,M,cl=z['X'],z['M'],z['cl']
    k=np.ones(len(X),bool) if excl=='none' else np.array([not c.startswith(excl) for c in cl]); X,M=X[k],M[k]
    ix=rng.permutation(len(X)); nv=len(X)//10; va,tr=ix[:nv],ix[nv:]; net=UNet() if kind=='mnv3' else Tiny()
    opt=torch.optim.AdamW(net.parameters(),1e-3 if kind=='mnv3' else 3e-3,weight_decay=1e-4); B=16; T=ep*(len(tr)//B); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3 if kind=='mnv3' else 3e-3,total_steps=T+1)
    best=-1;log=[];t0=time.time(); print(kind,excl,len(tr),nv,sum(p.numel() for p in net.parameters()),flush=True)
    for e in range(ep):
        net.train(); rng.shuffle(tr); L=0
        for b in range(len(tr)//B):
            i=tr[b*B:(b+1)*B]; x=torch.from_numpy(X[i]).permute(0,3,1,2).float()/255; t=torch.from_numpy(M[i]).long()
            if rng.random()<.5: x,t=x.flip(3),t.flip(2)
            if rng.random()<.5: x,t=x.flip(2),t.flip(1)
            r=int(rng.integers(4)); x,t=x.rot90(r,(2,3)),t.rot90(r,(1,2))
            x=(x*(1+.2*(torch.rand(len(x),3,1,1)-.5))+.1*(torch.rand(len(x),1,1,1)-.5)).clamp(0,1)
            l=loss_fn(net(norm(x)),t); opt.zero_grad(); l.backward(); opt.step(); sch.step(); L+=l.item()
        d,a=evalm(net,X[va],M[va]); log.append((e+1,L/(b+1),d,a,time.time()-t0)); print(log[-1],flush=True)
        if d>best: best=d; torch.save(net.state_dict(),out)
    json.dump([[float(v) for v in r] for r in log],open(out+'.json','w'))
