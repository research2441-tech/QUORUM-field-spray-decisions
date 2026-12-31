"""All field-level experiments. python3 exp.py <stage>"""
import sys,json,time,numpy as np
from numba import njit,prange,set_num_threads
import core; from core import run,GRID
from baselines import *; from fields import *
E0=np.zeros((0,6))
BK=np.load('bank.npz'); CL=BK['cl']
REG=dict(crop=[('shift_Tomato','Tomato'),('shift_Potato','Potato')],indomain=[('all_clean',c) for c in('Tomato','Potato','Cherry','Bellpepper')],
 capture=[(f'all_{s}',c) for s in('clean','lowlight','warm','blur','small') for c in('Tomato','Potato')],compact=[('tiny_clean',c) for c in('Tomato','Potato','Cherry','Bellpepper')],colour=[('color_clean',c) for c in('Tomato','Potato','Cherry','Bellpepper')])
def bank(reg):
    by=[];bg=[];ptr=[0]
    for k,crop in REG[reg]:
        b=BK[k]; c=CL[b[:,0].astype(int)]
        for u in sorted(set(c)):
            if not u.startswith(crop) or u.endswith('HL'): continue
            hl=b[c==crop+'_HL']; w=np.concatenate([b[c==u],hl[::5]]); o=np.argsort(w[:,1],kind='stable'); by.append(w[o,1]);bg.append(w[o,2]);ptr.append(ptr[-1]+len(w))
    return np.concatenate(by),np.concatenate(bg),np.array(ptr)
PL={}
def plots(ds):
    if ds not in PL: P=load_durum()[0] if ds=='durum' else load_karisto(ds); PL[ds]=(pad(P),np.array([p.mean() for p in P]))
    return PL[ds]
def fieldset(ds,th,reg,R,J,m,seed):
    (A,n),mu=plots(ds); by,bg,ptr=bank(reg); return gen(A,n,np.cumsum(tilt(mu,th)),R,J,m,by,bg,ptr,seed,12)
CFG=json.load(open('config.json')) if __import__('os').path.exists('config.json') else dict(v=1.6,L0=.5,kappa=10.)
@njit(parallel=True,cache=True)
def q_many(Y,G,tau,alpha,k,seed,v,ar,ra,rc,um,mix,L0,kap,grid):
    R=Y.shape[0]; o=np.empty((R,4)); T=np.zeros((0,6))
    for r in prange(R):
        a,b,c,d=run(Y[r],G[r],tau,alpha,Y.shape[2],k,seed+r,v,ar,ra,rc,um,mix,L0,kap,grid,T); o[r,0]=a;o[r,1]=b;o[r,2]=c;o[r,3]=d
    return o
def quorum(Y,G,tau,alpha=.05,k=1,seed=11,**kw):
    c=dict(v=CFG['v'],ar=True,ra=True,rc=True,um=True,mix=False,L0=CFG['L0'],kap=CFG['kappa']); c.update(kw)
    return q_many(Y,G,tau,alpha,k,seed,float(c['v']),c['ar'],c['ra'],c['rc'],c['um'],c['mix'],float(c['L0']),float(c['kap']),GRID)[:,:3]
def bbpar(tau,m,s0):
    """severity threshold -> incidence hypotheses and intracluster correlation, fitted on the development collection c1"""
    (A,n),mu=plots('c1'); X=A>=s0; X=np.where(np.isnan(A),np.nan,X); inc=np.nanmean(X,1); p=[]; 
    for f in(.75,1.25): w=tilt(mu,f*tau); p.append((w*inc).sum())
    w=tilt(mu,tau); q=(w*inc).sum(); vb=(w*((inc-q)**2-inc*(1-inc)/np.maximum(1,n-1))).sum(); return p[0],p[1],float(np.clip(vb/(q*(1-q)),.02,.9))
Z95=1.6448536
def baselines(Y,G,tau,alpha=.05,seed=5,n_fix=20,which=None):
    R,J,m=Y.shape; rng=np.random.default_rng(seed); s=rng.integers(0,m,(R,J)); I=np.arange(R)[:,None],np.arange(J)[None],s
    ys,gs,gb,yb=Y[I],G[I],G.mean(2),Y.mean(2); out={}; F=np.full(R,n_fix); w=lambda k:which is None or k in which
    if w('fixed'): out['fixed']=np.c_[np.where(gb[:,:n_fix].mean(1)>tau,1,-1),F,F*0]
    if w('segseq'): o=np.array([bet_seq(gb[r],tau,alpha,0.,1.,.8) for r in range(R)]); out['segseq']=np.c_[o,o[:,1]*0]
    if w('bbsprt'): p0,p1,rho=bbpar(tau,m,tau); T=bb_table(m,p0,p1,rho); X=(Y>=tau).sum(2); o=np.array([bb_sprt(X[r],T,alpha) for r in range(R)]); out['bbsprt']=np.c_[o,o[:,1]*m]
    if w('expert1'): o=np.array([bet_seq(ys[r],tau,alpha,0.,1.,.8) for r in range(R)]); out['expert1']=np.c_[o,o[:,1]]
    if w('expertall'): o=np.array([bet_seq(yb[r],tau,alpha,0.,1.,.8) for r in range(R)]); out['expertall']=np.c_[o,o[:,1]*m]
    if w('ppev'): out['ppev']=np.array([leaf_ppev(Y[r],G[r],tau,alpha,seed+r,.8) for r in range(R)],float)
    if w('leafunit'): o=np.array([leaf_unit_masks(Y[r],tau,alpha,.8) for r in range(R)]); out['leafunit']=np.c_[o,o[:,1]*m]
    z=__import__('scipy.stats',fromlist=['norm']).norm.ppf(1-alpha)
    for k,md in(('crppi_fixed',0),('crppi_peek',1),('crppi_acs',2)):
        if w(k): o=np.array([crppi(ys[r],gs[r],gb[r],tau,z,md,.05,alpha,8,n_fix) for r in range(R)]); out[k]=np.c_[o,o[:,1]]
    return out
def summ(o,tau,th):
    d,s,k=o[:,0],o[:,1],o[:,2]; return dict(treat=float((d==1).mean()),no=float((d==-1).mean()),und=float((d==0).mean()),stops=float(s.mean()),stops_med=float(np.median(s)),stops_q=[float(q) for q in np.quantile(s,[.25,.75])],masks=float(k.mean()),R=len(d))
def save(n,r): json.dump(r,open(f'res_{n}.json','w'))
TH=[.5,.625,.75,.875,1.,1.125,1.25,1.5,1.75,2.]; TAU=.20; M=10; J=150
def stage_tune():
    best=[];F={t:fieldset('c1',t*TAU,'crop',400,J,M,100+int(t*100)) for t in(.5,.75,1.25,1.5)}
    for v in(1.,1.3,1.6,2.,2.6):
        for L0 in(.5,):
            for kap in(3.,10.,30.):
                s=[quorum(*F[t],TAU,v=v,L0=L0,kap=kap)[:,1].mean() for t in F]; best.append((float(np.mean(s)),v,L0,kap,[round(float(x),1) for x in s])); print(best[-1],flush=True)
    b=min(best); json.dump(dict(v=b[1],L0=b[2],kappa=b[3],grid=best),open('config.json','w'))
def stage_main(R=2000):
    r={}
    for ds in('c3','durum'):
        for reg in('crop','capture'):
            for t in TH:
                Y,G=fieldset(ds,t*TAU,reg,R,J,M,1000+int(1000*t)); o=baselines(Y,G,TAU); o['quorum']=quorum(Y,G,TAU)
                for k,x in o.items(): r[f'{ds}|{reg}|{t}|{k}']=summ(x,TAU,t)
                if ds=='c3' and reg=='crop': np.savez_compressed(f'raw_{t}.npz',**o)
                print(ds,reg,t,{k:(round(v[:,0].clip(0,1).mean(),3),round((v[:,0]<0).mean(),3),round(v[:,1].mean(),1)) for k,v in o.items()},flush=True)
    save('main',r)
def stage_segreg(R=2000):
    r={}
    for reg in REG:
        for t in(.5,.75,1.,1.25,1.5):
            Y,G=fieldset('c3',t*TAU,reg,R,J,M,2000+int(1000*t)); o=baselines(Y,G,TAU,which=('fixed','segseq','expert1','crppi_acs')); o['quorum']=quorum(Y,G,TAU)
            for k,x in o.items(): r[f'{reg}|{t}|{k}']=summ(x,TAU,t)
        print(reg,{k:[(round(r[f"{reg}|{t}|{k}"]["treat"],2),round(r[f"{reg}|{t}|{k}"]["no"],2),round(r[f"{reg}|{t}|{k}"]["stops"],0)) for t in(.5,.75,1.,1.25,1.5)] for k in('segseq','quorum')},flush=True)
    save('segreg',r)
ABL=dict(full={},no_model=dict(um=False,ra=False,rc=False),no_recal=dict(rc=False),no_resid=dict(ra=False),fixed_range=dict(ar=False),mixture=dict(mix=True))
def stage_ablation(R=2000):
    r={}
    for t in(.5,.75,1.,1.25,1.5):
        Y,G=fieldset('c3',t*TAU,'crop',R,J,M,3000+int(1000*t))
        for k,kw in ABL.items(): x=quorum(Y,G,TAU,**kw); r[f'{t}|{k}']=summ(x,TAU,t); np.save(f'abl_{t}_{k}.npy',x)
        rng=np.random.default_rng(3); s=rng.integers(0,M,(R,J)); I=np.arange(R)[:,None],np.arange(J)[None],s
        Zu=G.mean(2)+Y[I]-G[I]; o=np.array([bet_seq(Zu[i],TAU,.05,-(1-1/M),2-1/M,.8) for i in range(R)]); x=np.c_[o,o[:,1]]; r[f'{t}|uniform_audit']=summ(x,TAU,t); np.save(f'abl_{t}_uniform_audit.npy',x)
        x=baselines(Y,G,TAU,which=('leafunit',))['leafunit']; r[f'{t}|leaf_unit']=summ(x,TAU,t)
        print(t,{k.split('|')[1]:(round(v['treat'],3),round(v['no'],3),round(v['stops'],1)) for k,v in r.items() if k.startswith(f'{t}|')},flush=True)
    save('ablation',r)
def stage_sens(R=1200):
    r={}; TT=(.5,.75,1.,1.25,1.5)
    def go(tag,ds='c3',tau=TAU,m=M,k=1,al=.05,reg='crop'):
        for t in TT:
            if t*tau<.07: continue
            Y,G=fieldset(ds,t*tau,reg,R,J,m,4000+int(1000*t)); r[f'{tag}|{t}|quorum']=summ(quorum(Y,G,tau,alpha=al,k=k),tau,t); r[f'{tag}|{t}|expert1']=summ(baselines(Y,G,tau,alpha=al,which=('expert1',))['expert1'],tau,t)
        print(tag,[round(r[f'{tag}|{t}|quorum']['stops'],1) for t in TT if f'{tag}|{t}|quorum' in r],[round(r[f'{tag}|{t}|expert1']['stops'],1) for t in TT if f'{tag}|{t}|quorum' in r],flush=True)
    for x in(.10,.15,.20,.25,.30): go(f'tau={x}',tau=x)
    for x in(2,4,6,8,10): go(f'm={x}',m=x)
    for x in(1,2,3,5): go(f'k={x}',k=x)
    for x in(.01,.025,.05,.10): go(f'alpha={x}',al=x)
    save('sens',r)
def stage_fail(R=2000):
    """violations: rater bias in the masks, stops restricted to the field edge, stops chosen in near order"""
    r={}; rng=np.random.default_rng(9)
    for t in(.75,1.,1.25):
        Y,G=fieldset('c3',t*TAU,'crop',R,J,M,5000+int(1000*t))
        for b in(-.3,-.15,0.,.15,.3):
            Yn=np.clip(Y*(1+b),0,1); r[f'rater={b}|{t}']=summ(quorum(Yn,G,TAU),TAU,t)
        for c in(0.,.25,.5,1.):    # stops with higher mean severity are c-times more likely to be visited
            s=Y.mean(2); w=np.exp(c*(s-s.mean(1,keepdims=True))/s.std()); ix=np.stack([rng.choice(J,J,p=w[i]/w[i].sum()) for i in range(R)]); I=np.arange(R)[:,None],ix; r[f'conv={c}|{t}']=summ(quorum(Y[I],G[I],TAU),TAU,t)
        print(t,{k:(round(v['treat'],3),round(v['no'],3)) for k,v in r.items() if k.endswith(f'|{t}')},flush=True)
    save('fail',r)
def stage_image(R=2000):
    """image replay: every leaf is a held-out photograph with its own prediction; stops are severity-clustered"""
    r={}
    for crop,key in(('Tomato','shift_Tomato'),('Potato','shift_Potato')):
        b=BK[key]; y,g=b[:,1],b[:,2]; rng=np.random.default_rng(6); N=600; cen=rng.beta(.7,1.6,N)
        W=np.exp(-(y[None]-cen[:,None])**2/(2*.08**2)); W/=W.sum(1,keepdims=True); ids=np.stack([rng.choice(len(y),M,replace=False,p=w/w.sum()) for w in W]); my=y[ids].mean(1)
        for t in(.5,.75,1.,1.25,1.5):
            w=tilt(my,t*TAU); j=rng.choice(N,(R,J),p=w); Y,G=y[ids[j]],g[ids[j]]; o=baselines(Y,G,TAU,which=('fixed','segseq','expert1','expertall','crppi_acs')); o['quorum']=quorum(Y,G,TAU)
            for k,x in o.items(): r[f'{crop}|{t}|{k}']=summ(x,TAU,t)
            print(crop,t,{k:(round((v[:,0]>0).mean(),3),round((v[:,0]<0).mean(),3),round(v[:,1].mean(),1)) for k,v in o.items()},flush=True)
    save('image',r)
def stage_validity(R=20000):
    """boundary error with many replicates, by horizon"""
    r={}
    for ds in('c3','durum'):
        for reg in('crop','capture','colour'):
            d=[]
            for b in range(4): Y,G=fieldset(ds,TAU,reg,R//4,300,M,7000+b); d.append(quorum(Y,G,TAU,seed=77+b*10000))
            d=np.concatenate(d); r[f'{ds}|{reg}']=dict(R=len(d),treat=[float(((d[:,0]==1)&(d[:,1]<=h)).mean()) for h in range(10,301,10)],no=[float(((d[:,0]==-1)&(d[:,1]<=h)).mean()) for h in range(10,301,10)]); print(ds,reg,r[f'{ds}|{reg}']['treat'][-1],r[f'{ds}|{reg}']['no'][-1],flush=True)
    Y,G=fieldset('c3',TAU,'crop',4000,300,M,7100); o=baselines(Y,G,TAU,which=('segseq','crppi_peek','crppi_acs','expert1','leafunit','ppev'))
    for k,d in o.items(): r[k]=dict(R=len(d),treat=[float(((d[:,0]==1)&(d[:,1]<=h)).mean()) for h in range(10,301,10)],no=[float(((d[:,0]==-1)&(d[:,1]<=h)).mean()) for h in range(10,301,10)]); print(k,r[k]['treat'][-1],r[k]['no'][-1])
    save('validity',r)
def icc_of(Y):
    m=Y.shape[-1]; Y=Y.reshape(-1,m); b=Y.mean(1).var(ddof=1)*m; w=Y.var(1,ddof=1).mean(); return float((b-w)/(b+(m-1)*w))
def stage_icc(R=1500):
    """how much the photographs save as leaves of one stop become alike (image replay, both crops)"""
    r={}
    for crop,key in(('Tomato','shift_Tomato'),('Potato','shift_Potato')):
        b=BK[key]; y,g=b[:,1],b[:,2]; rng=np.random.default_rng(6); N=600
        for h in(.05,.08,.12,.17,.25,.4,.8):
            cen=rng.beta(.7,1.6,N); W=np.exp(-(y[None]-cen[:,None])**2/(2*h*h))+1e-9; ids=np.stack([rng.choice(len(y),M,replace=False,p=w/w.sum()) for w in W]); my=y[ids].mean(1)
            for t in(1.25,1.5):
                j=rng.choice(N,(R,J),p=tilt(my,t*TAU)); Y,G=y[ids[j]],g[ids[j]]; o=baselines(Y,G,TAU,which=('expert1','expertall')); o['quorum']=quorum(Y,G,TAU)
                r[f'{crop}|{h}|{t}']=dict(icc=icc_of(Y),**{k:float(x[:,1].mean()) for k,x in o.items()})
            print(crop,h,{k:round(v,2) for k,v in r[f'{crop}|{h}|1.5'].items()},flush=True)
    for ds in('c3','durum'):
        for t in(.5,1.,1.5): Y,G=fieldset(ds,t*TAU,'crop',300,J,M,61); r[f'{ds}|icc|{t}']=icc_of(Y); print(ds,t,r[f'{ds}|icc|{t}'])
    save('icc',r)
def stage_abl2(R=2000):
    r={}
    for reg in('colour','capture','compact'):
        for t in(.75,1.,1.25):
            Y,G=fieldset('c3',t*TAU,reg,R,J,M,3500+int(1000*t))
            for k in('full','no_recal','no_resid','no_model'): r[f'{reg}|{t}|{k}']=summ(quorum(Y,G,TAU,**ABL[k]),TAU,t)
        print(reg,{k:[round(r[f'{reg}|{t}|{k}']['stops'],1) for t in(.75,1.,1.25)] for k in('full','no_recal','no_resid','no_model')},flush=True)
    save('abl2',r)
def stage_cost(R=1000):
    r={}
    for m in(2,3,4,6,8,10):
        F={t:fieldset('c3',t*TAU,'crop',R,J,m,8000+int(1000*t)) for t in(.5,.75,1.25,1.5)}
        for k in(1,2,3): r[f'{m}|{k}']={str(t):summ(quorum(*F[t],TAU,k=k),TAU,t) for t in F}
        r[f'{m}|all']={str(t):summ(baselines(*F[t],TAU,which=('expertall',))['expertall'],TAU,t) for t in F}
        r[f'{m}|one']={str(t):summ(baselines(*F[t],TAU,which=('expert1',))['expert1'],TAU,t) for t in F}
        print(m,{k:[round(r[f'{m}|{k}'][str(t)]['stops'],1) for t in F] for k in(1,2,3,'all','one')},flush=True)
    save('cost',r)
def stage_stats():
    from scipy.stats import wilcoxon
    r={};P=[]
    for t in(.5,.625,.75,1.125,1.25,1.5,1.75,2.):
        z=np.load(f'raw_{t}.npz'); q=z['quorum'][:,1]
        for k in('expert1','expertall','ppev','crppi_acs'):
            x=z[k][:,1]; d=q-x; p=float(wilcoxon(d).pvalue) if np.any(d) else 1.; s=np.sort(x); c=float((np.searchsorted(s,q,'left')-(len(s)-np.searchsorted(s,q,'right'))).mean()/len(s)); bs=np.random.default_rng(0).choice(d,(2000,len(d))).mean(1); P.append((p,f'{t}|{k}')); r[f'{t}|{k}']=dict(diff=float(d.mean()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)),p=p,delta=c)
    P.sort(); run=0
    for i,(p,k) in enumerate(P): run=max(run,min(1,p*(len(P)-i))); r[k]['holm']=run
    for k in r: print(k,{a:(f'{b:.2e}' if a in('p','holm') else round(b,2)) for a,b in r[k].items()})
    save('stats',r)
def stage_time():
    import torch; from train import UNet; torch.set_num_threads(1); n=UNet(False); n.load_state_dict(torch.load('models/all.pt')); n.eval(); x=torch.rand(1,3,256,256); L=[]
    with torch.no_grad():
        for i in range(60): a=time.perf_counter(); n(x); L.append(time.perf_counter()-a)
    macs=[0]
    def hk(m,i,o): macs[0]+=o.shape[2]*o.shape[3]*m.weight.numel()
    hs=[m.register_forward_hook(hk) for m in n.modules() if isinstance(m,torch.nn.Conv2d)]
    with torch.no_grad(): n(x)
    Y,G=fieldset('c3',TAU,'crop',200,J,M,1); T=np.zeros((J,6)); a=time.perf_counter()
    for i in range(200): run(Y[i],G[i],TAU,.05,M,1,i,2.,True,True,True,True,False,.5,10.,GRID,T)
    b=(time.perf_counter()-a)/200/J; r=dict(seg_ms=float(np.median(L[10:])*1e3),gmacs=macs[0]/1e9,params=sum(p.numel() for p in n.parameters()),step_us=b*1e6); print(r); save('time',r)
if __name__=='__main__':
    set_num_threads(2)
    for s in sys.argv[1:]: t=time.time(); globals()['stage_'+s](); print(s,'took',round(time.time()-t),flush=True)
