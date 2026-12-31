import os; os.makedirs('figs',exist_ok=True)
import json,numpy as np,cv2,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import fig_arch; from fig_arch import *
import core; from core import run,GRID,audit_probs
plt.rcParams.update({'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False,'legend.fontsize':7.6,'axes.labelsize':8.8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.titlesize':8.8})
J=lambda n:json.load(open(f'res_{n}.json')); W1,W2=3.45,7.1
def sv(f,n): f.savefig(f'figs/{n}.png',dpi=600,bbox_inches='tight',pad_inches=.03); plt.close(f)
def tag(a,t): a.set_title(t,loc='left',pad=4)
def fig2():
    f,(a,b)=plt.subplots(1,2,figsize=(W2,2.65),gridspec_kw=dict(wspace=.28)); L=np.linspace(.02,1.2,400)
    for h,ls in((.1,'-'),(.2,'--'),(.5,':')): a.plot(L,h*(1-h)/L,c='k',ls=ls,lw=1.2,label=rf'$\bar h={h}$')
    a.fill_between(L,.25/L,3,color='.9',lw=0); a.text(.62,1.35,'feasible for\nevery stop',ha='center',fontsize=8.2); a.set_xlim(0,1.2); a.set_ylim(0,2); a.set_xlabel('Lower allowance $L$'); a.set_ylabel('Upper allowance $U$'); a.legend(loc='upper right',handlelength=2.6); tag(a,'(a)')
    h=np.sort(np.array([.01,.02,.04,.07,.10,.14,.20,.28,.42,.65])); m=10; hb=h.mean(); x=np.arange(m); Lv,U=.12,hb*(1-hb)*1.35/.12
    lo=h/(m*(hb+Lv)); hi=(1-h)/(m*(1+U-hb)); p=audit_probs(h,.03+np.sqrt(h*(1-h)),Lv,U,.2)
    b.bar(x,p,.62,fc='.86',ec='k',lw=.7,label='audit law $p_{ji}$'); b.plot(x,lo,'k-',lw=1.2,marker='o',ms=3.2,label='floor from $-L_j$'); b.plot(x,hi,'k--',lw=1.2,marker='s',ms=3,mfc='w',label='floor from $1+U_j$')
    b.set_xticks(x,[f'{v:.2f}' for v in h],rotation=45); b.set_xlabel('Recalibrated severity $h_{ji}$ of the leaf'); b.set_ylabel('Probability'); b.set_ylim(0,max(p)*1.5); b.legend(loc='upper left'); tag(b,'(b)'); sv(f,'fig2')
def fig3():
    import torch; from bank import load,pred,X,M,cl,SH,stat; B=np.load('bank.npz'); A=B['all_clean']; ids=[]
    for c,q in(('Tomato_LB',.35),('Potato_EB',.18),('Cherry_PM',.45),('Bellpepper_BS',.08)):
        k=np.where(cl==c)[0]; ids.append(k[np.argmin(np.abs(A[k,1]-q))])
    n=load('models/all.pt'); cols=[X[ids]]; low=np.stack([SH['lowlight'](x) for x in X[ids]]); pc,pl=pred(n,X[ids]),pred(n,low)
    def ov(m): o=np.full(m.shape,255,np.uint8); o[m==1]=205; o[m==2]=40; return o
    f,ax=plt.subplots(4,5,figsize=(W2,5.75),gridspec_kw=dict(wspace=.05,hspace=.2)); T=['Photograph','Expert mask','Predicted','Low light','Predicted, low light']
    for r,i in enumerate(ids):
        g=lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2GRAY); s=lambda m:(m==2).sum()/(m>0).sum()
        for c,im in enumerate((g(X[i]),ov(M[i]),ov(pc[r]),g(low[r]),ov(pl[r]))):
            a=ax[r,c]; a.imshow(im,cmap='gray',vmin=0,vmax=255); a.set_xticks([]); a.set_yticks([]); 
            if r==0: a.set_title(T[c],fontsize=8.6,pad=4)
            if c in(1,2,4): a.set_xlabel(f'severity {s((M[i],pc[r],None,pl[r])[c-1]):.2f}',fontsize=7.8,labelpad=2)
        ax[r,0].set_ylabel(['Tomato late blight','Potato early blight','Cherry powdery mildew','Pepper bacterial spot'][r],fontsize=7.8)
    sv(f,'fig3')
def fig4():
    B=np.load('bank.npz'); cl=B['cl']; f,ax=plt.subplots(1,4,figsize=(W2,2.0),sharey=True,gridspec_kw=dict(wspace=.1))
    for a,(ks,t) in zip(ax,((['shift_Tomato','shift_Potato'],'(a) Unseen crop'),(['all_lowlight'],'(b) Low light'),(['all_blur'],'(c) Motion blur'),(['color_clean'],'(d) Colour rule'))):
        d=np.concatenate([B[k] for k in ks]); d=d[d[:,1]>0]; a.plot([0,1],[0,1],c='.55',lw=.8,ls='--'); a.scatter(d[:,1],d[:,2],s=3.5,c='k',alpha=.35,lw=0); a.set_xlim(0,1); a.set_ylim(0,1); a.set_xticks([0,.5,1],['0','.5','1']); a.set_xlabel('Expert severity'); tag(a,t); a.set_aspect('equal')
    ax[0].set_ylabel('Predicted severity'); sv(f,'fig4')
STY=dict(quorum=('QUORUM','k','-',1.9),expert1=('One mask, no model','k','--',1.1),expertall=('All leaves masked','.45','-',1.2),segseq=('Segmentation only','k',':',1.5),ppev=('Leaf-level PPeV','.45','--',1.2),crppi_acs=('Asymptotic sequence','.45','-.',1.3),crppi_peek=('Repeated interval','.6','-',2.2),leafunit=('Leaf as unit','.6',':',2.0))
def fig5():
    v=J('validity'); h=np.arange(10,301,10); f,ax=plt.subplots(1,2,figsize=(W2,2.7),gridspec_kw=dict(wspace=.24))
    for a,s,t in zip(ax,('treat','no'),('(a) Wrong spray at the threshold','(b) Missed spray at the threshold')):
        for k in('segseq','leafunit','crppi_peek','crppi_acs','ppev','expert1'): n,c,ls,lw=STY[k]; a.plot(h,np.clip(np.array(v[k][s])*100,.02,None),c=c,ls=ls,lw=lw,label=n)
        a.plot(h,np.clip(np.array(v['c3|crop'][s])*100,.02,None),'k-',lw=1.9,marker='o',ms=2.8,markevery=3,label='QUORUM'); a.axhline(5,c='k',lw=.6); a.text(296,5.5,'nominal 5%',fontsize=7.4,ha='right',va='bottom'); a.set_yscale('log'); a.set_ylim(.02,100); a.set_yticks([.1,1,10,100],['0.1','1','10','100']); a.set_xlim(10,300); a.set_xlabel('Stops visited'); a.set_ylabel('Cumulative error (%)'); tag(a,t)
    hd,lb=ax[0].get_legend_handles_labels(); f.legend(hd,lb,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.04),handlelength=2.8,columnspacing=1.6); sv(f,'fig5')
def floor(r,tau=.2,al=.05): th=r*tau; return np.where(r<1,np.log(1/al)/np.log((1-th)/(1-tau)),np.log(1/al)/np.log(np.maximum(r,1.0001)))
def fig6():
    m=J('main'); T=[.5,.625,.75,.875,1.,1.125,1.25,1.5,1.75,2.]; f,ax=plt.subplots(1,2,figsize=(W2,2.75),sharey=True,gridspec_kw=dict(wspace=.08))
    for a,ds,t in zip(ax,('c3','durum'),('(a) Bread wheat, held-out collection','(b) Durum wheat, two seasons')):
        for k in('expert1','ppev','expertall','quorum'):
            n,c,ls,lw=STY[k]; q=[m[f'{ds}|crop|{x}|{k}'] for x in T]; a.plot(T,[x['stops'] for x in q],c=c,ls=ls,lw=lw,label=n,marker='o' if k=='quorum' else None,ms=3)
            if k=='quorum': a.fill_between(T,[x['stops_q'][0] for x in q],[x['stops_q'][1] for x in q],color='.88',lw=0,zorder=0)
        for g in(np.linspace(.5,.97,80),np.linspace(1.03,2,80)): a.plot(g,np.minimum(floor(g),160),c='k',lw=.8,ls=(0,(1,1)),label='Floor for any exact rule' if g[0]<1 else None)
        a.axvline(1,c='.7',lw=.6); a.set_ylim(0,155); a.set_xlim(.45,2.05); a.set_xticks([.5,.75,1,1.25,1.5,1.75,2],['0.5','0.75','1','1.25','1.5','1.75','2']); a.set_xlabel(r'Field severity over threshold, $\theta/\tau$'); tag(a,t)
    ax[0].set_ylabel('Mean stops to a decision'); hd,lb=ax[0].get_legend_handles_labels(); f.legend(hd,lb,ncol=5,loc='upper center',bbox_to_anchor=(.5,-.04),handlelength=2.6,columnspacing=1.3); sv(f,'fig6')
def fig7():
    from exp import fieldset; f,ax=plt.subplots(1,3,figsize=(W2,2.35),sharey=True,gridspec_kw=dict(wspace=.09))
    for a,t,n in zip(ax,(.6,1.,1.5),(r'(a) $\theta=0.6\tau$',r'(b) $\theta=\tau$',r'(c) $\theta=1.5\tau$')):
        Y,G=fieldset('c3',t*.2,'crop',14,150,10,321+int(10*t))
        for r in range(14):
            T=np.zeros((150,6)); d,s,_,_=run(Y[r],G[r],.2,.05,10,1,r,2.,True,True,True,True,False,.5,10.,GRID,T); x=np.arange(1,s+1); a.plot(x,T[:s,0]/np.log(10),c='k',lw=.7,label='$E^{T}$ (treat)' if r==0 else None); a.plot(x,T[:s,1]/np.log(10),c='.62',lw=.7,label='$E^{N}$ (do not treat)' if r==0 else None)
        a.axhline(np.log10(20),c='k',lw=.8,ls='--'); a.set_ylim(-1.2,2.1); a.set_xlim(0,150 if t==1. else (75 if t<1 else 40)); a.set_xlabel('Stops'); tag(a,n)
    ax[0].set_ylabel(r'$\log_{10}$ evidence'); ax[1].text(147,1.36,r'$1/\alpha$',ha='right',va='bottom',fontsize=8); hd,lb=ax[0].get_legend_handles_labels(); f.legend(hd,lb,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.05)); sv(f,'fig7')
def fig8():
    r=J('icc'); s=J('segreg'); f,(a,b)=plt.subplots(1,2,figsize=(W2,2.75),gridspec_kw=dict(wspace=.26))
    for crop,mk in(('Tomato','o'),('Potato','s')):
        q=sorted((v['icc'],v) for k,v in r.items() if k.startswith(crop) and k.endswith('|1.5')); x=[u[0] for u in q]
        for k,ls,c in(('expert1','--','k'),('expertall','-','.55'),('quorum','-','k')): a.plot(x,[u[1][k] for u in q],ls=ls,c=c,lw=1.2,marker=mk,ms=3.2,mfc='w' if k!='quorum' else 'k',label=f"{STY[k][0]}, {crop.lower()}")
    a.set_xlabel('Intraclass correlation of severity within stops'); a.set_ylabel('Mean stops to treat'); a.set_ylim(0,60); a.set_xlim(-.13,1); tag(a,'(a)'); a.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,handlelength=2.4,columnspacing=1.2,fontsize=7.2)
    D=dict(indomain='In domain',crop='Unseen crop',capture='Capture shift',compact='Compact net',colour='Colour rule'); x=np.arange(5); er=[100*max(s[f'{k}|1.0|segseq']['treat'],s[f'{k}|1.0|segseq']['no']) for k in D]; eq=[100*max(s[f'{k}|1.0|quorum']['treat'],s[f'{k}|1.0|quorum']['no']) for k in D]
    b.bar(x-.19,er,.36,fc='.8',ec='k',lw=.7,label='Segmentation only'); b.bar(x+.19,eq,.36,fc='.25',ec='k',lw=.7,label='QUORUM')
    for i in x: b.text(i-.19,er[i]+1.5,f'{er[i]:.0f}',ha='center',fontsize=7.4); b.text(i+.19,6.6,f'{eq[i]:.1f}',ha='center',fontsize=7.4)
    b.axhline(5,c='k',lw=.7,ls='--'); b.set_xticks(x,D.values(),rotation=22,ha='right'); b.set_ylabel('Larger error at the threshold (%)'); b.set_ylim(0,92); b.legend(loc='upper right'); tag(b,'(b)'); sv(f,'fig8')
def fig9():
    r=J('fail'); f,(a,b)=plt.subplots(1,2,figsize=(W2,2.45),gridspec_kw=dict(wspace=.26)); 
    for ax,key,xs,xl in((a,'rater',(-.3,-.15,0.,.15,.3),'Relative rater error in the expert masks'),(b,'conv',(0.,.25,.5,1.),'Strength of severity-driven stop choice')):
        for t,s,ls,mk,n in((1.,'treat','-','o',r'Treat at $\theta=\tau$'),(1.,'no','--','s',r'Do not treat at $\theta=\tau$'),(.75,'treat',':','^',r'Treat at $\theta=0.75\tau$')): ax.plot(xs,[100*r[f'{key}={x}|{t}'][s] for x in xs],c='k',ls=ls,marker=mk,ms=3.6,mfc='w' if mk!='o' else 'k',lw=1.1,label=n)
        ax.axhline(5,c='.5',lw=.8); ax.set_ylim(-3,104); ax.set_xlabel(xl); ax.set_ylabel('Decision rate (%)')
    a.set_xticks([-.3,-.15,0,.15,.3],['−30%','−15%','0','+15%','+30%']); tag(a,'(a)'); tag(b,'(b)'); hd,lb=a.get_legend_handles_labels(); f.legend(hd,lb,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.05)); sv(f,'fig9')
def fig10():
    r=J('ablation'); K=[('full','Full'),('no_recal','No recalibration'),('no_resid','No residual weighting'),('mixture','Mixture bets'),('fixed_range','Fixed range split'),('no_model','No photographs'),('uniform_audit','Uniform audit')]; f,ax=plt.subplots(1,3,figsize=(W2,2.3),sharey=True,gridspec_kw=dict(wspace=.1)); y=np.arange(len(K))[::-1]
    for a,t,n in zip(ax,(.75,1.25,1.5),(r'(a) $\theta=0.75\tau$',r'(b) $\theta=1.25\tau$',r'(c) $\theta=1.5\tau$')):
        v=[r[f'{t}|{k}']['stops'] for k,_ in K]; a.barh(y,v,.62,fc=['.25']+['.82']*6,ec='k',lw=.7); a.set_xlim(0,max(v)*1.22); a.set_xlabel('Mean stops'); tag(a,n)
        for yy,q in zip(y,v): a.text(q+max(v)*.02,yy,f'{q:.0f}',va='center',fontsize=7.6)
    ax[0].set_yticks(y,[n for _,n in K]); sv(f,'fig10')
if __name__=='__main__':
    import sys; fig_arch.fig1()
    for i in range(2,11): globals()[f'fig{i}'](); print(i,end=' ')
