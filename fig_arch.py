"""Fig. 1 (system overview) and Fig. 2 (audit geometry). Grayscale only; boxes and arrows are checked for overlap."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9})
BOX={}
def box(ax,k,x,y,w,h,t,fc='white',fs=8.3,lw=1.0,bold=False):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=0.07',fc=fc,ec='black',lw=lw,zorder=3))
    ax.text(x,y,t,ha='center',va='center',fontsize=fs,zorder=4,weight='bold' if bold else 'normal',linespacing=1.18); BOX[k]=(x,y,w,h)
def port(k,s,o=0):
    x,y,w,h=BOX[k]; return dict(r=(x+w/2,y+o),l=(x-w/2,y+o),t=(x+o,y+h/2),b=(x+o,y-h/2))[s]
SEG=[]
def route(ax,pts,ls='-',lw=1.15,c='black',head=True):
    for a,b in zip(pts[:-2],pts[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],ls=ls,lw=lw,c=c,zorder=2,solid_capstyle='butt')
    SEG.extend(zip(pts[:-1],pts[1:]))
    ax.annotate('',xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle='-|>' if head else '-',lw=lw,ls=ls,color=c,shrinkA=0,shrinkB=0,mutation_scale=10),zorder=2)
def check(skip=()):
    ks=list(BOX); bad=[]
    for i,a in enumerate(ks):
        for b in ks[i+1:]:
            A,B=BOX[a],BOX[b]
            if a in skip or b in skip: continue
            if abs(A[0]-B[0])<(A[2]+B[2])/2+.08 and abs(A[1]-B[1])<(A[3]+B[3])/2+.08: bad.append((a,b))
    for (x1,y1),(x2,y2) in SEG:
        for k in ks:
            if k in skip: continue
            x,y,w,h=BOX[k]; e=.03
            if max(min(x1,x2),x-w/2+e)<min(max(x1,x2),x+w/2-e)+1e-9 and max(min(y1,y2),y-h/2+e)<min(max(y1,y2),y+h/2-e)+1e-9: bad.append(('line',k,(x1,y1),(x2,y2)))
    return bad
def fig1():
    BOX.clear(); SEG.clear(); fig,ax=plt.subplots(figsize=(7.2,4.35)); ax.set_xlim(0,14.4); ax.set_ylim(0,8.7); ax.axis('off')
    G='0.90'; D='0.78'
    # panel frames
    for y0,h,t in((6.35,2.2,'(a) Offline training of the segmenter'),(0.15,5.95,'(b) Sequential scouting of one field')):
        ax.add_patch(FancyBboxPatch((.12,y0),14.16,h,boxstyle='square,pad=0',fc='none',ec='0.55',lw=.7,ls=(0,(1,2)))); ax.text(.28,y0+h-.12,t,ha='left',va='top',fontsize=9,style='italic')
    w=2.62;h=1.12
    box(ax,'img',1.75,7.05,w,h,'Leaf images with\nexpert masks')
    box(ax,'net0',5.35,7.05,w,h,'Segmentation\nnetwork $f_\\phi$',G)
    box(ax,'out',8.95,7.05,w,h,'Class map: ground,\nleaf, lesion')
    box(ax,'loss',12.55,7.05,w,h,'Loss: cross entropy\n+ Dice',G)
    route(ax,[port('img','r'),port('net0','l')]); route(ax,[port('net0','r'),port('out','l')]); route(ax,[port('out','r'),port('loss','l')])
    a=port('loss','t'); b=port('net0','t'); yy=7.98; route(ax,[a,(a[0],yy),(b[0],yy),b],ls=(0,(4,2.2)))
    ax.text((a[0]+b[0])/2,yy+.07,'reverse-mode gradient',ha='center',va='bottom',fontsize=8)
    # online row 1
    y1=4.55
    box(ax,'stop',1.75,y1,w,h,'Random stop $j$,\n$m$ leaf photographs')
    box(ax,'net',5.35,y1,w,h,'Segmentation\nnetwork $f_\\phi$ (frozen)',G)
    box(ax,'g',8.95,y1,w,h,'Recalibrated\nseverity $h_{ji}$')
    box(ax,'aud',12.55,y1,w,h,'Range-budgeted\naudit law $p_{ji}$',D)
    # online row 2
    y2=1.75
    box(ax,'mask',12.55,y2,w,h,'Expert mask of\n$k$ drawn leaves')
    box(ax,'z',8.95,y2,w,h,'Stop score $Z_j$ in\n$[-L_j,\\,1+U_j]$',D)
    box(ax,'e',5.35,y2,w,h,'Two e-processes\n$E^{T}_j$ and $E^{N}_j$',D)
    box(ax,'dec',1.75,y2,w,h,'Treat, do not treat,\nor continue',G,bold=False)
    ax.plot([b[0]]*0,[]); p=port('net0','b'); q=port('net','t'); route(ax,[p,q]); ax.text(p[0]+.14,5.72,'weights $\\phi$',fontsize=8,va='center',ha='left')
    for u,v in(('stop','net'),('net','g'),('g','aud')): route(ax,[port(u,'r'),port(v,'l')])
    route(ax,[port('aud','b'),port('mask','t')])
    for u,v in(('mask','z'),('z','e'),('e','dec')): route(ax,[port(u,'l'),port(v,'r')])
    route(ax,[port('g','b',-.6),port('z','t',-.6)]); ax.text(8.2,3.72,'mean $\\bar h_j$',fontsize=8,ha='right',va='center')
    route(ax,[port('dec','t'),port('stop','b')]); ax.text(1.89,3.15,'next stop',fontsize=8,ha='left',va='center')
    # feedback of past stops
    c=port('z','b'); yb=.72; xr=14.1; d=port('aud','r'); route(ax,[c,(c[0],yb),(xr,yb),(xr,d[1]),d],lw=.95,c='0.35'); ax.text(11.4,yb-.07,'past scores set $L_{j+1},U_{j+1}$',fontsize=8,ha='center',va='top')
    e=port('mask','t',-.85); f=port('g','b',.62); ym=3.05; route(ax,[e,(e[0],ym),(f[0],ym),f],lw=.95,c='0.35'); ax.text(10.64,ym+.1,'past audits set\n$a_{j+1},b_{j+1}$',fontsize=8,ha='center',va='bottom')
    r=check(); print('fig1 overlap check:',r)
    fig.savefig('figs/fig1.png',dpi=600,bbox_inches='tight',pad_inches=.03); plt.close(fig)
if __name__=='__main__':
    import os; os.makedirs('figs',exist_ok=True); fig1()
