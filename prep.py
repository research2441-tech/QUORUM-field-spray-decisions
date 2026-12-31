"""Rasterise the leaf / lesion polygons to 256x256 class maps (0 background, 1 leaf, 2 lesion)."""
import tarfile,sys,json,os,re,numpy as np,cv2,collections
S=256
def go(tar,split,out):
    im={},{}; X=[];M=[];meta=[]; skip=collections.Counter()
    t=tarfile.open(tar)
    for e in t:
        if not e.isfile(): continue
        b=os.path.basename(e.name); stem,ext=os.path.splitext(b); cl=e.name.split('/')[1]
        if ext.lower()=='.json': im[1][(cl,stem)]=json.loads(t.extractfile(e).read())
        elif ext.lower() in('.jpg','.jpeg','.png'): im[0][(cl,stem)]=t.extractfile(e).read()
        else: skip[ext]+=1; continue
        k=(cl,stem)
        if k in im[0] and k in im[1]:
            a=cv2.imdecode(np.frombuffer(im[0].pop(k),np.uint8),1); d=im[1].pop(k)
            if a is None: skip['bad']+=1; continue
            h,w=a.shape[:2]; H,W=d['imageHeight'],d['imageWidth']
            if (h,w)!=(H,W): skip['size']+=1
            leaf=np.zeros((S,S),np.uint8); les=leaf.copy()
            for s in d['shapes']:
                p=np.round(np.array(s['points'],float)*[S/W,S/H]).astype(np.int32)
                if len(p)<3: skip['pts']+=1; continue
                if s['label'].lower().startswith('leaf'): cv2.fillPoly(leaf,[p],1)
                else: cv2.fillPoly(les,[p],1)
            if leaf.sum()==0: skip['noleaf']+=1; continue
            m=leaf.copy(); m[(les>0)&(leaf>0)]=2
            X.append(cv2.cvtColor(cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)); M.append(m); meta.append((cl,stem,h,w))
    np.savez_compressed(out,X=np.stack(X),M=np.stack(M),cl=np.array([m[0] for m in meta]),name=np.array([m[1] for m in meta]))
    print(split,len(X),dict(skip),'unpaired img/json',len(im[0]),len(im[1]))
    y=np.array([(m==2).sum()/(m>0).sum() for m in M]); c=np.array([m[0] for m in meta])
    for u in sorted(set(c)): print(f'  {u:16s} n={sum(c==u)} sev mean {y[c==u].mean():.3f} sd {y[c==u].std():.3f} max {y[c==u].max():.2f}')
if __name__=='__main__': go(*sys.argv[1:4])
