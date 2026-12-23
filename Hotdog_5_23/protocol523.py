"""Fixed training poses, object and light interventions, raw statistics."""
import numpy as np
from audit523 import need,prev,sc,FRAMES,SEEDS
PILOT=['0017','0055','0131','0181']
OLDREST=[f for f in FRAMES if f not in PILOT]
def fresh():
    a=[]
    for g in range(4):
        ids=[f for f in prev.TRAIN if f not in prev.CAL+FRAMES and int(f)//50==g]
        need(len(ids)==33,'frame pool')
        a.extend(ids[(2*k+1)*len(ids)//16] for k in range(8))
    return a
NEW=fresh()
JOBS={'pilot':(123,PILOT),'repeat':(123,OLDREST),**{'s'+str(s):(s,NEW) for s in SEEDS}}
MODES=('I','S','C','O','M','D')
def seeds(f):
    need(f in FRAMES+NEW,'training frame')
    first=(521000 if f in FRAMES else 5230000)+32*int(f)
    return [first,first+16]
def variants(coef,dc):
    need(coef.shape==(57,4,3) and dc.shape==(57,3) and
         all(np.isfinite(v).all() and v.min()>=0 for v in [coef,dc]),'direction tensors')
    return dict(S=np.zeros_like(coef),M=np.repeat(coef.mean(1)[:,None],4,1),D=np.repeat(dc[:,None],4,1))
def rel(x,y):
    return float(np.abs(np.subtract(x,y,dtype=np.float64)).sum()/max(np.abs(y).sum(dtype=float),1e-12))
def check(x,fg,bg):
    need(set(x)==set(MODES) and all(t.shape==(2,len(bg),3) and np.isfinite(t).all() for t in x.values()),'shape')
    need(fg.shape==bg.shape and fg.dtype==bg.dtype==bool and not (fg&bg).any() and fg.any() and bg.any(),'masks')
    r=x['S']+x['C']+x['O']
    v=[rel(t[sel],b[sel]) for t,b in zip(r,x['I']) for sel in (np.ones_like(fg),fg,bg)]
    need(max(v)<=1e-5,('native closure',v))
    return max(v)
def loss(pred,y,w):
    d=pred-y
    return np.sum(d[0]*d[1],axis=-1)*w/3
def summarize(x,y,fg,bg):
    # All calculations are in float64. Cross-draw losses retain sign.
    x={n:v.astype(float,copy=False) for n,v in x.items()}
    y=y.astype(float,copy=False)
    need(y.shape==(len(fg),3) and np.isfinite(y).all(),'target')
    r={'closure':check(x,fg,bg)}
    r['n_fg']=int(fg.sum());r['n_bg']=int(bg.sum())
    xx={n:x[n] for n in ('I','S','M','D')}
    xx.update(noC=x['S']+x['O'],noO=x['S']+x['C'])
    r['foreground']={n:sc.metrics(p[:,fg],y[fg]) for n,p in xx.items()}
    r['background']={n:sc.metrics(p[:,bg],y[bg]) for n,p in xx.items()}
    r['positive']={}
    r['regions']={}
    r['mass']={}
    for name,ms in [('fg',fg),('bg',bg)]:
        gt=y[ms]
        ygt=gt@np.array([.2126,.7152,.0722])
        w=(1+np.maximum(ygt,0))**-2 if name=='bg' else np.ones(len(gt))
        v={n:loss(p[:,ms],gt,w) for n,p in xx.items()}
        r['mass'][name]={n:float(abs(x[n][:,ms]).mean()) for n in ('C','O','S','I')}
        # Symmetric attribution of the difference between full and shell-only errors.
        v['phi_C']=.5*(v['I']-v['noC']+v['noO']-v['S'])
        v['phi_O']=.5*(v['I']-v['noO']+v['noC']-v['S'])
        v['interaction']=v['I']-v['noO']-v['noC']+v['S']
        need(np.allclose(v['phi_C']+v['phi_O'],v['I']-v['S'],rtol=1e-10,atol=1e-11),'allocation')
        def rec(m):
            count=int(m.sum())
            return dict(n=count,**{k:float(a[m].sum()/len(gt)) for k,a in v.items()})
        r['regions'][name]=rec(np.ones(len(gt),bool))
        if name=='bg':
            for key,mask in [('dark',ygt<=1),('mid',(ygt>1)&(ygt<=20)),('core',ygt>20)]:
                r['regions'][key]=rec(mask)
        pos=w*((xx['I'][:,ms]-gt)**2).mean((0,2))
        hd=max(1,int(np.ceil(len(pos)*.001)))
        top=np.argpartition(-pos,hd-1)[:hd]
        r['positive'][name]=dict(mse=float(pos.mean()),top_count=hd,
            top_per_pixel=float(pos[top].sum()/len(pos)),top_y_gt=float(ygt[top].mean()),
            top_y_pred=float((x['I'][:,ms][:,top]@np.array([.2126,.7152,.0722])).mean()))
    return r
def read_pixels(file):
    with np.load(file,allow_pickle=False) as z:
        x={k:z[k].reshape(2,-1,3).astype(float) for k in MODES}
        return x,z['gt'].reshape(-1,3).astype(float),z['fg'].reshape(-1),z['bg'].reshape(-1)
def dense(file):
    return summarize(*read_pixels(file))
