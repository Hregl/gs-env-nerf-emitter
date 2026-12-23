"""Paired statistics. Camera is the unit, training seeds and renders stay together."""
from pathlib import Path
import argparse
import numpy as np
from audit523 import read,sha,save,need,equal,OUT,old,FRAMES,SEEDS
from protocol523 import NEW,JOBS,dense,loss
def historical(repo):
    # Old diagnostic masks retained, full set of 192 paired legacy J/U observations.
    u=Path(read(repo/old.OLD/'plan521.json',old.PH)['work'])
    v=Path(read(repo/old.OUT/'plan522.json')['work'])
    z=read(repo/old.OUT/'gains522.json')
    h={};stats=np.zeros((16,2,3,3))
    for s in SEEDS:
        for g in 'JU':
            key=f'{s}_{g}'
            p=read(repo/old.OUT/'jobs'/(key+'_U.json'))
            for li,l in enumerate('JU'):
                nm=key+'_'+l
                q=read(repo/old.OLD/'jobs'/(nm+'.json'));h[nm]={}
                for fi,f in enumerate(FRAMES):
                    fp=u/'jobs'/nm/(f+'.npz');npth=v/'jobs'/(key+'_U')/(f+'.npz')
                    need(sha(fp)==q['frames'][f]['hash'] and sha(npth)==p['frames'][f]['hash'],'old NPZ')
                    with np.load(fp,allow_pickle=False) as x,np.load(npth,allow_pickle=False) as y:
                        for k in ['bg_y','bg_pix','y','pix']:need(np.array_equal(x[k],y[k]),'pair')
                        gt=x['bg_y'].astype(float);I=x['bg'].astype(float);N=y['bg'].astype(float)
                    w=(1+np.maximum(0,gt@np.array([.2126,.7152,.0722])))**-2
                    S=I-N;r=I-gt
                    stats[fi,li]+=np.stack([(w[:,None]*a*b).mean(0) for a,b in
                        [(S[0],S[1]),(.5*S[0],r[1]),(r[0],r[1])]],-1)/6
                    stats[fi,li,:,1]+=(.5*w[:,None]*S[1]*r[0]).mean(0)/6
                    pos=((I-gt)**2).mean((0,2))*w
                    h[nm][f]=dict(I=float(loss(I,gt,w).mean()),S=float(loss(S,gt,w).mean()),
                      positive=float(pos.mean()),top1=float(pos.max()/max(pos.sum(),1e-15)),npix=len(w))
    equal(stats.tolist(),z['stats']['shell'])
    out={}
    for code in ('all','123_U_U'):
        pool=list(h.values()) if code=='all' else [h[code]]
        a=np.mean([[[e[f][k] for f in FRAMES] for k in ('I','S')] for e in pool],0)
        out[code]=dict(I_mean=float(a[0].mean()),S_mean=float(a[1].mean()),
            drop_zero_near=float(1-a[1].sum()/a[0].sum()),
            old_pair_share=float(a[0,[1,14]].sum()/a[0].sum()))
    return dict(rows=h,summary=out)
def indices(n=10000):
    x=np.random.default_rng(523).integers(0,8,(n,4,8))
    return (x+8*np.arange(4)[None,:,None]).reshape(n,32)
def ci(x):
    return np.percentile(x,[2.5,97.5]).tolist()
def diff(d,idx):
    # d is [training seed, camera, independent draw]. Aggregate before resampling.
    need(d.shape==(3,32,2) and np.isfinite(d).all(),'paired axes')
    a=d.mean((0,2))
    return dict(delta=float(a.mean()),ci=ci(a[idx].mean(1)),seeds=d.mean((1,2)).tolist(),
        draws=d.mean((0,1)).tolist(),groups=a.reshape(4,8).mean(1).tolist(),
        positive=int((a>0).sum()),negative=int((a<0).sum()),median=float(np.median(a)))
def reduction(base,after,idx):
    # Paired change of a ratio of means, never an average of pixel ratios.
    a=base.mean(0);b=after.mean(0);den=a[idx].mean(1)
    valid=bool(np.min(den)>1e-12 and np.min(base.mean(1))>1e-12)
    return dict(drop=float(1-b.mean()/a.mean()) if a.mean()>1e-12 else None,
        ci=ci(1-b[idx].mean(1)/den) if valid else None,valid=valid,
        seeds=(1-after.mean(1)/base.mean(1)).tolist() if valid else None,
        lower_groups=int(((a-b).reshape(4,8).sum(1)>0).sum()),
        diff=float((a-b).mean()),base=float(a.mean()),after=float(b.mean()))
def classify(primary,mae,background,camera):
    def beneficial(sign):
        return (primary['delta']*sign>=.20 and min(sign*q for q in primary['ci'])>0 and
            min(sign*q for q in primary['seeds']+primary['draws'])>0 and
            sum(sign*q>0 for q in primary['groups'])>=3 and sign*mae['delta']<0)
    def large(r,b):
        return bool(r['valid'] and r['drop']>=b and r['ci'][0]>0 and
               min(r['seeds'])>0 and r['lower_groups']>=3)
    direct=large(camera,.5)
    angle=large(background,.10)
    verdict='no_clear_foreground_effect'
    if beneficial(1):verdict='mean_beats_direction'
    if beneficial(-1):verdict='direction_beats_mean'
    return dict(primary='M-I fixed HU foreground sRGB PSNR',outcome=verdict,
        direct_background_dominant=direct,mean_reduces_background=angle,
        tradeoff=bool(angle and beneficial(-1)),full_training_allowed=False,
        model_selected=False,quality_claim=False)
def collect(rows):
    idx=indices()
    def get(*keys):
        def q(r):
            for k in keys:r=r[k]
            return r
        return np.array([[q(rows['s'+str(s)][f]) for f in NEW] for s in SEEDS],float)
    metrics={};comp={}
    for reg in ['foreground','background']:
        metrics[reg]={k:{m:float(get(reg,k,m).mean()) for m in ('psnr','mae','raw_mse')} for k in ('I','M','D','S','noC','noO')}
        comp[reg]={v+'-'+w:{m:diff(get(reg,v,m)-get(reg,w,m),idx) for m in ('psnr','mae','raw_mse')}
              for v,w in [('M','I'),('D','I'),('D','M'),('noC','I'),('noO','I'),('S','I')]}
    red={};attr={}
    for reg in ('bg','fg','dark','mid','core'):
        base=get('regions',reg,'I')
        red[reg]={k:reduction(base,get('regions',reg,k),idx) for k in ('M','D','S','noC','noO')}
        attr[reg]={k:float(get('regions',reg,k).mean()) for k in ['phi_C','phi_O','interaction','I','S']}
    prior={**rows['pilot'],**rows['repeat']}
    need(set(prior)==set(FRAMES),'historical frames')
    def concentrated(b,top,frames):
        need(float(top[0].sum())>0,'no raw signal')
        p=b.mean(0)
        pos=top[0].mean(0);part=top[1].mean(0)
        rx=np.argsort(-pos)
        return dict(cross_mean=float(p.mean()),positive_mean=float(pos.mean()),
            top_frames=[frames[i] for i in rx[:5]],top2_positive_share=float(pos[rx[:2]].sum()/pos.sum()),
            top_001_positive_share=float(part.sum()/pos.sum()),
            cross_frame_loss={f:float(x) for f,x in zip(frames,p)})
    priorbg=np.array([[prior[f]['regions']['bg']['I'] for f in FRAMES]])
    before=concentrated(priorbg,[np.array([[prior[f]['positive']['bg'][k] for f in FRAMES]])
                    for k in ('mse','top_per_pixel')],FRAMES)
    before['old_pair_share']=float(priorbg[:,[1,14]].sum()/priorbg.sum()) if priorbg.sum()>1e-12 else None
    before['selected']={f:{q:prior[f]['regions']['bg'][q] for q in ('I','S','M','D','noC','noO')}
            for f in FRAMES}
    now=concentrated(get('regions','bg','I'),[get('positive','bg',k) for k in ('mse','top_per_pixel')],NEW)
    z=comp['foreground']['M-I']
    dec=classify(z['psnr'],z['mae'],red['bg']['M'],red['bg']['noC'])
    return dict(metrics=metrics,paired=comp,loss_change=red,attribution=attr,old_dense=before,
         new_dense=now,decision=dec)
def pixels(work,repo):
    rows={}
    for tag,(s,frames) in JOBS.items():
        rec=read(repo/OUT/'jobs'/(tag+'.json'));rows[tag]={}
        for f in frames:
            p=work/tag/(f+'.npz')
            need(sha(p)==rec['frames'][f]['hash'],'image hash')
            rows[tag][f]=dense(p)
    return rows
def thin(repo):
    d=repo/OUT
    m=read(d/'manifest523.json')
    need(m['assets_after'] and m['plan']==sha(d/'plan523.json'),'manifest')
    for f,h in m['files'].items():read(d/f,h)
    z=collect(read(d/'rows523.json'));equal(z,read(d/'scores523.json'))
    return z
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--repo',type=Path,default=Path('.'));a.add_argument('--thin',action='store_true')
    args=a.parse_args();repo=args.repo.resolve();z=thin(repo)
    if not args.thin:
        import run523
        ph,w=run523.locked(repo,True)
        run523.validate(repo,w,ph,False)
        equal(historical(repo),read(repo/OUT/'historical523.json'))
        equal(pixels(w,repo),read(repo/OUT/'rows523.json'))
    print('Replay OK',('thin' if args.thin else 'pixels'),z['decision'])
