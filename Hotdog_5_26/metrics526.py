"""Paired diagnostics on already rendered HU pixels. No fitting or sampling."""
import numpy as np
from audit526 import FRAMES,TAGS,SEEDS,need,equal,digest,boot,describe

LIMITS=dict(min_db=.20,min_ci=0.,min_worst_group=-.10,bg_guard=-.10,min_good_groups=3)
FIELDS=['psnr','mae','mse','linear_psnr','linear_mae','linear_mse']
def srgb(x):
    f=np.clip(np.asarray(x,np.float64),0.,1.)
    return np.where(f<=.0031308,12.92*f,1.055*f**(1/2.4)-.055)
def db(e):return -10.*np.log10(np.maximum(1e-30,e))
def average(x):
    need(x.shape[0]==2,'two disjoint draws required')
    return .5*(x[0].astype(np.float64)+x[1].astype(np.float64))
def inputs(img,shape=(512,512)):
    need(img.shape==tuple(shape)+(3,) and img.dtype==np.float32 and np.isfinite(img).all(),'invalid RGB')
def fingerprint(x):return digest(np.ascontiguousarray(x).tobytes())
def valid(z,meta,shape=(512,512)):
    for k in ('gt','fg','bg'):
        need(fingerprint(z[k])==meta[k],('digest',k))
    f=z['fg'];b=z['bg']
    need(f.dtype==b.dtype==bool and f.shape==b.shape==shape and not np.any(f&b),'mask')
    for name in ('fg','bg'):
        need(0<int(z[name].sum())==meta['n_'+name],('pixel count',name))
    inputs(z['gt'],shape)
    for k in ('I','S'):
        need(z[k].shape==(2,)+shape+(3,),'stack')
        for x in z[k]:inputs(x,shape)

def loss(x,y):
    need(x.shape==y.shape and x.ndim==2 and x.shape[1]==3 and len(y)>0,'pixels')
    r=x.astype(float)-y.astype(float)
    d=srgb(x)-srgb(y)
    m=float(np.mean(d*d));u=float(np.mean(r*r))
    return dict(psnr=float(db(m)),mae=float(np.mean(abs(d))),mse=m,
                linear_psnr=float(db(u)),linear_mae=float(np.mean(abs(r))),linear_mse=u)
def pair(x,y):
    m=[loss(t,y) for t in x]
    need(len(m)==2,'pair')
    return {k:[v[k] for v in m] for k in FIELDS}
def terms(r):
    a,b=r
    mean=float(np.mean((a*a+b*b)*.5))
    cross=float(np.mean(a*b))
    half=float(.5*np.mean((a-b)**2))
    merged=float(np.mean(((a+b)*.5)**2))
    equal(mean,cross+half,'MSE');equal(merged,mean-.5*half,'merge')
    return dict(single=mean,cross=cross,half=half,avg_space=merged)
def components(i,s):
    # I and S share paths. Retain signed covariance, including negative shares.
    di=i[0].astype(float)-i[1].astype(float)
    ds=s[0].astype(float)-s[1].astype(float)
    dn=di-ds
    near=float(.5*np.mean(dn*dn));far=float(.5*np.mean(ds*ds))
    cov2=float(np.mean(dn*ds));tot=float(.5*np.mean(di*di))
    equal(near+far+cov2,tot,'component closure')
    return dict(total=tot,near=near,complement=far,cov2=cov2,
                near_alloc=near+.5*cov2,complement_alloc=far+.5*cov2)
def residuals(x,y):
    return srgb(x)-srgb(y)[None]
def endpoint_pair(x,y):
    # Matched draws have common seeds across endpoints. Use opposite draws for cross-products.
    need(x.shape==y.shape and x.shape[0]==2,'endpoint pair')
    a,b=x;c,d=y
    q=float(.5*np.mean(a*b+c*d))
    cross=float(.5*np.mean(a*d+b*c))
    dispersion=float(.25*np.mean((a-c)*(b-d)))
    same=float(.5*np.mean(a*c+b*d))
    cov=float(.5*np.mean((a-b)*(c-d)))
    avg=float(.25*np.mean((a+c)*(b+d)))
    equal(q,avg+dispersion,'endpoint closure')
    equal(avg,.5*(q+cross),'common part')
    equal(same,cross+cov,'correlated draws')
    return dict(within=q,opposite=cross,dispersion=dispersion,same=same,cov=cov,common=avg)

def analyze(z,prev,den=None):
    i=z['I'];s=z['S'];idx=z['fg']
    out={}
    if den is not None:
        need(den.shape==(3,)+i.shape[1:] and np.isfinite(den).all() and den.dtype==np.float32,'OptiX stack')
    for mask in ['fg','bg']:
        active=z[mask];y=z['gt'][active].astype(float);u=i[:,active].astype(float)
        if den is None:
            single=pair(u,y)
            merged=loss(average(u),y)
            stats=terms(u-y)
            old=prev[mask]['I']
            for k,key in [('mae','mae'),('psnr','psnr'),('linear_mse','raw_mse')]:
                equal(single[k],old[key],mask+' prior '+key)
            equal(stats['half'],old['half']);equal(stats['cross'],old['cross'])
            equal(merged['linear_mse'],stats['avg_space'])
            complement=s[:,active].astype(float)
            comp=pair(complement,y)
            for k,key in [('mae','mae'),('psnr','psnr'),('linear_mse','raw_mse')]:
                equal(comp[k],prev[mask]['S'][key],mask+' S '+key)
            split=components(u,complement);equal(split['total'],stats['half'])
            out[mask]=dict(single=single,merged=merged,linear=stats,
                           display=terms(residuals(u,y)),split=split)
        else:
            d=den[:2,active].astype(float);v=den[2,active].astype(float)
            out[mask]=dict(single=pair(d,y),merged=loss(v,y),post=loss(average(d),y),
                display=terms(residuals(d,y)),linear=terms(d-y))
    x=i[:,idx] if den is None else den[:2,idx]
    return out,residuals(x,z['gt'][idx])

def distribution(d,idx,lower=False):
    need(d.shape==(3,32) and np.isfinite(d).all(),'seed x camera')
    r=describe(d[1:].mean(0),idx,lower)
    r.update(seeds=d.mean(1).tolist(),all3=float(d.mean()),camera=dict(zip(FRAMES,d[1:].mean(0).tolist())))
    return r
def summarize(rows,paired,has_den):
    need(set(rows)==set(TAGS) and all(set(v)==set(FRAMES) for v in rows.values())
         and set(paired)==set(FRAMES),'join')
    idx=boot()
    out=dict(seed_order=SEEDS,main=SEEDS[1:],n_camera=len(FRAMES),areas={})
    for mask in ['fg','bg']:
        def field(key,k):
            return np.array([[rows[t][f][mask][key][k] for f in FRAMES] for t in TAGS],float)
        a={}
        for k in FIELDS:
            s=field('single',k);m=field('merged',k)
            need(s.shape==(3,32,2),'two draws')
            change=m-s.mean(2)
            lower=k not in ('psnr','linear_psnr')
            unit=dict(single=float(s[1:].mean()),merged=float(m[1:].mean()),
                      delta=distribution(change,idx,lower),
                      versus_draw=(m[1:,:,None]-s[1:]).mean((0,1)).tolist())
            if has_den:
                post=field('post',k)
                unit['post']=float(post[1:].mean())
                unit['post_minus_single']=distribution(post-s.mean(2),idx,lower)
                unit['merged_minus_post']=distribution(m-post,idx,lower)
                equal(unit['delta']['delta'],unit['post_minus_single']['delta']+
                      unit['merged_minus_post']['delta'],'comparisons')
            a[k]=unit
        for key in ['display','linear']+([] if has_den else ['split']):
            a[key]={k:float(field(key,k)[1:].mean()) for k in rows[TAGS[0]][FRAMES[0]][mask][key]}
        out['areas'][mask]=a
    out['endpoint_terms']={k:float(np.mean([paired[f][k] for f in FRAMES])) for k in paired[FRAMES[0]]}
    return out

def decision(raw,den):
    fg=den['areas']['fg'];d=fg['psnr']['delta']
    p=raw['areas']['fg']['psnr']['delta']
    b=den['areas']['bg']['psnr']['delta']
    ok=dict(effect=d['delta']>=LIMITS['min_db'],ci=d['ci'][0]>LIMITS['min_ci'],
        seeds=min(d['seeds'][1:])>0,rotation=sum(v>0 for v in d['groups'])>=LIMITS['min_good_groups']
            and min(d['groups'])>=LIMITS['min_worst_group'],
        loo=d['loo'][0]>0,mae=fg['mae']['delta']['delta']<0,background=b['delta']>=LIMITS['bg_guard'])
    return dict(outcome='consider_separate_budget_benchmark' if all(ok.values()) else 'stop_512_upgrade',
        gates=ok,raw_srgb_delta=p['delta'],den_srgb_delta=d['delta'],interaction=d['delta']-p['delta'],
        full_training_allowed=False,model_selected=False,quality_claim=False,test_access_allowed=False,
        xml_allowed=False)

