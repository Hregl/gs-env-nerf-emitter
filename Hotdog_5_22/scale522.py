"""Pure NumPy. Coefficients only use training background. No optimizer, no per-view parameter."""
import numpy as np
from audit522 import need,FRAMES,SEEDS,sc
L='JU'
ARMS=('shell_gray','shell_rgb','all_gray','all_rgb')
PRIMARY=ARMS[0]
NBOOT=10000
def counts(n=NBOOT):
    # Row zero = original cameras, each other row samples four within each rotation.
    rng=np.random.default_rng(522)
    picks=rng.integers(0,4,(n,4,4))
    reps=(picks[...,None]==np.arange(4)).sum(2)
    return np.concatenate([np.ones((1,4,4)),reps],0)
def groupmean(c,x):
    # x=[frame,...], output [bootstrap,rotation,...]; preserve camera clustering
    need(len(x)==16 and c.shape[1:]==(4,4),'group means')
    return np.einsum('bgi,gi...->bg...',c*.25,x.reshape(4,4,*x.shape[1:]))
def bychannel(a,b):
    return .5*((a[0]*b[1]).mean(0)+(a[1]*b[0]).mean(0))
def bg_stats(lamps,near,y,all_light=False):
    # lamps contains two [draw, background pixel, channel] arrays. No foreground target here.
    need(y.ndim==2 and len(y)>0 and y.shape[1]==3 and np.isfinite(y).all(),'bg target')
    need(all(v.shape==(2,*y.shape) and np.isfinite(v).all() for v in [*lamps.values(),near]),'bg masks')
    w=(1+np.maximum(0,y@np.array([.2126,.7152,.0722])))[:,None]**-2
    out=[]
    for l in L:
        x=lamps[l] if all_light else lamps[l]-near
        r=lamps[l]-y
        out.append(np.stack([bychannel(x*w,x),bychannel(x*w,r),bychannel(r*w,r)],axis=-1))
    return np.array(out)
def fit(t,rgb):
    # [...,2 lamps,3 channels,3 moments] -> [...,lamp,3]
    z=t if rgb else t.sum(-2,keepdims=True)
    a,b=z[...,0],z[...,1]
    valid=np.isfinite(z).all(-1)&(a>1e-12)
    raw=1-np.divide(b,a,out=np.zeros_like(b),where=valid)
    good=valid&(raw>=.5)&(raw<=2.)
    shape=t.shape[:-1]
    return tuple(np.broadcast_to(v,shape) for v in (raw.clip(.5,2.),good,raw))
def fold(t,rgb):
    train=np.stack([t[:,[i for i in range(4) if i!=g]].mean(1) for g in range(4)],axis=1)
    return fit(train,rgb)
def bgloss(t,g):
    d=g-1
    return (t[...,2]+d*(2*t[...,1]+t[...,0]*d)).mean(-1)
def pc(x):
    return np.percentile(x,[2.5,97.5],axis=0).tolist()
def relative(before,after):
    ok=before>1e-12
    return np.divide(before-after,before,out=np.zeros_like(before),where=ok),ok
def calibrate(x,c,arm,return_tied=False):
    rgb=arm.endswith('rgb')
    t=groupmean(c,x)
    g,ok,raw=fold(t,rgb)
    same,shared_ok,_=fold(t.mean(2,keepdims=True),rgb)
    tied=np.broadcast_to(same,g.shape)
    orig=bgloss(t,1.);new=bgloss(t,g);null=bgloss(t,tied)
    extra,stable=relative(null.mean((1,2)),new.mean((1,2)))
    extra_ci=pc(extra[1:]) if stable.all() else None
    gain,usable=relative(orig.mean((1,2)),new.mean((1,2)))
    per,h=relative(orig[0].mean(0),new[0].mean(0))
    full,legal,_=fit(t[0].mean(0),rgb)
    good=ok.all((1,2,3))&shared_ok.all((1,2,3))&usable&stable
    clean=bool(good[0] and good[1:].mean()>=.99 and h.all())
    ci=pc(gain[1:]) if usable.all() else None
    better=int((orig[0].mean(1)>new[0].mean(1)).sum())
    bg=bool(clean and ci is not None and ci[0]>0 and gain[0]>=.01 and per.min()>=-.01 and better>=3 and
            extra_ci is not None and extra_ci[0]>0 and extra[0]>0)
    rec=dict(axis='rotation, J/U, RGB',held_out=g[0].tolist(),unbounded=raw[0].tolist(),
         all16_diagnostic_only=full.tolist(),valid_full=bool(legal.all()),all_folds_valid=bool(ok[0].all()),
         relative_drop=float(gain[0]) if usable[0] else None,relative_ci=ci,
         relative_by_lamp=per.tolist() if h.all() else None,loss0=orig[0].tolist(),loss1=new[0].tolist(),
         bootstrap_bad=int((~good[1:]).sum()),bootstrap_bad_den=int((~usable[1:]).sum()),
         better_groups=better,clean=clean,bg_supported=bg)
    rec.update(tied_held_out=same[0,:,0].tolist(),tied_loss=null[0].tolist(),
        drop_vs_tied=float(extra[0]) if stable[0] else None,drop_vs_tied_ci=extra_ci)
    return (g,rec,tied) if return_tied else (g,rec)
def change(im,near,g,whole):
    return im*g if whole else im+(im-near)*(g-1)
def adj(c,n,g,whole):
    return {k:change(v,n[k[1]],g[L.index(k[0])],whole) for k,v in c.items()}
def matrix(c,n,y,whole):
    # For every channel, L' = L - (g_J-1) X_J + (g_U-1) X_U.
    j,u=[.5*(c[l+'J']+c[l+'U']) for l in L]
    d=0. if whole else .5*(n['J']+n['U'])
    a=np.stack([u-j,d-j,u-d,np.broadcast_to(y,j.shape)])
    z=np.einsum('ipc,jpc->cij',a[:,0],a[:,1],optimize=True)/len(y)
    return .5*(z+z.swapaxes(-1,-2))
def moment(z,g):
    # z [B,4,3,4,4]; g [B,4,2,3]
    v=np.stack([np.ones_like(g[:,:,0]),g[:,:,0]-1,g[:,:,1]-1],-1)
    power=np.einsum('bgci,bgcij,bgcj->bgc',v,z[...,:3,:3],v).mean(-1)
    dot=(v*z[...,:3,3]).sum(-1).mean(-1).sum(-1)
    scale=dot/z[...,3,3].mean(-1).sum(-1)
    return power,scale
def transfer(x,c,g,tied=None):
    z=groupmean(c,x)
    q,a=moment(z,np.ones_like(g));v,b=moment(z,g)
    change_q,ok=relative(q.mean(1),v.mean(1))
    change_a,valid=relative(np.abs(a),np.abs(b))
    qci=pc(change_q[1:]) if len(c)>1 and ok.all() else None
    aci=pc(change_a[1:]) if len(c)>1 and valid.all() else None
    tq,ta=moment(z,np.ones_like(g) if tied is None else tied)
    vs_tied,tok=relative(tq.mean(1),v.mean(1))
    ti=pc(vs_tied[1:]) if len(c)>1 and tok.all() else None
    success=bool(ti is not None and ti[0]>0 and vs_tied[0]>=.10 and qci is not None and aci is not None and qci[0]>0 and aci[0]>0 and
         change_q[0]>=.20 and change_a[0]>=.25 and (v[0]<q[0]).sum()>=3)
    return dict(tied_LL=float(tq[0].mean()),tied_axis=float(ta[0]),
        drop_vs_tied=float(vs_tied[0]) if tok[0] else None,drop_vs_tied_ci=ti,
        LL=[float(q[0].mean()),float(v[0].mean())],axis=[float(a[0]),float(b[0])],
        LL0_groups=q[0].tolist(),LL1_groups=v[0].tolist(),
        LL_drop=float(change_q[0]) if ok[0] else None,LL_ci=qci,
        abs_axis_drop=float(change_a[0]) if valid[0] else None,axis_drop_ci=aci,passes=success)
def closure(expected,actual,tol=1e-5):
    need(expected.shape==actual.shape and np.isfinite(actual).all(),'closure shape')
    e=float(np.abs(expected-actual).sum()/max(float(np.abs(expected).sum()),1e-12))
    need(e<=tol,('closure',e))
    return e
def decision(bg,fg):
    a=bg[PRIMARY];b=fg[PRIMARY]
    agreed=all(b[g]['pooled']['passes'] and b[g]['seeds_positive'] for g in L)
    if not a['clean']:result='unstable_background_fit'
    elif not a['bg_supported']:result='no_reliable_background_gain'
    elif not agreed:result='background_only_or_weak_transfer'
    else:result='shared_shell_scale_supported'
    return dict(primary=PRIMARY,branch=result,background_pass=a['bg_supported'],
        transfer_both=agreed,mechanism_supported=result=='shared_shell_scale_supported',
        full_training_allowed=False,quality_claim=False,model_selected=False)
