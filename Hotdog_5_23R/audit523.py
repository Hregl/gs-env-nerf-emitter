"""Independent audit of the archived quadratic background losses. No fitting or model writing."""
import argparse,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Hotdog_5_22'))
import audit522 as old
import score522
from audit522 import read,save,need,sha,sig,equal,FRAMES,SEEDS,TOKEN,sc,prev
BASE='f9d43d7fee12c6338110e3f812dd3443e853e868'
PH='a8f7d8ed85447d5ff2257ae5c160e664d2913f2e954dd86876584c437284e596'
MAN='61a08fc008bfc7cb31443576558969dc262223b26509aa6798d8e2033efcc5d7'
OUT=Path('results/hotdog_near_523')
def ceiling(t):
    # Axes camera, lamp, channel, (a,b,c). Ratio of sums. Cross moments may be signed.
    a,b,c=np.moveaxis(t,-1,0)
    need(np.isfinite(t).all() and np.min(a)>0 and c.sum()>0,'not strictly convex')
    return float((b*b/a).sum()/c.sum())
def diagnostic(z):
    s,f=(np.asarray(z['stats'][k],float) for k in ('shell','all'))
    need(z['frames']==FRAMES and s.shape==f.shape==(16,2,3,3),'order or shape')
    need(np.array_equal(s[...,2],f[...,2]),'different loss bases')
    r=s[...,2].mean((1,2));p=r/r.sum()
    need(r.min()>0,'nonpositive frame total')
    ix=np.argsort(-p)
    # Bounds on reductions only. Never use a solution of these quadratics as a model.
    bounds={name:ceiling(t) for name,t in [
        ('tied',s.mean((0,1,2))),('lamp',s.mean((0,2))),('lamp_rgb',s.mean(0)),
        ('camera_lamp',s.mean(2)),('camera_lamp_rgb',s)]}
    need(np.min(np.diff(list(bounds.values())))>=-1e-11,'nested bounds')
    for k0,v in [('shell',s),('all',f)]:
        for name in ('gray','rgb'):
            q=z['coefficients'][k0+'_'+name]
            g=np.array(q['held_out'])
            a,b,c=np.moveaxis(v.reshape(4,4,2,3,3).mean(1),-1,0)
            loss=(a*(g-1)**2+2*b*(g-1)+c).mean(-1)
            equal(loss.tolist(),q['loss1']);equal(1.-float(loss.mean()/c.mean()),q['relative_drop'])
    return dict(max_drop=bounds,relative_by_frame={FRAMES[i]:float(p[i]) for i in ix},
        top2=float(p[ix[:2]].sum()),top5=float(p[ix[:5]].sum()),
        groups=p.reshape(4,4).sum(1).tolist(),J_U_global_max=[ceiling(s[:,i].mean((0,1))) for i in range(2)],
        min_curvature=float(s[...,0].min()),threshold_feasible=bool(bounds['camera_lamp_rgb']>=.01),
        signed_near_dot_residual=float((f[...,1]-s[...,1]).sum()/s[...,2].sum()))
def audit(repo):
    d=repo/old.OUT
    m=read(d/'manifest522.json',MAN)
    need(m['plan']==PH and len(m['files'])==25 and m['assets_after'],'manifest')
    p=read(d/'plan522.json',PH)
    for k,h in p['package'].items():
        b=(repo/'Hotdog_5_22'/k).read_bytes()
        need(h in (old.digest(b),old.digest(b.replace(b'\r\n',b'\n'))),('old source',k))
    decision=score522.thin(repo)
    need(decision['branch']=='no_reliable_background_gain' and not decision['background_pass']
         and decision['transfer_both'] and not decision['mechanism_supported'],'old decision')
    cost=read(d/'cost522.json')
    need(cost['n_processes']==8,'old jobs')
    total=0
    for lane,fn,n in [('pilot','pilot522',96),('jobs','verify522',576)]:
        q=read(d/(fn+'.json'))
        need(q['ok'] and q['plan']==PH and q['n_renders']==n and q['neural_calls']==0
             and q['gs_calls']>0 and q['max_rel_l1']<=1e-5,'old checks')
        total+=q['n_renders']+q['n_restore']
    need(total==680,'old renders')
    s=read(d/'scores522.json')
    direct={g:s['calibrated'][g]['shell_gray']['means'][g+'0']['psnr']-
              s['baseline'][g]['means'][g+'0']['psnr'] for g in 'JU'}
    return dict(files=25,native=total,branch=decision['branch'],native_foreground_delta=direct,
             **diagnostic(read(d/'gains522.json')))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--repo',type=Path,default=Path('.'))
    r=audit(a.parse_args().repo.resolve());equal(r,read(HERE/'reference523.json'))
    print('Archive and bootstrap OK',r)
