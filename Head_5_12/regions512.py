"""Per-frame, per-seed regional metrics. Feed verified linear RGB exported by the native renderer."""
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion
from audit512 import need

def srgb(x):
    y=np.clip(x,0.,1.)
    return np.where(y<=.0031308,12.92*y,1.055*y**(1./2.4)-.055)

def masks(fg,obj_count,cam_count):
    fg,a,b=map(np.asarray,(fg,obj_count,cam_count))
    need(fg.shape==a.shape==b.shape and fg.dtype==np.bool_ and a.dtype.kind in 'iu' and
         b.dtype.kind in 'iu' and (a>=0).all() and (b>=0).all(),'region masks')
    s=np.ones((5,5),bool)
    pure=(a>0)&(b==0)
    mix=(a>0)&(b>0)
    cam=(a==0)&(b>0)
    er=binary_erosion(fg,s,border_value=1)
    out=dict(fg=fg,bg=~fg,eroded_fg=er,inner_fg=fg&~er,pure_obj_fg=fg&pure,
             mixed_fg=fg&mix,cam_only_fg=fg&cam,empty_fg=fg&~(pure|mix|cam),
             mixed_bg=~fg&mix,cam_only_bg=~fg&cam)
    need(np.array_equal(sum(out[k].astype(int) for k in ['pure_obj_fg','mixed_fg','cam_only_fg','empty_fg']),fg),'coverage')
    return out

def region_metrics(im,gt,regions):
    im,gt=map(lambda a:np.asarray(a,float),(im,gt))
    need(im.shape==gt.shape==regions['fg'].shape+(3,) and np.isfinite(im).all() and np.isfinite(gt).all(),'images')
    d=im-gt
    s=srgb(im)-srgb(gt)
    result={}
    for name,m in regions.items():
        v=dict(pixels=int(m.sum()))
        if v['pixels']:
            for tag,r in [('linear',d[m]),('srgb',s[m])]:
                v[tag+'_mae']=float(np.abs(r).mean())
                v[tag+'_mse']=float((r*r).mean())
                v[tag+'_sse']=float((r*r).sum())
        result[name]=v
    return result

def closure(j,full,p,q,mask):
    j,full,p,q=map(lambda x:np.asarray(x,dtype=float),(j,full,p,q))
    need(j.shape==p.shape==q.shape==full.shape==mask.shape+(3,) and mask.dtype==np.bool_ and mask.any(),'closure mask')
    d=(full-j)[mask]; a=(p-j)[mask]; b=(q-j)[mask]
    need(all(np.isfinite(u).all() for u in [d,a,b]),'closure NaN')
    norm=lambda x:float(np.abs(x).sum())
    residual=norm(d-a-b)
    return dict(base_rel=residual/max(norm(j[mask]),1.e-12),
                effect_rel=residual/max(norm(a)+norm(b),1.e-12),abs_sum=residual,
                parts_l1=norm(a)+norm(b),max_abs=float(np.max(abs(d-a-b))))
