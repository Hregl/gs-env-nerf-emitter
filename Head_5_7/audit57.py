"""§5.6 audit using only JSON from 767dadc. No checkpoint or image access."""
import argparse
import json
from pathlib import Path
import numpy as np

FRAMES="0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
SEEDS=('1','1001')
HOSTS=('gs','nerf')
METRICS=('psnr','fg_srgb_psnr','fg_srgb_psnr_raw','fg_srgb_mae','ssim','lpips')
TAGS=('A','Gn','Un','B','P','F','H','M')


def check(ok, note):
    if not ok:
        raise ValueError(note)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def scores(d,host,tag):
    check((d['host'],d['light'],d['spp'],d['spp_per_batch'])==(host,tag,256,64),'protocol')
    check(d['seed_sequences']=={s:list(range(int(s),int(s)+4)) for s in SEEDS},'seed sequence')
    f=d['frames']
    check(sorted(f)==FRAMES,'frame set')
    for i,k in enumerate(FRAMES):
        check(f[k]['group']==(i//4)*90 and set(f[k]['seeds'])==set(SEEDS),k)
    v=np.asarray([[[f[k]['seeds'][s][m] for m in METRICS] for s in SEEDS] for k in FRAMES],float)
    check(v.shape==(16,2,6) and np.isfinite(v).all(),'score shape / non-finite')
    return v


def summary(v,visible):
    y=v[:,:,0].mean(1)
    ids=np.random.default_rng(57).integers(0,4,(10000,4,4))+4*np.arange(4)[None,:,None]
    return dict(mean=dict(zip(METRICS,v.mean((0,1)).tolist())),
                median_db=float(np.median(y)),wins=int((y>0).sum()),
                ci95=np.percentile(y[ids].mean((1,2)),[2.5,97.5]).tolist(),
                seed_db=v[:,:,0].mean(0).tolist(),frame_db=dict(zip(FRAMES,y.tolist())),
                group_db=y.reshape(4,4).mean(1).tolist(),
                group_seed_db=v[:,:,0].reshape(4,4,2).mean(axis=1).tolist(),
                visible_db=float(y[visible].mean()),hidden_db=float(y[~visible].mean()))


def main(repo):
    root=Path(repo)/'results'/'head_attribution_56'
    masks=read(root/'mask56.json')['frames']
    vis=np.array([masks[k]['Ygt20_px']>0 for k in FRAMES])
    check(vis.sum()==8,'check L20')
    ar=read(root/'analysis56.json')
    b=read(root/'build56.json')
    q=np.asarray(b['q_frames'],float)
    g=np.asarray(b['calib_groups'])
    check(q.shape==(32,13) and len(np.unique(g))==4,'calibration order')
    np.testing.assert_allclose(q.mean(0),b['q'],rtol=1.e-10)
    out=dict(source='767dadc',group_order=[0,90,180,270],scored_images=0,
             visible=[k for k,m in zip(FRAMES,vis) if m],
             calibration_only={},hosts={},old_additivity_keys={k:list(v) for k,v in ar['additivity'].items()})
    for j,k in [('Gn','B'),('Un','A'),('H','A'),('F','P')]:
        z=np.stack([q[g==i].mean(0) for i in out['group_order']])
        a=z@b['near_rgb'][j]
        ref=z@b['near_rgb'][k]
        check((ref>0).all(),'dark reference')
        d=a/ref-1
        out['calibration_only'][j+'-'+k]=dict(signed_rgb=d.tolist(),
           max_channel_by_group=abs(d).max(1).tolist(),
           old_mixed_denominator=(abs(a-ref).max(1)/ref.min(1)).tolist())
    for host in HOSTS:
        data={}
        for tag in TAGS:
            d=read(root/'eval'/(host+'_'+tag+'.json'))
            check(d['mix']==('lamp_nerf' if tag=='M' else 'none'),'mode')
            data[tag]=scores(d,host,tag)
            out['scored_images']+=data[tag].shape[0]*data[tag].shape[1]
        a={}
        for key,j in ar['hosts'][host]['paired'].items():
            t,u=key.split('-')
            a[key]=summary(data[t]-data[u],vis)
            np.testing.assert_allclose(a[key]['mean']['psnr'],j['mean'],atol=1e-10,rtol=0.)
            np.testing.assert_allclose(a[key]['group_db'],j['group_means'],atol=1e-10,rtol=0.)
        for name,p,f,h in [('B','Gn','B','Un'),('F','P','F','H')]:
            a['spatial_'+name]=summary(.5*(data[f]-data[p]+data[h]-data['A']),vis)
        out['hosts'][host]=a
    px=read(root/'attr56_0128.json')['pixels']
    ring=sorted([p for p in px if p['in_S20ring15']], key=lambda p:-p['F'])[:9]
    out['attr0128']=dict(n=len(px),unique_stored_idA_pairs=len({tuple(p['idA']) for p in px}),
       n_top9_with_positive_compF=sum(p['compF']>0 for p in ring),
       sum_center_over_render=sum(p['compF'] for p in ring)/sum(p['F'] for p in ring),
       warning='Saved IDs are misindexed. Pixel-center vs 256 spp is descriptive, not a path share.')
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',required=True,type=Path)
    ap.add_argument('--out',default=Path('local57.json'),type=Path)
    args=ap.parse_args()
    out=main(args.repo)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('scored images',out['scored_images'])
    print('H/A: max channel drift by calibration group',out['calibration_only']['H-A']['max_channel_by_group'])
    for h in HOSTS:
        s=out['hosts'][h]['M-A']
        print(h,'M-A: mean / median / visible / hidden',s['mean']['psnr'],s['median_db'],s['visible_db'],s['hidden_db'])
