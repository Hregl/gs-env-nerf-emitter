"""Score six native Head systems. Input is a small JSON export described in RUN_5_14.md.
The exporter, not this scorer, must verify camera transforms, image provenance and routing.
"""
import argparse
from pathlib import Path
import numpy as np
from audit514 import ARMS,NEURAL,TEST,ENVS,PAIRS,read,dump,need,index,paired
META=['psnr','ssim','lpips','fg_srgb_mae']
REL=[f'{i:04d}' for i in range(20)]
SEEDS=(0,1000)
REF=Path(__file__).with_name('reference513.json')

def ordered(rows,keys):
    cols={}
    for row in rows:
        key=(row['frame'],row['seed'])
        need(key not in cols,('duplicate frame/seed',key))
        cols[key]=row
    need(set(cols)==set(keys),('pairing',set(cols)^set(keys)))
    return [cols[k] for k in keys]

def fetch(rows):
    a=np.array([[x[k] for k in META] for x in rows],dtype=float)
    need(np.isfinite(a).all() and (a[:,3]>=0).all(),'invalid metric')
    return a

def validate(data,t,ref,kind):
    lock=ref['locks'][t]
    need(data['arm']==t and data['step']==2319 and data['mode']==kind,(t,kind))
    need(data['checkpoint_sha256']==lock['checkpoint'] and data['source_config_sha256']==lock['config'],(t,'binding'))
    need(data['eval_use_mask'] is True and data['reloaded'] is True and data['training_updates']==0,'not frozen')
    if kind=='novel':
        for k,v in dict(spp=256,spp_per_batch=64,filter='box',primal_spp_mult=1,power_of_two=False,
                         denoise='optix_plain_no_gbuffer',width=512,height=512,light_sha256=lock['light'],
                         dir_key=lock['direction']).items():
            need(data[k]==v,(t,k))
        rows=ordered(data['rows'],[(f,s) for f in TEST for s in SEEDS])
        for i,r in enumerate(rows):
            need(r['group']==90*(i//10) and r['sensor_index']==i//2 and r['rotation_ok'] is True,(t,r['frame'],'pose'))
            need(r['seed_sequence']==list(range(r['seed'],r['seed']+4)),'seeds')
            need(r['fg_pixels']>0 and r['nerf_queries']==(4 if t in NEURAL else 0),(t,'queries or mask'))
            need(r['gs_query_rays']>=0 and (r['gs_query_rays']>0)==(t not in NEURAL),(t,'GS route'))
            need(r['dir_calls']>=0 and (r['dir_calls']>0)==(t in ('J','SF','SU')),(t,'direction route'))
        return fetch(rows).reshape(20,2,len(META)),[r['fg_pixels'] for r in rows]
    need(kind in ENVS and data['emitter']==kind and data['effective_spp']==512 and
         data['mock_zero_rotation'] is True and data['pre_mult_mask'] is False and data['eval_mode']=='all',
         (t,kind,'relight protocol'))
    rows=ordered(data['rows'],[(f,0) for f in REL])
    for r in rows:
        need(r['fg_pixels']>0 and r['nerf_queries']==r['gs_query_rays']==0,(t,kind,'capture light leak'))
    return fetch(rows),[r['fg_pixels'] for r in rows]

def rel_summary(z):
    # z[t] is [3 environments, 20 views, metric]. Equal environment weight.
    out={}
    for t,a in z.items():
        out[t]=dict(by_env={k:dict(zip(META,x.mean(0).tolist())) for k,x in zip(ENVS,a)},
                    macro=dict(zip(META,a.mean(1).mean(0).tolist())))
    dif={}
    for pair in PAIRS:
        l,r=pair.split('-');d=z[l]-z[r]
        dif[pair]=dict(macro=dict(zip(META,d.mean(1).mean(0).tolist())),
            by_env={k:dict(zip(META,x.mean(0).tolist())) for k,x in zip(ENVS,d)},
            wins_per_env={k:int((x[:,0]>0).sum()) for k,x in zip(ENVS,d)})
    return dict(means=out,contrasts=dif)

def run(folder,novel_only=False):
    ref=read(REF);a={};b={};masks={};timing={}
    for t in ARMS:
        for kind in ['novel']+([] if novel_only else ENVS):
            d=read(folder/kind/(t+'.json'))
            scores,m=validate(d,t,ref,kind)
            if kind not in masks:masks[kind]=m
            need(masks[kind]==m,(kind,'unequal mask counts'))
            if kind=='novel':
                a[t]=scores
                need(m[::2]==m[1::2],'mask depends on seed')
                if 'timing' in d:
                    tr=ordered(d['timing'],[(f,0) for f in TEST])
                    hot=np.array([x['hot_total_s'] for x in tr])
                    need((hot>0).all() and np.isfinite(hot).all(),'time')
                    timing[t]=dict(mean=float(hot.mean()),median=float(np.median(hot)),p90=float(np.percentile(hot,90)))
            else:b.setdefault(t,[]).append(scores)
    need(len(timing) in (0,6),'partial timing')
    diff={k:float(a['Nold'][:,0,i].mean()-ref['historical_novel'][k]) for i,k in enumerate(META[:3])}
    out=dict(base=ref['base'],primary='SF-Nold',matched='SF-N',secondary='SU',seeds=SEEDS,
        means={t:dict(zip(META,x.mean((0,1)).tolist())) for t,x in a.items()},
        paired=paired(a,TEST,index(5,514),META),
        Nold_seed0_minus_legacy=diff,novel_timing=timing,
        comparability_review=abs(diff['psnr'])>.01 or max(abs(diff[k]) for k in ['lpips','ssim'])>1e-4)
    if timing:
        out['hot_speedup']={t:{n:timing[n]['mean']/timing[t]['mean'] for n in ['Nold','N']} for t in ARMS if t not in NEURAL}
    if not novel_only:
        r=rel_summary({k:np.stack(v) for k,v in b.items()})
        gaps={e:r['means']['Nold']['by_env'][e]['psnr']-ref['historical_relight'][e] for e in ENVS}
        r['Nold_minus_legacy_psnr']=gaps
        out['comparability_review']|=any(abs(x)>.01 for x in gaps.values())
        out['relight']=r
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--novel-only',action='store_true')
    a=p.parse_args();summary=run(a.input,a.novel_only);dump(a.out,summary)
    for k in ['SF-Nold','SF-N','SU-Nold','J-A']:
        z=summary['paired'][k]['psnr'];print(k,z['mean'],z['ci'],z['positive'])
    print('Review historical anchor:',summary['comparability_review'])
