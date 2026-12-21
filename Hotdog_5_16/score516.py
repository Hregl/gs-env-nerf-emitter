"""Reader for Hotdog exports. J/SU/Nold are §5.14 schema aliases only.
No reliance on the Head asset locks. See RUN_5_16.md for the required native probes.
"""
from pathlib import Path
import argparse, json
import numpy as np
from audit516 import BASE,HN,CONFIG,ENVS,SEEDS,TEST,read,dump,need,target,old_modules,digest,match_bytes
NAME='hotdog-diffuse_bedroom_v2'
CAPTURE='hotdog-diffuse_in_bedroom_v2_rotated'
def hash64(x):
    return isinstance(x,str) and len(x)==64 and all(t in '0123456789abcdef' for t in x)
def check_sources(root,a):
    for k in ['novel']+list(ENVS):
        sub='novel' if k=='novel' else 'relight'
        c=read(root/sub/'credentials'/('credentials_'+('' if k=='novel' else k+'_')+a+'.json'))
        dataset=c['eval_dataset']
        path=dataset['data_root'].replace('\\','/').rstrip('/').split('/')[-1]
        need(path==(CAPTURE if k=='novel' else 'hotdog-diffuse_in_'+k),('wrong dataset',k,path))
        if k=='novel':
            need(c['process']['peak_gpu_mib']>0,'missing GPU memory')
            peak=int(c['process']['peak_gpu_mib'])
        else:
            need(c['relight_env']['config_gs_env_checkpoint'] is None,'XML with active GS')
    return peak
def replay_anchor(n,ref):
    m=np.array([[ref['novel'][k] for k in ('psnr','ssim','lpips')]]+
       [[ref['relight'][e][k] for k in ('psnr','ssim','lpips')] for e in ENVS])
    act=np.vstack([n['novel'][:,0,:3].mean(0),n['relight'][:,:,:3].mean(1)])
    d=act-m
    need(np.all(np.abs(d)<=np.array([.01,1e-4,1e-4])),('Hotdog HN comparability review',d.tolist()))
    return d.tolist()
def contrast_set(sc,u,j,n):
    return {'HU-HN':sc.contrast(u,n),'HU-HJ':sc.contrast(u,j),'HJ-HN':sc.contrast(j,n)}
def decide(per,pooled,ratios):
    def ok(p,t):
        z=pooled[p][t]['psnr']
        return (all(per[str(s)][p][t]['psnr']['mean']>0 for s in SEEDS) and z['ci'][0]>0 and
                (t=='novel' or all(x['mean']>0 for x in z['by_env'].values())))
    aux=pooled['HU-HN']['novel']
    return dict(primary_relight=ok('HU-HN','relight'),shell_increment=ok('HU-HJ','relight'),
           all_relight_means_better=all(s*y['mean']>0 for k,s in
               zip(['psnr','ssim','lpips','fg_srgb_mae'],[1,1,-1,-1])
               for y in pooled['HU-HN']['relight'][k]['by_env'].values()),
           novel_psnr=ok('HU-HN','novel'),novel_faster=min(ratios)>1,
           novel_overall=ok('HU-HN','novel') and min(ratios)>1 and aux['ssim']['mean']>0 and
                aux['lpips']['mean']<0 and aux['fg_srgb_mae']['mean']<0)
def validate_locks(plan,assets,lock,sc):
    need(plan['base']==BASE and plan['seeds']==list(SEEDS) and plan['scene']==NAME,'wrong plan')
    need(plan['hn']['checkpoint']==HN and plan['hn']['config']==CONFIG,'original Hotdog reference')
    need(all(plan['hn'][k] is None for k in ('direction','light')),'replaced native emitter')
    need(assets['n_shell']>=2 and assets['n_local']>0 and assets['n_shell']+assets['n_local']==4608,'grid size')
    need(assets['fit_seed']==42 and assets['J']!=assets['SU'] and
         all(hash64(assets[x]) for x in ('direction','J','SU','geometry','near_tensor')),'lights not frozen')
    need(assets['direction']!=sc.DKEY,'Head direction key reused')
    need(set(lock['seeds'])==set(map(str,SEEDS)),'training seeds')
    seen={HN}
    for s in SEEDS:
        z=lock['seeds'][str(s)]
        need(z['schedule_sha256']==sc.schedule_hash(s) and hash64(z['u0']) and z['u0'] not in seen,'u0 or schedule')
        seen.add(z['u0'])
        for a in ('SU','J'):
            arm=z['locks'][a]
            need(arm['light']==assets[a] and arm['direction']==assets['direction'] and
                 arm['checkpoint'] not in seen and hash64(arm['checkpoint']) and hash64(arm['config']),'binding')
            seen.add(arm['checkpoint'])
        need(z['updates']=={'SU':320,'J':320} and z['paired_steps_verified'] is True,'updates')
def score(repo,root):
    sc=old_modules(repo)
    old,_,_=sc.previous(repo)
    plan=read(root/'plan516.json')
    assets=read(root/'lights516.json')
    lock=read(root/'endpoints516.json')
    match_bytes(root/'plan516.json',assets['plan_sha256'])
    match_bytes(root/'lights516.json',lock['lights_sha256'])
    validate_locks(plan,assets,lock,sc)
    data=plan['data']
    hashes={data['relight'][e]['transforms_sha256'] for e in ENVS}
    need(len(hashes)==1 and all(hash64(t) for t in hashes),'check relight pose/order and hashes')
    need(hash64(data['transforms_sha256']),'capture camera hash')
    table,per,systems,peaks,ratios={}, {}, {}, {}, []
    # Isolated update of the expected XML transform hash for this dataset only.
    prev=sc.TRANSFORM
    def collect(path,alias,name,bind):
        peaks[name]=check_sources(path,alias)
        z=sc.collect(path,alias,bind,old,data,table)
        systems[name]=sc.absolute(z)
        return z
    try:
        sc.TRANSFORM=next(iter(hashes))
        old_lk=dict(plan['hn'])
        old_lk['config']=plan.get('hn_config_actual_sha256',CONFIG)
        n=collect(root/'HN','Nold','HN',{'locks':{'Nold':old_lk}})
        gaps=replay_anchor(n,target(repo))
        raw=read(repo/'results/hotdog_train/novel256/official.json')['per_frame']
        truth=np.asarray([[r[k] for k in ('psnr','ssim','lpips')] for r in raw])
        d=np.abs(n['novel'][:,0,:3]-truth).max(0)
        need(np.all(d<=[.01,1e-4,1e-4]),('HN per-camera anchor',d.tolist()))
        u,j=[],[]
        for s in SEEDS:
            key=str(s)
            ref=lock['seeds'][key]
            path=root/('s'+key)
            u.append(collect(path,'SU',key+'_HU',ref))
            j.append(collect(path,'J',key+'_HJ',ref))
            per[key]=contrast_set(sc,u[-1],j[-1],n)
            ratios.append(float(n['hot'].mean()/u[-1]['hot'].mean()))
        pooled=contrast_set(sc,sc.average(u),sc.average(j),n)
    finally:
        sc.TRANSFORM=prev
    return dict(scene=NAME,base=BASE,records=700,credentials=28,
        reference_delta=gaps,novel_anchor_maxabs=d.tolist(),systems=systems,
        novel_peak_mib=peaks,by_seed=per,pooled=pooled,hot_HN_over_HU=ratios,
        verdict=decide(per,pooled,ratios),bootstrap='camera clusters, 20000 draws, rng 515; conditional on fixed seeds and scenes',
        endpoints_sha256=digest((root/'endpoints516.json').read_bytes()))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--root',type=Path)
    args=ap.parse_args()
    repo=args.repo.resolve()
    root=args.root or repo/'results/hotdog_transfer_516'
    z=score(repo,root)
    dump(root/'scores516.json',z)
    print(json.dumps(z['verdict'],indent=2))

