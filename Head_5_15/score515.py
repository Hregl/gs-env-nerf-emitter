"""Head 5.15. Recheck 5.14 CPU exports, then score fresh seeds in a separate namespace.
Requires the unchanged Head_5_14 scripts in the baseline repository. Python + NumPy.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path
import numpy as np

BASE = '382232c74e38ba4b5fca39a7574ddeb66a2b6ab8'
SEEDS = (123, 2027, 3407)
ARMS = ('SU', 'J')
MODES = ('novel', 'lythwood', 'ballroom', 'cathedral_prerotate')
MET = ('psnr','ssim','lpips','fg_srgb_mae')
DKEY = '6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887'
JFILE = '19ffadb6e0f650a074ca302b7349b99b26d60d5e7935dd9ebf27767040ab9ae7'
REL = [f'{i:04d}' for i in range(20)]
TRANSFORM='7bcdab93f1299b7ec880cd585fd823b2ce09bc31bc3dfc00d704b2dbc2747ab0'
def need(ok, why):
    if not ok:
        raise ValueError(str(why))
def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,d):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()
def previous(repo):
    p=repo/'Head_5_14'
    sys.path.insert(0,str(p))
    import score514 as old
    need(Path(old.__file__).resolve()==(p/'score514.py').resolve(),'stale scorer module')
    model=load(p/'reference513.json')
    for a in ARMS:
        need(model['locks'][a]['direction']==DKEY,'direction')
    return old,model,repo/'results'/'head_generalization_514'
def schedule(seed):
    rng=random.Random(seed)
    pool=[]
    result=[]
    for _ in range(320):
        batch=[]
        for _ in range(6):
            if not pool:
                pool=list(range(180))
            batch.append(pool.pop(rng.randrange(len(pool))))
        result.append(batch)
    return result
def schedule_hash(seed):
    return hashlib.sha256(json.dumps(schedule(seed),separators=(',',':')).encode()).hexdigest()

def ix(novel=False):
    # Each draw represents 20 camera IDs. Fixed scenes and training seeds.
    g=np.random.default_rng(515)
    if novel:
        return (g.integers(5,size=(20000,4,5))+5*np.arange(4)[None,:,None]).reshape(-1,20)
    return g.integers(20,size=(20000,20))
RI,NI=ix(),ix(True)
def summary(x,idx,sign=1):
    x=np.asarray(x,dtype=float)
    need(x.shape==(20,) and np.isfinite(x).all(),'20 valid paired differences required')
    return dict(mean=float(x.mean()),median=float(np.median(x)),
        ci=np.percentile(x[idx].mean(1),[2.5,97.5]).tolist(),
        wins=int((sign*x>0).sum()),ties=int((x==0).sum()),
        loo_mean_range=[float((x.sum()-x.max())/19),float((x.sum()-x.min())/19)],
        by_view=x.tolist())
def contrast(left,right):
    # novel [20,2,5], relight [3,20,4]. The fifth novel column is raw PSNR.
    n=left['novel']-right['novel']
    r=left['relight']-right['relight']
    need(n.shape==(20,2,5) and r.shape==(3,20,4),'axis error')
    out={'novel':{},'relight':{}}
    for j,k in enumerate(MET+('raw_psnr',)):
        s=-1 if k in ('lpips','fg_srgb_mae') else 1
        v=n[:,:,j]
        out['novel'][k]=dict(**summary(v.mean(1),NI,s),by_rotation=v.reshape(4,5,2).mean((1,2)).tolist(),
            by_render_seed=v.mean(0).tolist())
        if k=='raw_psnr':
            continue
        y=r[:,:,j]
        out['relight'][k]=dict(**summary(y.mean(0),RI,s),
            by_env={m:summary(t,RI,s) for m,t in zip(MODES[1:],y)},
            won_all=[f for f,ok in zip(REL,(s*y>0).all(0)) if ok],
            lost_all=[f for f,ok in zip(REL,(s*y<0).all(0)) if ok],
            leave_one_env_out=[float(np.delete(y,i,axis=0).mean()) for i in range(3)])
    return out
def average(inputs):
    return {k:np.stack([z[k] for z in inputs]).mean(0) for k in ('novel','relight','hot')}
def absolute(z):
    return dict(novel=dict(zip(MET+('raw_psnr',),z['novel'].mean((0,1)).tolist())),
                relight=dict(zip(MET,z['relight'].mean((0,1)).tolist())),
                by_env={e:dict(zip(MET,u.mean(0).tolist())) for e,u in zip(MODES[1:],z['relight'])},
                hot_s=float(z['hot'].mean()),hot_median_s=float(np.median(z['hot'])),
                hot_p90_s=float(np.percentile(z['hot'],90)))
def credential(c,k,a,row,data):
    novel=k=='novel'
    need(c['arm']==a and c['step']==2319 and c['mode']==('novel' if novel else 'relight'),('credentials',k,a))
    for key in ('source_config_sha256','checkpoint_sha256'):
        need(c[key]==row[key],('binding',a,k,key))
    g=c['guard']
    need(g['installed'] and g['train_cache_disabled'] and g['blocked']==[],('guard',a,k))
    need(c['torch_param_digest_before_eval']==c['torch_param_digest_after_eval'],('mutation',a,k))
    p=c['process']
    need(p['rows']==len(row['rows']) and p['completed' if novel else 'complete'],('partial',a,k))
    d=c['eval_dataset']
    expected=data if novel else data['relight'][k]
    need(d['transforms_sha256']==expected['transforms_sha256'] and d['cached_train_len']==0,('camera',a,k))
    frames=sorted({x['frame'] for x in row['rows']})
    poses=d['camera_pose_checks']
    need([x['frame'] for x in poses]==frames and all(0<=x['pose_max_abs_diff']<=1e-5 for x in poses),('poses',a,k))
    if not novel:
        need(c['env']==k and d['transforms_sha256']==TRANSFORM,('wrong XML data',a,k))
        need(c['param_digest_before_eval']==c['param_digest_after_eval'],('relight mutation',a,k))
        need(max(abs(t) for t in p['row_minus_official_mean'].values())<=1e-4,('XML scorer',a,k))
        for key in ('xml_sha256','texture_sha256'):
            need(c['relight_env'][key]==expected[key],('XML asset',a,k,key))
    return tuple(d[f] for f in ('width','height','fx','fy','cx','cy','transforms_sha256'))
def collect(root,a,ref,old,data,checks):
    r=[]
    for k in MODES:
        e=load(root/'export'/k/(a+'.json'))
        x,m=old.validate(e,a,ref,k)
        novel=k=='novel'
        p=root/('novel' if novel else 'relight')/'credentials'
        c=load(p/('credentials_'+('' if novel else k+'_')+a+'.json'))
        camera=credential(c,k,a,e,data)
        if novel:
            rows=old.ordered(e['rows'],[(f,s) for f in old.TEST for s in (0,1000)])
            gt=tuple((v['gt_exr_sha256'],v['gt_mask_sha256']) for v in rows)
            need(gt[::2]==gt[1::2] and m[::2]==m[1::2],'novel seed mismatch')
            need(checks.setdefault('gt',gt)==gt,'GT mismatch')
            raw=np.array([v['raw_psnr'] for v in rows],dtype=float).reshape(20,2,1)
            need(np.isfinite(raw).all(),'raw PSNR')
            n=np.concatenate([x,raw],2)
            t=old.ordered(e['timing'],[(f,0) for f in old.TEST])
            hot=np.array([b['hot_total_s'] for b in t])
            need(np.isfinite(hot).all() and (hot>0).all(),'timing')
        else:
            need(all(v['gs_eval_calls']==v['gs_query_calls']==0 for v in e['rows']),'capture light used in XML')
            r.append(x)
        key='novel' if novel else 'relight'
        need(checks.setdefault(key,(camera,m))==(camera,m),('masks or intrinsics',k,a))
    return {'novel':n,'relight':np.stack(r),'hot':hot}
def audit(repo):
    old,ref,hist=previous(repo)
    data=load(hist/'plan514.json')['data']
    fresh=old.run(hist/'export')
    from audit514 import check_equal
    check_equal(json.loads(json.dumps(fresh)),load(hist/'scores514.json'))
    checks={}
    zs={a:collect(hist,a,ref,old,data,checks) for a in old.ARMS}
    pairs=['SU-Nold','SF-Nold','SU-J','SU-SF','J-A']
    return dict(base=BASE,records=600,credentials=24,all_scores_reproduced=True,
        camera_hash=TRANSFORM,relight_view_order=REL,novel_view_order=old.TEST,
        note='Secondary analyses of seed 42. Conditional 20-camera bootstrap, 20000 draws, RNG 515. Novel stratified by angle.',
        means={a:absolute(z) for a,z in zs.items()},
        speedup={a:float(zs['Nold']['hot'].mean()/z['hot'].mean()) for a,z in zs.items()},
        pairs={p:contrast(*(zs[a] for a in p.split('-'))) for p in pairs})


def verdict(by_seed,pooled,ratios):
    def stable(pair,task):
        b=pooled[pair][task]['psnr']
        return bool(all(by_seed[str(s)][pair][task]['psnr']['mean']>0 for s in SEEDS)
                    and b['ci'][0]>0
                    and (task=='novel' or all(x['mean']>0 for x in b['by_env'].values())))
    def guards(task):
        q=pooled['SU-Nold'][task]
        return all(s*q[k]['mean']>0 for k,s in zip(MET[1:],(1,-1,-1)))
    return dict(primary_relight_PSNR=stable('SU-Nold','relight'),
        relight_each_environment_all_metrics=all(
            s*t['mean']>0 for k,s in zip(MET,(1,1,-1,-1))
            for t in pooled['SU-Nold']['relight'][k]['by_env'].values()),
        shell_increment_PSNR=stable('SU-J','relight'),
        novel_PSNR=stable('SU-Nold','novel'),novel_auxiliary_means=guards('novel'),
        novel_faster_all=min(ratios)>1,
        novel_quality_and_speed=bool(stable('SU-Nold','novel') and guards('novel') and min(ratios)>1))
def score(repo,run):
    old,ref,hist=previous(repo)
    plan=load(run/'plan515.json')
    lock=load(run/'endpoints515.json')
    need(lock['plan_sha256']==sha(run/'plan515.json') and plan['baseline']==BASE and
         plan['seeds']==list(SEEDS) and plan['arms']==list(ARMS),'plan/lock mismatch')
    need(set(lock['seeds'])==set(map(str,SEEDS)),'seed set')
    data=load(hist/'plan514.json')['data']
    masks={}
    baseline=collect(hist,'Nold',ref,old,data,masks)
    n=collect(run/'Nold','Nold',ref,old,data,masks)
    replay={task:np.abs(n[task]-baseline[task]).reshape(-1,n[task].shape[-1]).max(0).tolist()
            for task in ('novel','relight')}
    for task,err in replay.items():
        need(err[0]<=.01 and max(err[1:4])<=1e-4 and (len(err)==4 or err[4]<=.01),
             ('Nold reproduction review',task,err))
    per={}
    systems={'Nold':absolute(n)}
    sets={a:[] for a in ARMS}
    endpoints={t['checkpoint'] for t in ref['locks'].values()}
    starts={ref['u0']}
    speeds=[]
    for s in SEEDS:
        uid=str(s)
        row=lock['seeds'][uid]
        need(row['schedule_sha256']==schedule_hash(s) and row['u0'] not in starts,'reused start or wrong schedule')
        starts.add(row['u0'])
        for a in ARMS:
            t=row['locks'][a]
            need(t['light']==ref['locks'][a]['light'] and t['direction']==DKEY and
                 t['checkpoint'] not in endpoints,('reused endpoint or changed emitter',s,a))
            endpoints.add(t['checkpoint'])
            z=collect(run/('s'+uid),a,row,old,data,masks)
            sets[a].append(z)
            systems[uid+'_'+a]=absolute(z)
        u,j=sets['SU'][-1],sets['J'][-1]
        per[uid]={'SU-Nold':contrast(u,n),'SU-J':contrast(u,j),'J-Nold':contrast(j,n)}
        speeds.append(float(n['hot'].mean()/u['hot'].mean()))
    u,j=average(sets['SU']),average(sets['J'])
    pooled={'SU-Nold':contrast(u,n),'SU-J':contrast(u,j),'J-Nold':contrast(j,n)}
    return dict(baseline=BASE,plan_sha256=lock['plan_sha256'],endpoint_lock_sha256=sha(run/'endpoints515.json'),
        axes=dict(training_seeds=SEEDS,render_seeds=[0,1000],novel=old.TEST,relight=REL,envs=MODES[1:]),
        records=700,credentials=28,Nold_replay_maxabs=replay,systems=systems,
        by_seed=per,pooled=pooled,hot_Nold_over_SU=speeds,
        verdict=verdict(per,pooled,speeds),
        caveat='Fixed emitter assets, scenes and training seeds. CI resamples paired views only.')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['audit','score'])
    ap.add_argument('--repo',default='.',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    repo=args.repo.resolve()
    run=repo/'results/head_replication_515'
    if args.mode=='audit':
        a=audit(repo)
        from audit514 import check_equal
        check_equal(load(Path(__file__).with_name('reference514.json')),a)
        print('5.14 reproduced: 600 records, 24 credentials')
        for k,r in a['pairs'].items():
            p=r['relight']['psnr']
            print(k,'relight PSNR',round(p['mean'],5),'CI',np.round(p['ci'],4),'wins',p['wins'])
    else:
        a=score(repo,run)
        print(json.dumps(a['verdict'],indent=2))
    if args.out or args.mode=='score':
        save(args.out or run/'scores515.json',a)
if __name__=='__main__':
    main()

