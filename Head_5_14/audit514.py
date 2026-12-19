"""CPU checks for the frozen archive. No read of any dataset image or checkpoint."""
from pathlib import Path
import argparse,hashlib,json
from collections import Counter
import numpy as np
BASE="74c6a6c88c76aed5599ed20048ee6757cb7c2f18"
ARMS=['N','A','J','SF','SU','Nold']
NEURAL={'N','Nold'}
DEV='0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191'.split()
TEST='0009 0019 0029 0039 0049 0059 0069 0079 0089 0099 0109 0119 0129 0139 0149 0159 0169 0179 0189 0198'.split()
MET='psnr ssim lpips fg_srgb_mae fg_srgb_psnr fg_srgb_psnr_raw'.split()
ENVS=['lythwood','ballroom','cathedral_prerotate']
PAIRS=['SF-Nold','SF-N','SU-Nold','SU-N','N-Nold','J-A','SF-J','SU-J','SF-SU','A-N','J-N']
def need(cond,msg):
    if not cond:raise ValueError(str(msg))
def obj(items):
    x=dict(items);need(len(x)==len(items),'duplicate keys')
    return x
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=obj)
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(b):return hashlib.sha256(b).hexdigest()
def check_equal(a,b,k='check'):
    if isinstance(a,dict):
        need(a.keys()==b.keys(),k)
        for key,val in a.items():check_equal(val,b[key],k+'.'+key)
    elif isinstance(a,list):
        need(len(a)==len(b),k)
        for aa,bb in zip(a,b):check_equal(aa,bb,k)
    elif type(a)==float:need(np.isfinite(a) and abs(a-b)<1.e-8,(k,a,b))
    else:need(a==b,(k,a,b))
def index(n,seed):
    return (np.random.default_rng(seed).integers(n,size=(10000,4,n))+np.arange(4)[None,:,None]*n).reshape(-1,4*n)
def stats(x,frames,ix):
    need(x.shape[0]==len(frames) and x.ndim==2 and np.isfinite(x).all(),'matched inputs')
    y=x.mean(1)
    return dict(mean=float(y.mean()),median=float(np.median(y)),ci=np.percentile(y[ix].mean(1),[2.5,97.5]).tolist(),
                groups=y.reshape(4,-1).mean(1).tolist(),render_seeds=x.mean(0).tolist(),
                per_frame=dict(zip(frames,y.tolist())),positive=int((y>0).sum()))
def paired(a,frames,ix,met):
    results={}
    for pair in PAIRS:
        l,r=pair.split('-')
        results[pair]={m:stats(a[l][:,:,i]-a[r][:,:,i],frames,ix) for i,m in enumerate(met)}
    return results
def audit(repo):
    p=repo/'results/head_paired_513'
    plan=read(p/'plan513.json')['data'];man=read(p/'manifest513.json')
    need(plan['internal_eval_stems']==DEV and plan['sealed_20_stems_closed']==TEST,'bad split')
    need(set(plan['train_stems'])==set('%04d'%i for i in range(200))-set(TEST),'train split')
    old=read(p/'scores513.json');tr=read(p/'training_summary513.json')['arms']
    need(man['sealed_views']['read']==0,'archive access statement')
    a={};locks={};times={};wall={};proposals={};sequence=None
    for t in ARMS:
        file=p/'eval'/(t+'256.json');data=read(file)
        bb=file.read_bytes().replace(b'\r\n',b'\n')
        need(man['eval'][t]['json_sha256'] in (sha(bb),sha(bb.replace(b'\n',b'\r\n'))),file)
        h=data['run513'];b=data['frames']
        need(h['arm']==t and h['step']==2319 and h['reloaded'] and h['checkpoint_sha256']==data['train_checkpoint_sha256'],t)
        need(data['completed'] and sorted(b)==DEV and data['spp']==256 and data['spp_per_batch']==64 and
             data['seeds']==[1,1001] and data['seed_sequences']=={'1':[1,2,3,4],'1001':[1001,1002,1003,1004]}
             and data['eval_use_mask'] and data['filter']=='box' and data['denoise']=='optix_plain_no_gbuffer',t)
        locks[t]=dict(checkpoint=h['checkpoint_sha256'],config=data['saved_config_sha256'],
                    light=data['light_sha256'],direction=(data['direction_model'] or {}).get('key'))
        a[t]=np.empty((16,2,len(MET)))
        for i,f in enumerate(DEV):
            need(b[f]['group']==90*(i//4) and set(b[f]['seeds'])=={'1','1001'},(f,t))
            for j,s in enumerate(('1','1001')):
                v=b[f]['seeds'][s]
                need(v['nerf_queries']==(4 if t in NEURAL else 0),(f,t,'emitter'))
                a[t][i,j]=[v[k] for k in MET]
        times[t]=[]
        for repeat in ('','_r1'):
            u=read(p/'timing'/(t+'_timing'+repeat+'.json'))
            rows=u['per_frame']
            need(u['arm']==t and len(rows)==16 and sorted(r['frame'] for r in rows)==DEV and all(
                r['seed']==1 and r['hot_total_s']>0 and r['nerf_queries']==(4 if t in NEURAL else 0) for r in rows),t)
            times[t].append(float(np.mean([r['hot_total_s'] for r in rows])))
        if t=='Nold':continue
        need(h['train_seed']==42 and h['n_mi_updates']==320 and h['u0_sha256']==tr[t]['u0_sha256']
             and tr[t]['endpoint_sha256']==locks[t]['checkpoint'],t)
        logs=[json.loads(v,object_pairs_hook=obj) for v in (p/'logs'/('train_'+t+'_steps.jsonl')).read_text(encoding='utf-8-sig').splitlines()]
        need(len(logs)==320 and all(z['step']==2000+i and z['u']==i+1 and len(z['images'])==6
                                    and z['wall_s']>0 for i,z in enumerate(logs)),('steps',t))
        seq=[(z['images'],z['lr_before'],z['lr_after']) for z in logs]
        if sequence is None:sequence=seq
        need(sequence==seq,('camera, seed or LR mismatch',t))
        counts=Counter(u['stem'] for z in logs for u in z['images'])
        need(set(counts)==set(plan['train_stems']) and not set(counts)&set(TEST),t)
        wall[t]=sum(z['wall_s'] for z in logs)
        need(abs(wall[t]-tr[t]['step_wall_sum_s'])<1e-5,('wall',t))
        proposals[t]=logs[-1]['proposal_count']
    need(len({v['checkpoint'] for v in locks.values()})==6 and len({v['u0_sha256'] for v in tr.values()})==1,'models')
    c=paired(a,DEV,index(4,513),MET)
    check_equal(c,old['paired'])
    m={t:dict(zip(MET,x.mean((0,1)).tolist())) for t,x in a.items()}
    check_equal(m,old['means'])
    hist=read(repo/'results/head_metric_lock/novel256/official.json')
    need([Path(x).stem for x in hist['files']]==TEST,'historical frames')
    return dict(base=BASE,locks=locks,u0=tr['N']['u0_sha256'],updates=1600,records=192,
        train_occurrences={k:counts[k] for k in DEV},proposal_builds=proposals,mean=m,paired=c,
        hot_s=times,mi_s=wall,historical_novel=hist['mean'],
        historical_relight={k:read(repo/f'results/head_gs_u320/relight_floats/nerf/{k}/metric.json')['results']['psnr'] for k in ENVS})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    a=p.parse_args();x=audit(a.repo)
    if a.reference:
        need(a.out.resolve()!=a.reference.resolve(),'cannot overwrite reference')
        check_equal(x,read(a.reference))
    dump(a.out,x)
    print('Verified six systems, 192 renders, 1600 MI updates, 66 metric contrasts')
    for k in ['SF-N','SF-Nold','SU-Nold','N-Nold','J-A']:
        d=x['paired'][k]['psnr']
        print(k,d['mean'],d['ci'],d['positive'])
