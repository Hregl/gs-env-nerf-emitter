"""Independent arithmetic and provenance audit of Hotdog 5.16R. No GPU or images."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

BASE='681069975ddbd4476c7cb6ca955c57aed1214253'
R=Path('results/hotdog_transfer_516r')
OUT=Path('results/hotdog_attribution_517')
SEEDS=(123,2027,3407)
ENV=('lythwood','ballroom','cathedral_prerotate')
MET=('psnr','ssim','lpips','fg_srgb_mae')
TEST=['%04d'%x for x in range(9,190,10)]+['0198']
REL=['%04d'%i for i in range(20)]
TARGET='45d3b284540bac2d7e3802cf68b03be09c20c5544939153126d0794406a6bc46'

def need(cond,msg):
    if not cond:
        raise ValueError(str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):
            h.update(b)
    return h.hexdigest()
def bound(p,h):
    b=Path(p).read_bytes()
    for data in (b,b.replace(b'\r\n',b'\n'),b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')):
        if hashlib.sha256(data).hexdigest()==h:
            return data==b
    raise ValueError(('evidence changed',str(p)))
def read(f):
    return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,x):
    f=Path(f)
    s=json.dumps(x,allow_nan=False,indent=2,ensure_ascii=False)+'\n'
    if f.exists():
        need(read(f)==json.loads(s),('refuse overwrite',f))
        return
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf-8',newline='\n') as q:
        q.write(s)
def index(novel=False,rng=515):
    g=np.random.default_rng(rng)
    if novel:
        return (g.integers(5,size=(20000,4,5))+5*np.arange(4)[None,:,None]).reshape(-1,20)
    return g.integers(20,size=(20000,20))
def summary(v,ix):
    v=np.asarray(v,float)
    need(v.shape==(20,) and np.isfinite(v).all(),'view means')
    return dict(mean=float(v.mean()),ci=np.percentile(v[ix].mean(1),[2.5,97.5]).tolist(),
                positive=int((v>0).sum()),negative=int((v<0).sum()),range=[float(v.min()),float(v.max())])
def ordered(doc,k):
    v=doc['rows']
    target=[(i,s) for i in (TEST if k=='novel' else REL) for s in ((0,1000) if k=='novel' else (0,))]
    need(sorted((r['frame'],r['seed']) for r in v)==target,'frame/seed set')
    return sorted(v,key=lambda r:(r['frame'],r['seed']))
def key(s,a):
    return ('HR','N') if a=='HR' else ('s'+str(s),'SU' if a=='HU' else 'J')
def source(repo,s,a,k):
    root,b=key(s,a)
    return read(repo/R/root/'export'/k/(b+'.json'))
def audit(repo):
    repo=Path(repo).resolve()
    d=repo/R
    bound(d/'scores516r_full.json',TARGET)
    ref=read(d/'scores516r_full.json')
    files=ref['files']
    need(len(files)==56,'expected 56 files')
    normalized=[k for k,h in files.items() if not bound(d/k,h)]
    old=read(d/'endpoints516.json')['seeds']
    hr=read(d/'hr516r.json')['locks']['N']
    systems=[('HR',0)]+[(a,s) for a in ('HU','HJ') for s in SEEDS]
    data={};gt={}; count=0; creds=0; times={};matched=set()
    largest=0.
    for a,s in systems:
        root,b=key(s,a)
        lock=hr if a=='HR' else old[str(s)]['locks'][b]
        for k in ('novel',)+ENV:
            n=k=='novel'
            fp=Path(root)/'export'/k/(b+'.json')
            cp=Path(root)/('novel' if n else 'relight')/'credentials'/('credentials_'+('' if n else k+'_')+b+'.json')
            matched.update((fp.as_posix(),cp.as_posix()))
            x=read(d/fp); c=read(d/cp)
            for t in (x,c):
                need(t['step']==2319 and t['checkpoint_sha256']==lock['checkpoint']
                     and t['source_config_sha256']==lock['config'] and t['arm']==b,'wrong endpoint')
            need(c['guard']['blocked']==[] and c['guard']['installed'] and c['guard']['train_cache_disabled']
                 and c['eval_dataset']['cached_train_len']==0 and c['torch_param_digest_before_eval']==c['torch_param_digest_after_eval'],'guard/params')
            need(x['training_updates']==0 and x['mode']==k and x['eval_use_mask'],'protocol')
            v=ordered(x,k)
            need(c['process']['rows']==len(v),'credential length')
            count+=len(v);creds+=1
            if n:
                need(x['spp']==256 and x['dir_key']==lock['direction'] and x['light_sha256']==lock['light'],'novel')
                t=sorted(x['timing'],key=lambda r:r['frame'])
                need([(r['frame'],r['seed']) for r in t]==[(i,0) for i in TEST],'timing IDs')
                times[a,s]=float(np.mean([w['hot_total_s'] for w in t]))
            else:
                need(x['effective_spp']==512 and x['mock_zero_rotation'] and c['env']==k and c['process']['complete'],'xml')
                largest=max(largest,max(abs(c['process']['official_mean'][m]-np.mean([u[m] for u in v])) for m in MET[:3]))
            for u in v:
                need(u['nerf_queries']==(4 if n and a=='HR' else 0) and
                     (u['gs_query_rays']>0)==(n and a!='HR') and
                     (u['dir_calls']>0)==(n and a!='HR'),'route')
                sig=(u['gt_exr_sha256'],u['gt_mask_sha256'],u['fg_pixels'])
                need(gt.setdefault((k,u['frame']),sig)==sig,'GT or mask mismatch')
            cols=MET+(('raw_psnr',) if n else ())
            vals=np.array([[u[m] for m in cols] for u in v])
            need(np.isfinite(vals).all(),'nonfinite')
            data[a,s,k]=vals.reshape(20,-1,len(cols)).mean(1)
    need(matched==set(files) and count==700 and creds==28 and largest<=1e-4,'incomplete archive')
    def cube(a,n):
        return np.array([[data[a,s if a!='HR' else 0,k] for k in (('novel',) if n else ENV)] for s in SEEDS])
    products={}
    for n,task in [(True,'novel'),(False,'relight')]:
        ix=index(n)
        for pair in ('HU-HR','HU-HJ','HJ-HR'):
            a,b=pair.split('-')
            delta=cube(a,n)-cube(b,n)
            out={}
            for j,m in enumerate(MET+(('raw_psnr',) if n else ())):
                y=delta[...,j]
                t=summary(y.mean((0,1)),ix)
                expected=ref['pooled'][pair][task][m]
                need(abs(t['mean']-expected['mean'])<1e-9 and np.allclose(t['ci'],expected['ci'],rtol=0,atol=1e-8),('CI',task,pair,m))
                out[m]=t
            q=delta[...,0].mean(0)
            out['psnr']['individual_positive']=int((delta[...,0]>0).sum())
            out['psnr']['individual_total']=int(delta[...,0].size)
            out['psnr']['positives_after_training_seed_mean']=int((q>0).sum())
            out['psnr']['total_after_training_seed_mean']=int(q.size)
            if not n:
                out['cross_XML_corr']=np.corrcoef(q).tolist()
                out['by_env']=dict(zip(ENV,q.mean(1).tolist()))
            products.setdefault(pair,{})[task]=out
    costs=read(d/'cost516r.json')
    setup=costs['light_chain_one_time']['total_s']
    hrtime=read(d/'hr516r.json')['process_to_train_end_s']
    husec=costs['deployment_HU_average_s']
    humean=float(np.mean([times['HU',s] for s in SEEDS]))
    geom=read(d/'geometry/geometry_meta.json')
    result=dict(commit=BASE,records=count,credentials=creds,normalized_eol=normalized,
        max_XML_official_abs=float(largest),pairs=products,
        cost=dict(setup_h=setup/3600,HU_s=husec,HR_s=hrtime,ratio_HR_over_HU=hrtime/husec,
            hot_HR=times['HR',0],hot_HU=humean,hot_ratio=times['HR',0]/humean,
            eval_s=costs['formal_evaluation']['sum_process_wall_s']),
        geometry=dict(components=geom['depth']['n_components'],merged=geom['depth']['n_merged'],
            strict=len(geom['strict']),local_rows=geom['geometry']['n_local'],
            distance_p90=geom['geometry']['reproj_p90_px']),
        note='positive/negative denote signs, not quality. One fixed HR. Bootstrap resamples 20 views, not training replicas.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    result=audit(a.repo)
    if a.out:
        save(a.out,result)
    print(json.dumps(dict(records=result['records'],credentials=result['credentials'],cost=result['cost'],
        relight=result['pairs']['HU-HR']['relight']['psnr'],novel=result['pairs']['HU-HR']['novel']['psnr']),indent=2))
