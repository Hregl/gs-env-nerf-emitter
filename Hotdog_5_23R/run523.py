"""Windows driver for a fixed-light diagnostic, no training or independent test access."""
from pathlib import Path
import time, argparse, shutil, sys, subprocess, os
import numpy as np
from audit523 import HERE,BASE,PH,OUT,need,sha,read,save,FRAMES,SEEDS,TOKEN,equal,audit,old,sig
from protocol523 import JOBS,MODES,NEW,seeds,check
from native523 import worker
import score523,run521,run522
from run521 import now,head
INTEGRATORS='third_party/nerf-emitter-main/differentiable-sdf-rendering/python/integrators/'
PIN={'gs_env/fast_query.py':'30a0ffeb17f9b957788bb552bcb5c10a91489e26a213db38128c820a5005b588',
 INTEGRATORS+'reparam_split_light.py':'2ec6030e7f276c67d3559f1329c4741fc509dcc8bd0f90fddfa7a715540a4e6f',
 INTEGRATORS+'sdf_direct_reparam_onesamplemis.py':'4ec0fe33e794f155ff2bfeb38ad5b29ec475021cb8773b1170c0f1777de3ca40'}
def code(repo):
    need(run522.code(repo)==read(repo/old.OUT/'plan522.json',PH)['package'],'5.22 source drift')
    for fn,h in PIN.items():
        raw=(repo/fn).read_bytes()
        need(h in (old.digest(raw),old.digest(raw.replace(b'\r\n',b'\n'))),('source drift',fn))
    hashes={}
    for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,name=line.split('  ')
        need(name==Path(name).name and sha(HERE/name)==h,('package',name))
        hashes[name]=h
    need(set(hashes)=={v.name for v in HERE.iterdir() if v.suffix in ['.md','.py','.json']},'package entries')
    return hashes
def assets(repo):
    p=read(repo/old.OLD/'plan521.json',old.PH)
    need(run521.inputs(repo)==p['controls'],'GS assets, train inputs or endpoints drift')
    return p['controls']
def plan(repo,w):
    d=repo/OUT
    prior=[Path(read(repo/v/f'plan{i}.json',pin)['work']).resolve() for v,i,pin in [(old.OLD,521,old.PH),(old.OUT,522,PH)]]
    need(head(repo)==BASE and repo==HERE.parent==Path('D:/projPaperNew').resolve(),'baseline or root')
    need(all(w!=v and v not in w.parents for v in [repo]+prior),'external work dir')
    need(not w.exists() or not any(w.iterdir()),'work not empty')
    need(not d.exists() or not any(d.iterdir()),'results not empty')
    pkg=code(repo);report=audit(repo);equal(report,read(HERE/'reference523.json'))
    a=assets(repo);b=score523.historical(repo)
    w.mkdir(exist_ok=True,parents=True)
    need(shutil.disk_usage(w).free>6*2**30,'6 GiB reserve')
    save(d/'audit523.json',report);save(d/'historical523.json',b)
    p=dict(base=BASE,prev=PH,utc=now(),work=str(w),repo=str(repo),package=pkg,pin=PIN,assets=a,
        primary='M-I fixed HU foreground sRGB PSNR',protocol='RUN_5_23.md and locked code',
        new=NEW,old=FRAMES,jobs=JOBS,modes=list(MODES),draws=2,spp=256,seeds=list(SEEDS),
        audit=sha(d/'audit523.json'),history=sha(d/'historical523.json'),
        n_renders=sum(len(fs)*12+1 for s,fs in JOBS.values()),full_training_allowed=False,quality_claim=False)
    save(d/'plan523.json',p);save(w/'plan523.json',p);print('Locked',sha(d/'plan523.json'),flush=True)
def locked(repo,offline=False):
    d=repo/OUT;p=read(d/'plan523.json');h=sha(d/'plan523.json');w=Path(p['work'])
    need(p['prev']==PH and p['base']==BASE and p['repo']==str(repo) and p['new']==NEW and
        p['audit']==sha(d/'audit523.json') and p['history']==sha(d/'historical523.json') and
        sha(w/'plan523.json')==h and p['package']==code(repo) and p['pin']==PIN,'plan drift')
    if not offline:need(head(repo)==BASE,'HEAD drift')
    return h,w
def validate(repo,w,h,pilot):
    d=repo/OUT;gsc=0;replay=[];cl=[];nimg=0;seen={};variants=None;route=np.zeros(3,np.int64)
    for tag in (['pilot'] if pilot else list(JOBS)):
        s,frames=JOBS[tag]
        rec=read(d/'jobs'/(tag+'.json'));st=read(d/'process'/(tag+'.json'))
        oldrec=read(repo/old.OUT/'jobs'/f'{s}_U_U.json')
        need(st['exit_code']==0 and st['plan']==h and st['log']==sha(w/(tag+'.log')),'process')
        need(rec['plan']==h and rec['job']==tag and rec['seed']==s and rec['n_renders']==12*len(frames)+1
             and rec['restore']<=1e-5 and list(rec['frames'])==frames,'stage')
        for a,b in [('sdf','sdf'),('original','original'),('host','host_sha'),('light','light_sha'),
                     ('shell','shell_sha'),('direction','direction')]:
            need(rec[a]==oldrec[b],('binding',a))
        need(rec['guard']['mode']=='train' and rec['guard']['installed'] and not rec['guard']['blocked']
            and rec['neural_calls']==0 and rec['gs_calls']>0,'guard')
        pdf=rec['pdf']
        need(rec['token']==TOKEN and rec['proposal']==sha(w/tag/'proposal.npz') and
             pdf['min_pdf']>0 and pdf['sample_pdf_rel']<=1e-5 and
             max(pdf['analytic_rel'],pdf['analytic_uniform_rel'])<.01,'proposal')
        if variants is None:variants=rec['variants']
        need(variants==rec['variants'] and set(variants)=={'S','M','D'} and
             len({rec['direction'],*variants.values()})==4,'variant key')
        replay.append(rec['restore']);nimg+=rec['n_renders'];gsc+=rec['gs_calls']
        for f in frames:
            a=rec['frames'][f];fp=w/tag/(f+'.npz')
            need(sha(fp)==a['hash'] and a['seeds']==seeds(f) and set(a['modes'])==set(MODES) and
                 min(a['modes'].values())>0 and a['closure']<=1e-5,'data')
            r=np.array(a['routes'],dtype=np.int64)
            need(r.shape==(8,3) and r[:,2].sum()==0 and min(r.sum(0)[:2])>0,'routing')
            route+=r.sum(0)
            if f in FRAMES:
                need(len(a['old_match'])==4 and max(a['old_match'].values())<=1e-5,'historical replay')
                replay+=list(a['old_match'].values())
            axis={k:a[k] for k in ('gt','fg','bg','sensor','env','index','idx','seeds')}
            need(seen.setdefault(f,axis)==axis,'common camera or GT')
            with np.load(fp,allow_pickle=False) as v:
                for k in ['gt','fg','bg']:need(sig(v[k])==a[k],('array',k))
            cl.append(a['closure'])
    need(nimg==(49 if pilot else 1349),'render budget')
    return dict(plan=h,ok=True,images=nimg,gs_calls=gsc,neural_calls=0,closure_max=max(cl),
        restore_and_history_max=max(replay),routed_one_partition=route.tolist(),distinct_frames=len(seen))
def launch(repo,w,h,tag):
    d=repo/OUT;path=w/(tag+'.log');out=d/'process'/(tag+'.json')
    if out.exists():
        r=read(out);need(r['exit_code']==0 and r['log']==sha(path) and r['plan']==h,'attempt')
        return
    need(not path.exists() and shutil.disk_usage(w).free>(1+len(JOBS[tag][1])*.043)*2**30,'attempt or free space')
    tmp=w/'tmp';tmp.mkdir(exist_ok=True)
    env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cmd=[sys.executable,'-u',str(HERE/'run523.py'),'worker','--repo',str(repo),'--tag',tag]
    print(now(),tag,path,flush=True);start=now();t=time.monotonic()
    with path.open('xb') as f:
        rc=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    save(out,dict(plan=h,exit_code=rc,utc=start,finish=now(),wall_s=time.monotonic()-t,log=sha(path)))
    need(rc==0,('inspect log',path,rc))
def run(repo,pilot):
    h,w=locked(repo);d=repo/OUT
    need(assets(repo)==read(d/'plan523.json')['assets'],'assets before')
    if pilot:
        launch(repo,w,h,'pilot')
        q=validate(repo,w,h,True);save(d/'pilot523.json',q);print('Pilot OK',q);return
    equal(validate(repo,w,h,True),read(d/'pilot523.json'))
    for tag in list(JOBS)[1:]:launch(repo,w,h,tag)
    verify=validate(repo,w,h,False);save(d/'verify523.json',verify)
    rows=score523.pixels(w,repo);save(d/'rows523.json',rows)
    result=score523.collect(rows);save(d/'scores523.json',result)
    locked(repo);need(assets(repo)==read(d/'plan523.json')['assets'],'assets after')
    equal(audit(repo),read(d/'audit523.json'))
    rec=[read(d/'process'/(k+'.json')) for k in JOBS]
    save(d/'cost523.json',dict(processes=len(rec),wall_s=sum(t['wall_s'] for t in rec),
         bytes=sum(f.stat().st_size for f in w.rglob('*') if f.is_file()),free_bytes=shutil.disk_usage(w).free))
    save(d/'manifest523.json',dict(plan=h,assets_after=True,files={
        p.relative_to(d).as_posix():sha(p) for p in sorted(d.rglob('*.json')) if p.name!='manifest523.json'}))
    print('Decision',result['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['plan','pilot','all','worker'])
    p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--tag',choices=list(JOBS))
    p.add_argument('--work',type=Path,default=Path('E:/projPaperNew_523'))
    args=p.parse_args();repo=args.repo.resolve()
    if args.phase=='plan':plan(repo,args.work.resolve())
    elif args.phase=='worker':
        h,w=locked(repo)
        if args.tag!='pilot':
            r=read(repo/OUT/'pilot523.json')
            need(r['ok'] and r['plan']==h,'pilot not approved')
        worker(repo,w,h,args.tag)
    else:run(repo,args.phase=='pilot')

