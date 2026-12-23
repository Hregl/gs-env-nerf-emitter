"""Serial Windows driver. Never launches a training job or an XML/test evaluation."""
from pathlib import Path
import os,sys,subprocess,shutil,time,argparse
from audit524 import (HERE,BASE,OUT,PH,SEEDS,read,save,equal,audit,sha,need,previous)
from material524 import JOBS,FIT,VAL,draws,RIDGE,LIMIT,SIZE,K,group
from native524 import worker
import score524 as sc
import run523
from run521 import head,now

def package():
    files={}
    for row in (HERE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,n=row.split('  ')
        need(n==Path(n).name and n not in files and sha(HERE/n)==h,('file',n))
        files[n]=h
    need(set(files)=={f.name for f in HERE.iterdir() if f.is_file() and f.suffix in ('.md','.json','.py')},'contents')
    return files
def code(repo):
    v=package()
    need(run523.code(repo)==read(repo/previous.OUT/'plan523.json',PH)['package'],'legacy code')
    return v
def assets(repo):
    a=run523.assets(repo)
    need(a==read(repo/previous.OUT/'plan523.json',PH)['assets'],'controls')
    base=repo/'third_party/nerf-emitter-main/data/instant-ngp/hotdog-diffuse_in_bedroom_v2_rotated'
    ids={Path(x['file_path'].replace('\\','/')).stem:float(x['rotation']) for x in read(base/'transforms.json')['frames']}
    need(all(ids[f]==90*group(f) for f in FIT+VAL),'rotation strata')
    return a
def plan(repo,w):
    need(head(repo)==BASE and repo==HERE.parent==Path('D:/projPaperNew').resolve(),'baseline or root')
    pkg=code(repo);d=repo/OUT
    prevw=Path(read(repo/previous.OUT/'plan523.json',PH)['work']).resolve()
    need(all(w!=v and v not in w.parents and w not in v.parents for v in (repo,prevw)),'use dedicated work directory')
    need(all(not q.exists() or not any(q.iterdir()) for q in (d,w)),'fresh output required')
    a=audit(repo);equal(a,read(HERE/'reference524.json'))
    inp=assets(repo)
    w.mkdir(exist_ok=True,parents=True)
    need(shutil.disk_usage(w).free>4*2**30,'need 4 GiB free including reserve')
    save(d/'audit524.json',a)
    record=dict(base=BASE,previous=PH,protocol='RUN_5_24.md',repo=str(repo),work=str(w),utc=now(),
       package=pkg,assets=inp,audit=sha(d/'audit524.json'),jobs=JOBS,fit=FIT,val=VAL,
       draws={t:{f:draws(f,p) for f in fs} for t,(s,p,fs) in JOBS.items()},
       K=K,ridge=RIDGE,limit=LIMIT,subsample=SIZE,seeds=list(SEEDS),
       fit_spp=64,validation_spp=256,primary='P-I foreground diagnostic sRGB PSNR',
       transfer='X-I leave-one-rotation-out',full_training_allowed=False,test_access_allowed=False,
       quality_claim=False,model_selected=False)
    save(d/'plan524.json',record);save(w/'plan524.json',record)
    print('Locked',sha(d/'plan524.json'),w)
def locked(repo):
    d=repo/OUT
    p=read(d/'plan524.json');h=sha(d/'plan524.json');w=Path(p['work'])
    need(head(repo)==BASE==p['base'] and p['previous']==PH and repo==HERE.parent and str(repo)==p['repo']
          and p['audit']==sha(d/'audit524.json') and h==sha(w/'plan524.json') and p['package']==code(repo)
          and p['fit']==FIT and p['val']==VAL and not p['full_training_allowed'] and not p['test_access_allowed'],'plan drift')
    return h,w,p
def gate(repo,w,ph,stage):
    d=repo/OUT
    if stage!='pilot':
        a=read(d/'pilot524.json')
        need(a['ok'] and a['plan']==ph and a['probes']==4 and a['max_probe']<=.002,'pilot')
    if stage=='eval':
        a=read(d/'fit524.json');k=d/'coefficients524.lock.json';lh=sha(k)
        b=read(k)
        need(a['ok'] and a['plan']==ph==b['plan'] and a['probes']==12 and sha(w/k.name)==lh
             and set(b['solutions'])==set(map(str,SEEDS)),'solution lock')
        need(all(sha(d/'jobs'/(tag+'.json'))==h for tag,h in b['inputs'].items()),'fit drift')
        return lh
    return None
def launch(repo,w,h,tag):
    d=repo/OUT;log=w/(tag+'.log');j=d/'process'/(tag+'.json')
    if j.exists():
        r=read(j)
        need(r['exit_code']==0 and r['plan']==h and sha(log)==r['log'],'prior attempt failed')
        return
    need(not log.exists() and not (w/tag).exists() and shutil.disk_usage(w).free>2*2**30,'attempt or free space')
    temp=w/'tmp';temp.mkdir(exist_ok=True)
    env=dict(os.environ,TEMP=str(temp),TMP=str(temp),TMPDIR=str(temp),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cmd=[sys.executable,'-u',str(HERE/'run524.py'),'worker','--repo',str(repo),'--tag',tag]
    print(now(),tag,log,flush=True)
    t=time.monotonic();st=now()
    with log.open('xb') as f:rc=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    save(j,dict(plan=h,utc=st,finish=now(),wall_s=time.monotonic()-t,log=sha(log),exit_code=rc))
    need(rc==0,('inspect job',tag,log,rc))
def run(repo,phase):
    h,w,p=locked(repo);d=repo/OUT
    need(assets(repo)==p['assets'],'endpoint drift')
    if phase!='pilot':equal(sc.checked(repo,w,h,'pilot'),read(d/'pilot524.json'))
    if phase=='eval':
        equal(sc.checked(repo,w,h,'fit'),read(d/'fit524.json'))
        equal(sc.fitted(repo,w,h),read(d/'coefficients524.lock.json'))
    lh=gate(repo,w,h,phase)
    for tag,(_,stage,fs) in JOBS.items():
        if stage==phase:launch(repo,w,h,tag)
    v=sc.checked(repo,w,h,phase,lh)
    save(d/(phase+'524.json'),v)
    print('Verified',v,flush=True)
    if phase=='fit':
        lock=sc.fitted(repo,w,h);key='coefficients524.lock.json'
        save(d/key,lock);save(w/key,lock);print('Frozen',sha(d/key),flush=True)
    if phase=='eval':
        rows=sc.pixels(repo,w);save(d/'rows524.json',rows)
        scores=sc.score(rows);save(d/'scores524.json',scores)
        rec=[read(d/'process'/(k+'.json')) for k in JOBS]
        save(d/'cost524.json',dict(processes=len(rec),wall_s=sum(t['wall_s'] for t in rec),
             bytes=sum(f.stat().st_size for f in w.rglob('*') if f.is_file()),free=shutil.disk_usage(w).free))
        need(assets(repo)==p['assets'] and locked(repo)[0]==h and gate(repo,w,h,'eval')==lh,'postflight')
        equal(audit(repo),read(d/'audit524.json'))
        save(d/'manifest524.json',dict(plan=h,lock=lh,assets_after=True,
            files={k.relative_to(d).as_posix():sha(k) for k in sorted(d.rglob('*.json')) if k.name!='manifest524.json'}))
        print('Decision',scores['decision'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['plan','pilot','fit','eval','worker'])
    a.add_argument('--repo',type=Path,default=Path('.'))
    a.add_argument('--work',type=Path,default=Path('E:/projPaperNew_524'))
    a.add_argument('--tag',choices=list(JOBS))
    z=a.parse_args();repo=z.repo.resolve()
    if z.stage=='plan':plan(repo,z.work.resolve())
    elif z.stage=='worker':
        h,w,_=locked(repo)
        lh=gate(repo,w,h,JOBS[z.tag][1])
        worker(repo,w,h,z.tag,lh)
    else:run(repo,z.stage)
