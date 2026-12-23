"""Serial Windows driver. Never launches a training job or an XML/test evaluation."""
from pathlib import Path
import os,sys,subprocess,shutil,time,argparse
from audit525 import HERE,BASE,OUT,PH,SEEDS,read,save,equal,audit,sha,need,prior,geom
from groups525 import JOBS,FIT,VAL,PILOT,bases,PENALTY,NPIX,K
from native525 import worker
import score525 as sc
import run524 as legacy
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
    need(legacy.code(repo)==read(repo/prior.OUT/'plan524.json',PH)['package'],'legacy code')
    return v
def assets(repo):
    a=legacy.assets(repo)
    need(a==read(repo/prior.OUT/'plan524.json',PH)['assets'],'controls')
    base=repo/'third_party/nerf-emitter-main/data/instant-ngp/hotdog-diffuse_in_bedroom_v2_rotated'
    ids={Path(x['file_path'].replace('\\','/')).stem:float(x['rotation']) for x in read(base/'transforms.json')['frames']}
    need(all(ids[f]==90*(int(f)//50) for f in FIT+VAL+PILOT),'rotation strata')
    return a
def plan(repo,w):
    need(head(repo)==BASE and repo==HERE.parent==Path('D:/projPaperNew').resolve(),'baseline or root')
    pkg=code(repo);d=repo/OUT
    prevw=Path(read(repo/prior.OUT/'plan524.json',PH)['work']).resolve()
    need(all(w!=v and v not in w.parents and w not in v.parents for v in (repo,prevw)),'use dedicated work directory')
    need(all(not q.exists() or not any(q.iterdir()) for q in (d,w)),'fresh output required')
    a=audit(repo);equal(a,read(HERE/'reference525.json'))
    inp=assets(repo)
    w.mkdir(exist_ok=True,parents=True)
    need(shutil.disk_usage(w).free>5*2**30,'need 5 GiB free including reserve')
    save(d/'audit525.json',a)
    record=dict(base=BASE,previous=PH,protocol='RUN_5_25.md',repo=str(repo),work=str(w),utc=now(),
       package=pkg,assets=inp,audit=sha(d/'audit525.json'),jobs=JOBS,fit=FIT,val=VAL,
       draws={t:{f:bases(f,p) for f in fs} for t,(s,p,fs) in JOBS.items()},
       K=K,penalty=PENALTY,subsample=NPIX,seeds=list(SEEDS),geometry=geom(repo)[0],fit_seed=123,
       fit_spp=128,validation_spp=256,primary='B-I, B-T eroded foreground sRGB PSNR',
       primary_seeds=[2027,3407],limits=[.5,1.5],main_min_dB=.20,extra_min_dB=.10,
       full_training_allowed=False,test_access_allowed=False,
       quality_claim=False,model_selected=False)
    save(d/'plan525.json',record);save(w/'plan525.json',record)
    print('Locked',sha(d/'plan525.json'),w)
def locked(repo):
    d=repo/OUT
    p=read(d/'plan525.json');h=sha(d/'plan525.json');w=Path(p['work'])
    need(head(repo)==BASE==p['base'] and p['previous']==PH and repo==HERE.parent and str(repo)==p['repo']
          and p['audit']==sha(d/'audit525.json') and h==sha(w/'plan525.json') and p['package']==code(repo)
          and p['fit']==FIT and p['val']==VAL and not p['full_training_allowed'] and not p['test_access_allowed'],'plan drift')
    return h,w,p
def gate(repo,w,ph,stage):
    d=repo/OUT
    if stage!='pilot':
        a=read(d/'pilot525.json')
        need(a['ok'] and a['plan']==ph and a['cameras']==4 and a['max_closure']<=1e-5 and a['batch64']==105,'pilot')
    if stage=='eval':
        a=read(d/'fit525.json');k=d/'gains525.lock.json';lh=sha(k)
        b=read(k)
        need(a['ok'] and a['plan']==ph==b['plan'] and a['cameras']==36 and a['batch64']==1586 and sha(w/k.name)==lh
             and b['groups']==geom(repo)[0]['groups'] and b['fit_frames']==FIT and b['fit_seed']==123 and set(b['inputs'])=={'fit'},'solution lock')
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
    cmd=[sys.executable,'-u',str(HERE/'run525.py'),'worker','--repo',str(repo),'--tag',tag]
    print(now(),tag,log,flush=True)
    t=time.monotonic();st=now()
    with log.open('xb') as f:rc=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    save(j,dict(plan=h,utc=st,finish=now(),wall_s=time.monotonic()-t,log=sha(log),exit_code=rc))
    need(rc==0,('inspect job',tag,log,rc))
def run(repo,phase):
    h,w,p=locked(repo);d=repo/OUT
    need(assets(repo)==p['assets'],'endpoint drift')
    if phase!='pilot':equal(sc.checked(repo,w,h,'pilot'),read(d/'pilot525.json'))
    if phase=='eval':
        equal(sc.checked(repo,w,h,'fit'),read(d/'fit525.json'))
        equal(sc.fitted(repo,w,h),read(d/'gains525.lock.json'))
    lh=gate(repo,w,h,phase)
    for tag,(_,stage,fs) in JOBS.items():
        if stage==phase:launch(repo,w,h,tag)
    v=sc.checked(repo,w,h,phase,lh)
    save(d/(phase+'525.json'),v)
    print('Verified',phase,v['batch64'],v['max_closure'],flush=True)
    if phase=='fit':
        lock=sc.fitted(repo,w,h);key='gains525.lock.json'
        save(d/key,lock);save(w/key,lock);print('Frozen',sha(d/key),flush=True)
    if phase=='eval':
        rows=sc.pixels(repo,w);save(d/'rows525.json',rows)
        scores=sc.score(rows);save(d/'scores525.json',scores)
        rec=[read(d/'process'/(k+'.json')) for k in JOBS]
        cost=d/'cost525.json'
        seconds=sum(t['wall_s'] for t in rec)
        if cost.exists():
            keep=read(cost)
            need(keep['processes']==len(rec) and keep['wall_s']==seconds,'cost drift')
        else:
            save(cost,dict(processes=len(rec),wall_s=seconds,
                bytes=sum(f.stat().st_size for f in w.rglob('*') if f.is_file()),free=shutil.disk_usage(w).free))
        need(assets(repo)==p['assets'] and locked(repo)[0]==h and gate(repo,w,h,'eval')==lh,'postflight')
        equal(audit(repo),read(d/'audit525.json'))
        save(d/'manifest525.json',dict(plan=h,lock=lh,assets_after=True,
            files={k.relative_to(d).as_posix():sha(k) for k in sorted(d.rglob('*.json')) if k.name!='manifest525.json'}))
        sc.replay(repo,True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['plan','pilot','fit','eval','worker'])
    a.add_argument('--repo',type=Path,default=Path('.'))
    a.add_argument('--work',type=Path,default=Path('E:/projPaperNew_525'))
    a.add_argument('--tag',choices=list(JOBS))
    z=a.parse_args();repo=z.repo.resolve()
    need(all(os.getenv(k)=='1' for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']),'set BLAS threads to 1')
    if z.stage=='plan':plan(repo,z.work.resolve())
    elif z.stage=='worker':
        h,w,_=locked(repo)
        lh=gate(repo,w,h,JOBS[z.tag][1])
        worker(repo,w,h,z.tag,lh)
    else:run(repo,z.stage)
