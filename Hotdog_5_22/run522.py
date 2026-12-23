"""Windows driver. Each render job has its own process, output path and log."""
from pathlib import Path
import time, argparse, shutil, sys, subprocess, os
import numpy as np
from audit522 import HERE,BASE,PH,OLD,OUT,need,sha,read,save,FRAMES,SEEDS,TOKEN,equal,audit
from native522 import TRIAL,worker
from scale522 import PRIMARY,ARMS,closure,change
import score522,run521
from run521 import now,head
def code(repo):
    p=read(repo/OLD/'plan521.json',PH)
    need(p['code']==run521.sources(repo),'legacy source drift')
    hashes={}
    for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,name=line.split('  ')
        need(name==Path(name).name and sha(HERE/name)==h,('package',name))
        hashes[name]=h
    need(set(hashes)=={v.name for v in HERE.iterdir() if v.suffix in ['.md','.py','.json']},'package entries')
    return hashes
def check_assets(repo,old):
    p=read(repo/OLD/'plan521.json',PH)
    need(sha(old/'plan521.json')==PH and run521.inputs(repo)==p['controls'],'old assets')
    for s in SEEDS:
        for g in 'JU':
            k=f'{s}_{g}'
            m=read(repo/OLD/'maps'/(k+'.json'))
            need(m['plan']==PH and all(sha(old/'maps'/k/(n+'.npy'))==h for n,h in m['hashes'].items()),'maps')
            need(sha(old/'jobs'/(k+'_G.npz'))==read(repo/OLD/'jobs'/(k+'_U.json'))['proposal_sha'],'proposal')
def plan(repo,work):
    old=Path(read(repo/OLD/'plan521.json',PH)['work']).resolve()
    d=repo/OUT
    need(head(repo)==BASE and repo==HERE.parent==Path('D:/projPaperNew').resolve(),'baseline or project root')
    need(all(work!=v and v not in work.parents for v in (repo,old)),'external directory')
    need(not work.exists() or not any(work.iterdir()),'work not empty')
    need(not d.exists() or not any(d.iterdir()),'results not empty')
    pkg=code(repo);report=audit(repo,True);equal(report,read(HERE/'reference522.json'))
    check_assets(repo,old)
    work.mkdir(exist_ok=True,parents=True)
    need(shutil.disk_usage(work).free>2**30,'need 1 GiB reserve')
    save(d/'audit522.json',report)
    p=dict(utc=now(),base=BASE,prior_plan=PH,work=str(work),repo=str(repo),old=str(old),
        seeds=list(SEEDS),frames=FRAMES,folds=np.array(FRAMES).reshape(4,4).tolist(),
        draws=2,spp=256,primary=PRIMARY,arms=list(ARMS),trial=list(TRIAL),package=pkg,
        audit=sha(d/'audit522.json'),protocol='RUN_5_22.md + locked code',
        new_images=dict(pilot=96,jobs=576,restoration=8),full_training_allowed=False,quality_claim=False)
    save(d/'plan522.json',p);save(work/'plan522.json',p)
    print('Locked',sha(d/'plan522.json'),flush=True)
def locked(repo,offline=False):
    d=repo/OUT;p=read(d/'plan522.json');h=sha(d/'plan522.json')
    w=Path(p['work']);old=Path(p['old'])
    need(p['prior_plan']==PH and p['base']==BASE and p['repo']==str(repo) and p['frames']==FRAMES and
         sha(w/'plan522.json')==h and p['audit']==sha(d/'audit522.json') and p['package']==code(repo),'lock drift')
    if not offline:need(head(repo)==BASE,'HEAD changed')
    return h,w,old
def jobs(pilot):
    return [(123,'U',l) for l in 'UJ'] if pilot else [(s,g,'U') for s in SEEDS for g in 'JU']
def validate(repo,work,old,h,pilot):
    lane='pilot' if pilot else 'jobs'
    frames=FRAMES[::4] if pilot else FRAMES
    checks=[];restores=[];total=0;signal=0.;same=[];base=[];calls=0
    for s,g,l in jobs(pilot):
        key=f'{s}_{g}_{l}';d=repo/OUT
        q=read(d/lane/(key+'.json'));ref=read(repo/OLD/'jobs'/(key+'.json'))
        status=read(d/'process'/f'{lane}_{key}.json')
        need(status['exit_code']==0 and status['plan']==h and status['log']==sha(work/f'{lane}_{key}.log'),'status')
        need(q['plan']==h and q['intervention']=='zero_shell' and
             q['trial']==(list(TRIAL) if pilot else None) and q['restored'] and max(q['roundtrip'])<=1e-5,'restore')
        for field in ('geometry','seed','lamp','direction','host_sha','map_sha','sdf','original',
                      'installed','token','light_sha','shell_sha'):
            need(q[field]==ref[field],('legacy pair',key,field))
        name=f'{s}_{g}_G.npz' if l=='U' else f'{s}_{g}_J_G.npz'
        need(q['proposal_sha']==sha(work/lane/name) and q['token']==TOKEN and
             q['pdf']['sample_pdf_rel']<=1e-5 and q['pdf']['min_pdf']>0 and
             max(q['pdf']['analytic_rel'],q['pdf']['analytic_uniform_rel'])<.01,'proposal or PDF')
        need(q['guard']['installed'] and q['guard']['mode']=='train' and not q['guard']['blocked']
            and q['neural_calls']==0 and q['gs_calls']>0 and q['n_renders']==(48 if pilot else 96)
            and list(q['frames'])==frames,'guards or budget')
        total+=q['n_renders'];restores.extend(q['roundtrip']);calls+=q['gs_calls']
        for f in frames:
            a=q['frames'][f];b=ref['frames'][f]
            need(a['pair']==b['pair'] and a['coverage']>=.90 and a['lookup']<=.001 and a['dir_calls']>0,'frame')
            path=work/lane/key/(f+'.npz')
            origin=old/'jobs'/key/(f+'.npz')
            need(sha(path)==a['hash'] and sha(origin)==b['hash'],'array hash')
            with np.load(path,allow_pickle=False) as z,np.load(origin,allow_pickle=False) as prior:
                for tag in ('y','pix','bg_y','bg_pix'):
                    need(np.array_equal(z[tag],prior[tag]),'sample or target')
                for name in score522.KEYS:
                    v=z[name].astype(float);raw=prior[name].astype(float)
                    need(v.shape==raw.shape and np.isfinite(v).all(),'pixel shape')
                    signal+=float(np.abs(raw-v).sum())
                    if pilot:
                        pred=change(raw,v,np.array(TRIAL),False)
                        checks.append(closure(pred,z['check_'+name].astype(float)))
                        if l=='J':
                            with np.load(work/lane/f'{s}_{g}_U'/(f+'.npz'),allow_pickle=False) as u:
                                same.append(closure(u[name].astype(float),v))
                    elif s==123 and g=='U' and f in FRAMES[::4]:
                        with np.load(work/'pilot'/key/(f+'.npz'),allow_pickle=False) as p:
                            base.append(closure(p[name].astype(float),v))
    need(signal>1e-4 and ((len(checks)==32 and len(same)==16) if pilot else len(base)==16),'missing closures')
    return dict(plan=h,ok=True,gs_calls=calls,neural_calls=0,n_renders=total,
        max_restore=max(restores),trial=checks,near_agreement=same,pilot_agreement=base,
        max_rel_l1=max(checks+same+base+restores),n_restore=len(restores)//2)
def launch(repo,h,work,pilot):
    lane='pilot' if pilot else 'jobs'
    for s,g,l in jobs(pilot):
        tag=f'{lane}_{s}_{g}_{l}'
        path=work/(tag+'.log');out=repo/OUT/'process'/(tag+'.json')
        if out.exists():
            a=read(out);need(a['exit_code']==0 and a['plan']==h and a['log']==sha(path),'old process')
            continue
        need(not path.exists() and shutil.disk_usage(work).free>2**29,('space or existing attempt',path))
        tmp=work/'tmp';tmp.mkdir(exist_ok=True)
        env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,'-u',str(HERE/'run522.py'),'worker','--repo',str(repo),
             '--job',str(s),g,l,lane]
        start=now();t=time.monotonic();print(start,tag,flush=True)
        with path.open('xb') as f:
            rc=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        save(out,dict(utc=start,finish=now(),exit_code=rc,wall_s=time.monotonic()-t,log=sha(path),plan=h))
        need(rc==0,('inspect log',path))
def run(repo,pilot):
    h,w,old=locked(repo);d=repo/OUT
    check_assets(repo,old)
    if not pilot:equal(validate(repo,w,old,h,True),read(d/'pilot522.json'))
    launch(repo,h,w,pilot)
    verified=validate(repo,w,old,h,pilot)
    if pilot:
        save(d/'pilot522.json',verified);print('Pilot OK',verified['max_rel_l1']);return
    save(d/'verify522.json',verified)
    result=score522.analyze(repo,w,old,h)
    check_assets(repo,old);equal(audit(repo),read(d/'audit522.json'));locked(repo)
    rec=[read(p) for p in sorted((d/'process').glob('*.json'))];need(len(rec)==8,'jobs')
    save(d/'cost522.json',dict(n_processes=len(rec),process_wall_s=sum(r['wall_s'] for r in rec),
        bytes=sum(p.stat().st_size for p in w.rglob('*') if p.is_file()),free_bytes=shutil.disk_usage(w).free))
    save(d/'manifest522.json',dict(plan=h,assets_after=True,files={
        p.relative_to(d).as_posix():sha(p) for p in sorted(d.rglob('*.json')) if p.name!='manifest522.json'}))
    print('Decision',result['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['plan','worker','pilot','all'])
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--job',nargs=4);p.add_argument('--work',type=Path,default=Path('E:/projPaperNew_522'))
    args=p.parse_args();repo=args.repo.resolve()
    if args.phase=='plan':plan(repo,args.work.resolve())
    elif args.phase=='worker':
        h,w,old=locked(repo);s,g,l,lane=args.job
        need(lane in ['pilot','jobs'] and (int(s),g,l) in jobs(lane=='pilot'),'unknown job')
        if lane=='jobs':need(read(repo/OUT/'pilot522.json')['ok'],'pilot')
        worker(repo,w,h,int(s),g,l,lane=='pilot')
    else:run(repo,args.phase=='pilot')
