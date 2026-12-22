"""Hotdog W/C/X engineering check. Subprocess isolation, single MI update, no saving."""
import argparse,datetime,json,os,shutil,subprocess,sys,time
from pathlib import Path
from audit520 import BASE,SEEDS,PLAN,OLD,OUT,audit,read,sha,need,save,digest
from score520 import HERE,LABELS,CAP,PAIRS,prior,draw,score,verify_trace
from start520 import adapt,Trace
V=Path('third_party/nerf-emitter-main')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def package():
    files={}
    for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        key,name=line.split('  ')
        need(Path(name).name==name and sha(HERE/name)==key,('package',name))
        files[name]=key
    need(set(files)=={x.name for x in HERE.iterdir() if x.suffix in ('.py','.md','.json')},'package inventory')
    return files
def sources(repo):
    p=read(repo/OLD/'plan519.json',PLAN)
    locked=p['source']
    orig={**locked['sources'],**{'Hotdog_5_19/'+k:v for k,v in locked['package'].items()}}
    verified={}
    for name,expected in orig.items():
        b=(repo/name).read_bytes()
        lf=b.replace(b'\r\n',b'\n')
        need(expected in (digest(b),digest(lf),digest(lf.replace(b'\n',b'\r\n'))),('changed 519 code',name))
        verified[name]=digest(b)
    for name in ['nerfstudio/engine/trainer.py','nerfstudio/models/sdf_nerfacto.py',
                 'nerfstudio/models/nerfacto.py','nerfstudio/fields/nerfacto_field.py',
                 'differentiable-sdf-rendering/python/variables.py']:
        verified[(V/name).as_posix()]=sha(repo/V/name)
    return dict(files=verified,package=package(),
                warm=digest(adapt(repo,False)[1].encode()),cold=digest(adapt(repo,True)[1].encode()))
def git(repo,*a):return subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
def check_assets(repo,p):
    old=prior(repo)
    lib=old.previous(repo)
    import hotdog_common516r as c
    q,lights=lib.oldmeta(repo)
    need(c.plan_and_sha()[0]==q and p['HU']==lights['SU'] and p['direction']==lights['direction'],'old plan')
    need(old.assets(repo)==p['anchors'],'u0 or sidecar changed')
    return {k:sha(f) for k,f in {'HU':c.LIGHT_DIR/'HU.pt','J':c.LIGHT_DIR/'J.npz',
            'geometry':c.GEOM_DIR/'geometry.pt','voxel':c.REPO/'scenes/init_voxels/hotdog-diffuse/sdf-data-.vol',
            'config':Path(q['config'])}.items()}
def plan(repo,work):
    p=read(repo/OLD/'plan519.json',PLAN)
    need(repo==Path(p['repo']).resolve() and git(repo,'rev-parse','HEAD')==BASE,'repo or base')
    need(not git(repo,'diff','--name-only','HEAD','--','experiments','gs_env','third_party','Hotdog_5_19',
                 'Hotdog_5_18',OLD.as_posix()),'old source edits')
    need(repo!=work and repo not in work.parents and (not work.exists() or not any(work.iterdir())),
         'fresh external workspace')
    d=repo/OUT
    need(not d.exists() or not any(d.iterdir()),'new result folder required')
    code=sources(repo)
    inputs=check_assets(repo,p)
    aa=audit(repo,True)
    work.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(work).free/2**30
    need(free>3,'provide 3 GiB on external drive')
    doc=dict(utc=now(),baseline=BASE,old=PLAN,work=str(work),repo=str(repo),seeds=list(SEEDS),labels=list(LABELS),
             free_gib=free,code=code,inputs=inputs,prior_audit=digest(json.dumps(aa,sort_keys=True).encode()),
             thresholds=CAP,pairs=[list(p) for p in PAIRS],design='W u0; C no u0; X no u0 and zero random field',
             stop='6 jobs then pilot. Only pass allows other 12. No checkpoint writes or full training.')
    save(d/'audit520.json',aa)
    save(d/'plan520.json',doc)
    save(work/'plan520.json',doc)
    print('Locked',sha(d/'plan520.json'),work,flush=True)
def locked(repo,offline=False):
    d=repo/OUT
    f=d/'plan520.json'
    doc=read(f)
    work=Path(doc['work'])
    ph=sha(f)
    need(ph==sha(work/f.name) and doc['repo']==str(repo) and doc['baseline']==BASE and doc['old']==PLAN,'lock')
    need(doc['code']==sources(repo) and doc['thresholds']==CAP,'sources changed')
    need(digest(json.dumps(read(d/'audit520.json'),sort_keys=True).encode())==doc['prior_audit'],'audit lock')
    if not offline:need(git(repo,'rev-parse','HEAD')==BASE,'HEAD drift')
    return doc,work,ph
def job(repo,s,l):
    doc,work,ph=locked(repo)
    p=read(repo/OLD/'plan519.json',PLAN)
    old=prior(repo);lib=old.previous(repo)
    import hotdog_common516r as c
    import hotdog_guard516r as gu
    from hook519 import Probe
    need(s in SEEDS and l in LABELS,'job')
    if s!=SEEDS[0]:
        pilot=read(repo/OUT/'pilot520.json')
        need(pilot['plan']==ph and pilot['pilot_ok'] is True,'pilot gate')
    lib.oldmeta(repo)
    cold=l[0]!='W'
    # Force G0 build+PDF code path even on offset 1 and repeat. No proposal is read.
    r=work/f's{s}'/l/'G0'
    r.mkdir(parents=True,exist_ok=False)
    c.R=r;c.WORK=r/'scratch';c.SEEDS=SEEDS
    shared=None;allowed=[]
    if not cold:
        shared=work/'shared'/f's{s}'
        for name in ('step-000001999.ckpt','sidecar-000001999.pt'):
            u=p['anchors'][str(s)][name]
            dst=shared/'u0/sdf-nerfacto/v1/nerfstudio_models'/name
            old.copy_once(u['path'],dst,u['sha'])
            allowed.append(dst.resolve())
    old.copy_once(repo/old.OLD/'plan516r.json',r/'plan516r.json',p['old_plan'])
    f,src=adapt(repo,cold)
    tr=Trace(r,l,allowed,[c.LIGHT_DIR/'HU.pt',c.GEOM_DIR/'geometry.pt'])
    sys.addaudithook(tr.audit_open)
    h=Probe(r,'G',draw(l))
    sys.argv=[str(f),'arm','--seed',str(s),'--out-root',str(r/'model'),'--arm','SU']
    ctx=dict(__file__=str(f),__name__='__main__',shared518=shared,pilot518=True,hook518=h,trace520=tr)
    try:exec(compile(src,str(f),'exec'),ctx)
    finally:save(r/'access520.json',tr.log)
    log=r/'logs'/f's{s}_SU'
    start=read(log/'train_SU_start.json')
    need(start['schedule_sha256_expected']==p['schedules'][str(s)] and
         [b['image_idx'] for b in h.buf]==start['schedule_first'],'camera schedule')
    need(start['light_witness']['light_sha256']==p['HU'] and start['light_witness']['direction_key']==p['direction'],'light')
    if cold:
        need(all(start[k] is None for k in ('loaded_step','u0_source_checkpoint','u0_source_checkpoint_sha256',
                                             'sidecar_restored')),'cold warm mix')
    else:
        a=p['anchors'][str(s)]
        need(start['loaded_step']==1999 and start['u0_source_checkpoint_sha256']==a['step-000001999.ckpt']['sha']
             and start['sidecar_restored']['sha256']==a['sidecar-000001999.pt']['sha'],'warm mismatch')
    need(len((log/'steps.jsonl').read_text(encoding='utf8').strip().splitlines())==1 and
         not list(r.rglob('*.ckpt')) and not list(r.rglob('sidecar*.pt')),'update count or output')
    h.log.update(seed=s,label=l,plan=ph,trace=tr.log,guard=gu.summary(),mi_state=tr.mi,
        init=start['params_sha256_start'],voxel=start['voxel_sha256'],u0=start['u0_source_checkpoint_sha256'],
        lr=start['lr'],t=start['t'],opt_keys=start['opt_keys'],
        proposal_sha=sha(r/'proposal.npz'),arrays_sha=sha(r/'arrays.npz'),
        start_sha=sha(log/'train_SU_start.json'),steps_sha=sha(log/'steps.jsonl'))
    verify_trace(h.log,l,s,ph)
    save(r/'done.json',h.log)
def run(repo,phase):
    doc,work,ph=locked(repo)
    d=repo/OUT
    p=read(repo/OLD/'plan519.json',PLAN)
    audit(repo)
    need(check_assets(repo,p)==doc['inputs'],'inputs')
    def one(s,l):
        f=d/'jobs'/f's{s}'/(l+'.json')
        r=work/f's{s}'/l/'G0'
        log=work/f'{s}_{l}.log'
        if f.is_file():
            j=read(f)
            need(j['result']==read(r/'done.json') and j['stdout_sha']==sha(log),'job drift')
            verify_trace(j['result'],l,s,ph)
            return
        need(not log.exists() and not r.exists() and shutil.disk_usage(work).free>2**30,'failed attempt or disk')
        tmp=work/'temp'
        tmp.mkdir(exist_ok=True)
        env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,'-u',str(HERE/'run520.py'),'job','--repo',str(repo),'--seed',str(s),'--label',l]
        print('Run',s,l,log,flush=True)
        start=time.monotonic()
        with log.open('xb') as stdout:
            code=subprocess.run(cmd,cwd=repo,env=env,stdout=stdout,stderr=subprocess.STDOUT).returncode
        need(code==0,(code,log))
        v=read(r/'done.json')
        verify_trace(v,l,s,ph)
        save(f,dict(result=v,wall_s=time.monotonic()-start,stdout_sha=sha(log),utc=now()))
    s=SEEDS[0]
    for l in LABELS:one(s,l)
    pilot=score(repo,(s,),work,ph)
    save(d/'pilot520.json',pilot)
    print('Pilot',pilot['by_seed'][str(s)]['verdict'])
    if pilot['pilot_ok'] and phase=='pilot':return
    results=pilot
    if pilot['pilot_ok']:
        for s in SEEDS[1:]:
            for l in LABELS:one(s,l)
        results=score(repo,SEEDS,work,ph)
    save(d/'scores520.json',results)
    need(check_assets(repo,p)==doc['inputs'],'assets after')
    locked(repo)
    files={x.relative_to(d).as_posix():sha(x) for x in sorted(d.rglob('*.json')) if x.name!='manifest520.json'}
    need(len([x for x in files if x.startswith('jobs/')])==results['jobs'],'inventory')
    save(d/'manifest520.json',dict(plan=ph,jobs=results['jobs'],files=files,assets_after=True))
    print('Decision',results['first_step_supported'],'Training authorized: false')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('plan','pilot','all','job'))
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--work',type=Path,default=Path('E:/projPaperNew_520'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--label',choices=LABELS)
    a=p.parse_args()
    repo=a.repo.resolve()
    if a.phase=='plan':plan(repo,a.work.resolve())
    elif a.phase=='job':job(repo,a.seed,a.label)
    else:run(repo,a.phase)
