"""Execute independent first-step witnesses. Never load step 2319 for optimization."""
from pathlib import Path
import sys,os,subprocess,shutil,time,datetime,argparse
import numpy as np
from audit519 import BASE,PRE,OLD,OUT,HERE,SEEDS,audit,read,require,sha,digest,save
from hook519 import Probe
LABELS=['B0','B1','B2','L1','L2','F0','Frep','G0','Grep']+[a+str(i) for i in range(1,6) for a in 'FG']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def args_for(label):
    require(label in LABELS,'job name')
    return label[0],int(label[1:]) if label[0] in 'FG' and label[1:].isdigit() else 0
def previous(repo):
    for x in ('experiments','Hotdog_5_18'):
        p=str(repo/x)
        if p not in sys.path:sys.path.insert(0,p)
    import run518 as old
    require(Path(old.__file__).resolve()==repo/'Hotdog_5_18/run518.py','different adapter')
    return old
def adapter(repo):
    lib=previous(repo)
    f,code=lib.adapt(repo,'train')
    # Reuse one verified scratch copy of each u0, with fresh config, model and logs per job.
    for a,b in [('dst_ck = ckpt_dir / src_ck.name','dst_ck = src_ck'),
                ('dst_sc = ckpt_dir / src_sc.name','dst_sc = src_sc'),
                ('load_dir = ckpt_dir; load_step = 1999','load_dir = u0_ckpt_dir; load_step = 1999'),
                ('sha256_file(ckpt_dir / "step-000001999.ckpt")','sha256_file(u0_ckpt_dir / "step-000001999.ckpt")')]:
        code=lib.one(code,a,b)
    compile(code,str(f),'exec')
    return f,code
def locks(repo):
    d=read(repo/PRE/'plan518.json','cd7a665bbe3013ed5df68777e96204ff14cbb2bd16168a0bb2ff2d6e14815eb9')
    keys=list(d['code']['original'])+['Hotdog_5_18/'+k for k in d['code']['package']]
    keys+=['gs_env/shell_cuda.py','gs_env/csrc/shell_query_kernel.cu']
    keys+=['third_party/nerf-emitter-main/'+f for f in ['nerfstudio/path_guiding/vmf_guiding.py','nerfstudio/model_components/gmm_cluster_light.py',
          'nerfstudio/model_components/output_light_pc.py','nerfstudio/utils/mi_util.py',
          'differentiable-sdf-rendering/python/emitters/vMF.py','differentiable-sdf-rendering/python/emitters/gs_env_op.py']]
    return dict(sources={k:sha(repo/k) for k in keys},adapter=digest(adapter(repo)[1].encode()),
                package={f.name:sha(f) for f in HERE.iterdir() if f.suffix in ('.md','.py','.json')})
def assets(repo):
    d=read(repo/PRE/'plan518.json')
    prior=Path(d['work'])
    frozen=read(repo/PRE/'frozen518.json','0bca8983fa9f184f0026551dd1dabd1710e85cd8eb66553a2f138eeefa775c36')
    ep=read(repo/PRE/'evidence/HU0/endpoints516.json',frozen['endpoints']['HU0'])
    anchors={}
    for s in SEEDS:
        g=ep['seeds'][str(s)]
        folder=prior/'models/HU0'/f's{s}'/'u0/sdf-nerfacto/v1/nerfstudio_models'
        anchors[str(s)]={}
        for name,key in [('step-000001999.ckpt','u0'),('sidecar-000001999.pt','u0_sidecar_sha256')]:
            path=folder/name
            require(sha(path)==g[key],('u0',path))
            anchors[str(s)][name]=dict(path=str(path),sha=g[key])
    return anchors
def copy_once(f,t,h):
    t.parent.mkdir(exist_ok=True,parents=True)
    if not t.exists():shutil.copy2(f,t)
    require(sha(t)==h,('integrity',t))
def plan(repo,work):
    old=previous(repo)
    import hotdog_common516r as c
    git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
    require(repo==c.ROOT.resolve() and git('rev-parse','HEAD')==BASE,'baseline or Windows workspace')
    require(not git('diff','--name-only','HEAD','--','experiments','gs_env','third_party','Hotdog_5_18',str(PRE)),'source edits')
    require(work!=repo and repo not in work.parents and (not work.exists() or not any(work.iterdir())),'fresh external work')
    require(not (repo/OUT).exists() or not any((repo/OUT).iterdir()),'new result folder required')
    a=audit(repo)
    oldplan,light=old.oldmeta(repo)
    require(c.plan_and_sha()[0]==oldplan,'original controls')
    anchors=assets(repo)
    work.mkdir(exist_ok=True,parents=True)
    free=shutil.disk_usage(work).free/2**30
    require(free>5,('provide 5 GiB work space',free))
    d=dict(stage='5.19',repo=str(repo),baseline=BASE,work=str(work),utc=now(),source=locks(repo),anchors=anchors,free_gib=free,
        stages=LABELS,seeds=SEEDS,old_metrics=a['verified_metrics'],old_plan=sha(repo/OLD/'plan516r.json'),
        HU=light['SU'],direction=light['direction'],schedules=read(repo/PRE/'plan518.json')['schedules'],
        reference='B native rebuild; L rebuild then overwrite with B0; F replay B0 only; G deterministic GS-derived only',
        control='6 draw pairs per seed; seeds and seed_grad both offset by 65536*j; fixed first MI batch',
        training='one disposable update each from 1999. No mask loss, no test images, no 2319 checkpoint scoring',
        criteria='score519.py decisions and RUN_5_19.md; engineering screen only')
    save(repo/OUT/'plan519.json',d)
    save(work/'plan519.json',d)
    print('LOCK',sha(work/'plan519.json'),work)
def locked(repo):
    p=repo/OUT/'plan519.json'
    d=read(p)
    work=Path(d['work'])
    require(str(repo)==d['repo'] and sha(p)==sha(work/p.name) and locks(repo)==d['source'],'plan or source drift')
    return d,work
def job(repo,s,label):
    d,work=locked(repo)
    lib=previous(repo)
    import hotdog_common516r as c
    import hotdog_guard516r as gu
    lib.oldmeta(repo)
    arm,draw=args_for(label)
    r=work/f's{s}'/label
    r.mkdir(parents=True,exist_ok=False)
    c.R=r
    c.WORK=r/'scratch'
    c.SEEDS=SEEDS
    shared=work/'shared'/f's{s}'
    for name,f in d['anchors'][str(s)].items():
        copy_once(f['path'],shared/'u0/sdf-nerfacto/v1/nerfstudio_models'/name,f['sha'])
    copy_once(repo/OLD/'plan516r.json',r/'plan516r.json',d['old_plan'])
    f,src=adapter(repo)
    h=Probe(r,arm,draw)
    sys.argv=[str(f),'arm','--seed',str(s),'--out-root',str(r/'model'),'--arm','SU']
    ctx=dict(__file__=str(f),__name__='__main__',shared518=shared,pilot518=True,hook518=h)
    exec(compile(src,str(f),'exec'),ctx)
    log=r/'logs'/f's{s}_SU'
    start=read(log/'train_SU_start.json')
    require(start['schedule_sha256_expected']==d['schedules'][str(s)] and start['loaded_step']==1999,'schedule')
    require([b['image_idx'] for b in h.buf]==start['schedule_first'],'image order')
    require(start['light_witness']['light_sha256']==d['HU'] and start['light_witness']['direction_key']==d['direction'],'HU')
    require(start['u0_source_checkpoint_sha256']==d['anchors'][str(s)]['step-000001999.ckpt']['sha'],'u0')
    require(start['sidecar_restored']['sha256']==d['anchors'][str(s)]['sidecar-000001999.pt']['sha'],'sidecar')
    steps=(log/'steps.jsonl').read_text(encoding='utf8').strip().splitlines()
    require(len(steps)==1 and h.log['step']==2000 and not list(r.rglob('*.ckpt')),'not a single disposable step')
    guard=gu.summary()
    require(guard['mode']=='train' and guard['installed'] and not guard['blocked'],'training guard')
    require(h.log['builds']==1 and h.log['calls'].get('nerf_eval')==0,'NeRF radiance or multiple builds')
    h.log.update(seed=s,label=label,plan=sha(work/'plan519.json'),guard=guard,u0=start['u0_source_checkpoint_sha256'],
                 proposal_sha=sha(r/'proposal.npz'),arrays_sha=sha(r/'arrays.npz'),
                 start_sha=sha(log/'train_SU_start.json'),steps_sha=sha(log/'steps.jsonl'))
    save(r/'done.json',h.log)
def run(repo,phase):
    from score519 import analyze
    d,work=locked(repo)
    dest=repo/OUT
    for s in SEEDS:
        for label in LABELS:
            r=work/f's{s}'/label
            out=dest/'jobs'/f's{s}'/(label+'.json')
            if not out.exists():
                require(shutil.disk_usage(work).free>2**30,'work drive under 1 GiB')
                require(not r.exists(),('isolate failed job first',r))
                log=work/f'{s}_{label}.log'
                cmd=[sys.executable,'-u',str(HERE/'run519.py'),'job','--repo',str(repo),'--seed',str(s),'--label',label]
                print('Start',s,label,log,flush=True)
                tmp=work/'temp'
                tmp.mkdir(exist_ok=True)
                start=time.monotonic()
                with log.open('xb') as f:
                    ret=subprocess.run(cmd,cwd=repo,stdout=f,stderr=subprocess.STDOUT,
                         env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')).returncode
                require(ret==0,(log,ret))
                rec=read(r/'done.json')
                save(out,dict(result=rec,wall_s=time.monotonic()-start,utc=now(),stdout_sha=sha(log)))
            rec=read(out)['result']
            require(rec==read(r/'done.json') and rec['plan']==sha(work/'plan519.json') and rec['label']==label and
                    rec['arrays_sha']==sha(r/'arrays.npz') and rec['proposal_sha']==sha(r/'proposal.npz'),'job drift')
            if phase=='pilot' and label=='Grep':
                check=analyze(repo,work,[s],pilot=True)
                save(dest/'pilot519.json',check)
                print('Pilot verified',check['by_seed'][str(s)]['model_calls'])
                return
            if s==SEEDS[0] and label=='Grep':
                pilot=analyze(repo,work,[s],pilot=True)
                save(dest/'pilot519.json',pilot)
    require(assets(repo)==d['anchors'],'old start changed')
    summary=analyze(repo,work,SEEDS)
    save(dest/'scores519.json',summary)
    files={x.relative_to(dest).as_posix():sha(x) for x in sorted((dest/'jobs').rglob('*.json'))}
    require(len(files)==len(LABELS)*3,'record count')
    save(dest/'manifest519.json',dict(files=files,plan=sha(work/'plan519.json'),pilot=sha(dest/'pilot519.json'),scores=sha(dest/'scores519.json')))
    print('Decision',summary['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('plan','pilot','all','job'))
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--work',type=Path,default=Path('E:/projPaperNew_519'))
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--label',choices=LABELS)
    a=p.parse_args()
    repo=a.repo.resolve()
    if a.phase=='plan':plan(repo,a.work.resolve())
    elif a.phase=='job':job(repo,a.seed,a.label)
    else:run(repo,a.phase)

