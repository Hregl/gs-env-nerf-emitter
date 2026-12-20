"""Single-GPU launcher for the existing Windows Head checkout. Uses separate processes.
This wrapper changes runtime paths and seed controls only. It never patches a file in the base repo.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, importlib, json, os, platform, subprocess, sys, time, re
import score515 as sc
from score515 import BASE, SEEDS, ARMS, MODES, load, save, sha, need, schedule, schedule_hash

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=ROOT/'third_party/nerf-emitter-main'
RUN=ROOT/'results/head_replication_515'
OUT=REPO/'outputs/synthetic/head_replication_515'
PLAN=RUN/'plan515.json'
LOCK=RUN/'endpoints515.json'
SRC=['head_train513','head_common514','head_eval514','head_guard514','head_relight514']
def now():
    return datetime.now(timezone.utc).isoformat()
def is_relative_to(path, base):
    # Python 3.8 compatibility (Path.is_relative_to was added in 3.9).
    try:
        Path(path).resolve().relative_to(Path(base).resolve())
        return True
    except ValueError:
        return False
def write_once(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        need(load(p)==value,('conflicting lock',p))
        return
    with open(p,'x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def plan_environment():
    # Recorded for provenance only; does not affect training or scoring semantics.
    info={}
    def run(cmd, cwd=None):
        try:
            return subprocess.check_output(cmd,cwd=cwd,text=True,stderr=subprocess.DEVNULL).strip()
        except Exception as e:
            return None
    info['platform']=platform.platform()
    info['python']=sys.version.replace('\n',' ')
    info['python_executable']=sys.executable
    info['torch']=run([sys.executable,'-c','import torch;print(torch.__version__,"cuda",torch.version.cuda,"avail",torch.cuda.is_available(),"dev",torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'])
    info['mitsuba']=run([sys.executable,'-c','import mitsuba;print(mitsuba.__version__)'])
    info['drjit']=run([sys.executable,'-c','import drjit;print(drjit.__version__)'])
    info['nvidia_smi']=run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,cuda_version','--format=csv,noheader'])
    info['git_head']=run(['git','rev-parse','HEAD'],cwd=str(ROOT))
    info['git_branch']=run(['git','rev-parse','--abbrev-ref','HEAD'],cwd=str(ROOT))
    info['git_status_porcelain']=run(['git','status','--porcelain'],cwd=str(ROOT))
    return info
def files():
    items=[ROOT/'experiments'/(k+'.py') for k in SRC]
    items+=[ROOT/'Head_5_14'/f for f in ('audit514.py','score514.py','reference513.json')]
    items+=[HERE/f for f in ('score515.py','run515.py','RUN_5_15.md','reference514.json')]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in items}
def assets():
    ref=load(ROOT/'Head_5_14/reference513.json')['locks']
    targets={'results/head_capacity_55/lights/A.pt':ref['J']['light'],
        'results/head_shared_512/lights/SU.pt':ref['SU']['light'],
        'results/head_direction_59/lights/J.npz':sc.JFILE}
    old='third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/'
    targets[old+'eval_config.yml']=ref['Nold']['config']
    targets[old+'nerfstudio_models/step-000002319.ckpt']=ref['Nold']['checkpoint']
    for f,digest in targets.items():
        need(sha(ROOT/f)==digest,('asset mismatch',f))
    return targets
def verify_plan():
    p=load(PLAN)
    need(p['baseline']==BASE and p['seeds']==list(SEEDS) and p['arms']==list(ARMS)
         and p['sources']==files(),'plan or sources changed, review before running')
    return p
def start():
    if PLAN.exists():
        need(verify_plan()['assets']==assets(),'changed assets')
        return
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    need(head==BASE,('use the clean baseline for plan creation',head,BASE))
    subprocess.run(['git','diff','--exit-code','--quiet',BASE,'--','experiments','gs_env','Head_5_14',
                   'Head_5_13','results/head_generalization_514'],cwd=ROOT,check=True)
    need(not OUT.exists() and not LOCK.exists(),'unexpected output root')
    audit=sc.audit(ROOT)
    from audit514 import check_equal
    check_equal(load(HERE/'reference514.json'),audit)
    save(RUN/'audit515.json',audit)
    order={str(s):list(ARMS if i%2==0 else ARMS[::-1]) for i,s in enumerate(SEEDS)}
    p=dict(baseline=BASE,utc=now(),seeds=list(SEEDS),arms=list(ARMS),arm_order=order,
        schedule_sha256={str(s):schedule_hash(s) for s in SEEDS},sources=files(),assets=assets(),
        hypothesis='SU-Nold, macro PSNR on the three fixed XMLs, camera-clustered, fixed lights',
        secondary=['SU-J','novel SU-Nold','training seed consistency','novel Nold/SU hot speed'],
        train='separate u0 per seed, 2000 steps then 320 paired MI updates, no emitter refit',
        render_seeds=[0,1000],relight_seed=0,envs=list(MODES[1:]),decision='score515.py verdict',
        python=sys.executable,environment=plan_environment())
    write_once(PLAN,p)
    print('Plan SHA256',sha(PLAN),flush=True)
def sd(seed):
    return 's'+str(seed)
def configdir(seed,a):
    return OUT/sd(seed)/a/'sdf-nerfacto/v1'
def validate_train(seed,a):
    p=RUN/sd(seed)
    u=load(p/'u0_witness.json')
    uroot=configdir(seed,'u0')
    ck=uroot/'nerfstudio_models/step-000001999.ckpt'
    side=ck.with_name('sidecar-000001999.pt')
    need(u['step']==1999 and u['checkpoint_sha256']==sha(ck) and side.is_file(),'pretrain binding')
    cfg=uroot/'config.yml'
    need(u['config_sha256']==sha(cfg),'u0 config')
    need(re.search(r'(?m)^machine:.*\n(?:  [^\n]*\n)*?  seed: '+str(seed)+r'\s*$',cfg.read_text(encoding='utf8')),
         ('u0 machine seed',seed))
    if a=='u0':
        return {'u0':u['checkpoint_sha256'],'sidecar':sha(side),'config':u['config_sha256']}
    base=configdir(seed,a)
    md=base/'nerfstudio_models'
    stem=p/'logs'/('train_'+a)
    t=load(str(stem)+'_start.json')
    ep=load(str(stem)+'_checkpoints.json')['2319']
    want=load(ROOT/'Head_5_14/reference513.json')['locks'][a]
    need(t['arm']==a and t['loaded_step']==1999 and t['dir_backend']=='deployed','start')
    need(t['u0_checkpoint_sha256']==u['checkpoint_sha256']==sha(md/ck.name)
         and sha(md/side.name)==sha(side),('wrong u0',seed,a))
    need(t['schedule_sha256']==schedule_hash(seed),'schedule seed')
    need(t['config_sha256']==sha(base/'config.yml') and ep['checkpoint_sha256']==sha(md/'step-000002319.ckpt'),
         'end bindings')
    need(re.search(r'(?m)^machine:.*\n(?:  [^\n]*\n)*?  seed: '+str(seed)+r'\s*$',(base/'config.yml').read_text(encoding='utf8')),
         ('arm machine seed',a))
    guard=t['sealed_guard']
    need(not guard['eval_dataloader_cached_batch'] and guard['eval_num_images_to_sample_from']==0,'training access')
    w=t['light_witness']
    need(w['light_sha256']==want['light'] and w['direction']['key']==sc.DKEY
         and w['direction']['sha256']==sc.JFILE,'wrong light')
    stepfile=Path(str(stem)+'_steps.jsonl')
    rows=[json.loads(x) for x in stepfile.read_text(encoding='utf8').splitlines() if x.strip()]
    need([r['step'] for r in rows]==list(range(2000,2320)),'incomplete step log')
    expected=schedule(seed)
    old,_,_=sc.previous(ROOT)
    stems=[Path(f).stem for f in t['train_files']]
    need(len(stems)==180 and set(stems)==({f'{i:04d}' for i in range(200)}-set(old.TEST)),'train split')
    for r,b in zip(rows,expected):
        images=r['images']
        need([x['image_idx'] for x in images]==b and [x['stem'] for x in images]==[stems[i] for i in b],
             ('MI stream',seed,a,r['step']))
    shell=rows[-1]['gs_shell']
    need(shell['has_dir'] and shell['dir_key']==sc.DKEY and shell['dir_backward_rays']>0
         and shell['dir_forward_rays']>0 and shell['dir_bwd_grad_abs']>0,'missing directional VJP')
    paired={k:t[k] for k in ['params_sha256_start','train_files','lr','t','u0_checkpoint_sha256']}
    paired['trace']=[(r['images'],r['lr_before'],r['lr_after']) for r in rows]
    light=dict(config=t['config_sha256'],checkpoint=ep['checkpoint_sha256'],light=want['light'],direction=sc.DKEY)
    return light,paired,dict(step_log_sha256=sha(stepfile),wall_s=sum(r['wall_s'] for r in rows),
          peak_gpu_mib=max(r['gpu_peak_mib'] for r in rows),direction_backward_rays=shell['dir_backward_rays'],
          fallback_rays=shell['fallback_rays'])
FIELD=('_model.field.mlp_base_grid.tcnn_encoding.params',
       '_model.field.mlp_base_mlp.tcnn_encoding.params',
       '_model.field.mlp_head.tcnn_encoding.params',
       '_model.field.embedding_appearance.embedding.weight')
def field_hash(seed,a):
    # Read only the three local training runs created here, never an external checkpoint.
    import torch
    step=1999 if a=='u0' else 2319
    f=configdir(seed,a)/'nerfstudio_models'/f'step-{step:09d}.ckpt'
    ck=torch.load(str(f),map_location='cpu',weights_only=False)
    need(ck['step']==step,'checkpoint step')
    return {k:hashlib.sha256(ck['pipeline'][k].detach().contiguous().numpy().tobytes()).hexdigest()
            for k in FIELD}
def freeze():
    p=verify_plan()
    need(assets()==p['assets'],'changed assets')
    lock={'plan_sha256':sha(PLAN),'seeds':{}}
    seen_grids=set()
    seen={load(ROOT/'Head_5_14/reference513.json')['u0']}
    for s in SEEDS:
        v=validate_train(s,'u0')
        need(v['u0'] not in seen,'same pretrain checkpoint')
        seen.add(v['u0'])
        v['field_sha256']=field_hash(s,'u0')
        grid=v['field_sha256'][FIELD[0]]
        need(grid not in seen_grids,'identical pretrained grid across seeds')
        seen_grids.add(grid)
        v.update(schedule_sha256=schedule_hash(s),locks={},training={})
        trace=None
        for arm in ARMS:
            light,pair,metrics=validate_train(s,arm)
            need(trace is None or trace==pair,('pair start, schedule, render seed or LR mismatch',s))
            trace=pair
            v['locks'][arm]=light
            metrics['field_sha256']=field_hash(s,arm)
            need(metrics['field_sha256']==v['field_sha256'],('neural parameters changed',s,arm))
            v['training'][arm]=metrics
        lock['seeds'][str(s)]=v
    write_once(LOCK,lock)
    print('Frozen before evaluation',sha(LOCK),flush=True)


def worker(mode,seed,a):
    verify_plan()
    sys.path.insert(0,str(ROOT/'experiments'))
    if mode=='train':
        need(seed in SEEDS and a in ('u0',)+ARMS and not LOCK.exists(),'invalid training job')
        h=importlib.import_module('head_train513')
        need(ROOT==h.ROOT.resolve(),'use the §5.13 project root')
        make=h.make_config
        def make_seeded(*args,**kwargs):
            cfg=make(*args,**kwargs)
            cfg.machine.seed=seed
            return cfg
        h.make_config=make_seeded
        h.schedule513=lambda:schedule(seed)
        sys.argv=[h.__file__,'--mode','pretrain' if a=='u0' else 'arm',
                  '--output-root',str(OUT/sd(seed)),'--results-root',str(RUN/sd(seed))]
        if a!='u0':
            sys.argv.extend(['--arm',a])
        h.main()
    else:
        need(mode in MODES and ((a=='Nold' and seed==0) or (a in ARMS and seed in SEEDS)),'invalid eval job')
        lock=load(LOCK)
        need(lock['plan_sha256']==sha(PLAN),'lock mismatch')
        group='Nold' if a=='Nold' else sd(seed)
        c=importlib.import_module('head_common514')
        need(c.ROOT.resolve()==ROOT,'use the §5.14 project root')
        c.RESULTS=RUN/group
        c.OUT_ROOT=OUT/group
        c.TRAIN513_LOGS=c.RESULTS/'logs'
        if a!='Nold':
            c.load_reference=lambda:lock['seeds'][str(seed)]
        runner=importlib.import_module('head_eval514' if mode=='novel' else 'head_relight514')
        need(runner.RESULTS==RUN/group and is_relative_to(runner.EXPORT,RUN/group),'unsafe output path')
        sys.argv=[runner.__file__,'--arm',a]
        if mode!='novel':
            sys.argv.extend(['--env',mode])
        runner.main()
def clean_env():
    env={k:v for k,v in os.environ.items() if not k.startswith(
          ('GS_', 'PAIR_', 'SDF_', 'ALB_', 'MI_', 'CALIB_', 'LIGHT_', 'SHELL_'))}
    paths=[REPO,REPO/'differentiable-sdf-rendering/python',ROOT,ROOT/'tools',ROOT/'experiments',
           ROOT/'Head_5_9/Head_5_9']+[ROOT/('Head_5_'+str(x)) for x in range(10,15)]
    env.update(PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONUTF8='1',PYTHONUNBUFFERED='1',
               PYTHONIOENCODING='utf-8',OPENCV_IO_ENABLE_OPENEXR='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env
def job(mode,seed,a):
    name=f'{mode}_{seed}_{a}'
    tag=RUN/'completed'/(name+'.json')
    anchor=sha(PLAN if mode=='train' else LOCK)
    group='Nold' if a=='Nold' else sd(seed)
    target=(RUN/group/'export'/mode/(a+'.json')) if mode!='train' else (
        (RUN/group/'u0_witness.json') if a=='u0' else (RUN/group/'logs'/f'train_{a}_checkpoints.json'))
    if tag.exists():
        data=load(tag)
        need(data['anchor']==anchor and data['output']==sha(target),('changed job',name))
        print('Verified completed',name,flush=True)
        return
    if mode=='train':
        need(not configdir(seed,a).exists() and not (RUN/group/'logs'/f'train_{a}_steps.jsonl').exists(),
             ('partial training output, archive the incomplete job separately first',name))
    need(not target.exists(),('partial output needs review',target))
    log=RUN/'process_logs'/(name+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-u',str(HERE/'run515.py'),'worker','--mode',mode,'--seed',str(seed),'--arm',a]
    print('Start',name,'log',log,flush=True)
    t=time.perf_counter()
    with open(log,'ab') as f:
        subprocess.run(cmd,cwd=ROOT,env=clean_env(),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    duration=time.perf_counter()-t
    if mode=='train':
        validate_train(seed,a)
    else:
        old,ref,hist=sc.previous(ROOT)
        if a!='Nold':
            ref=load(LOCK)['seeds'][str(seed)]
        obj=load(target)
        old.validate(obj,a,ref,mode)
        cred=RUN/group/('novel' if mode=='novel' else 'relight')/'credentials'
        c=load(cred/('credentials_'+('' if mode=='novel' else mode+'_')+a+'.json'))
        sc.credential(c,mode,a,obj,load(hist/'plan514.json')['data'])
    write_once(tag,dict(utc=now(),anchor=anchor,output=sha(target),elapsed_s=duration))
    print('Complete',name,round(duration,1),'s',flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['plan','train','freeze','eval','all','worker'])
    ap.add_argument('--mode')
    ap.add_argument('--seed',type=int)
    ap.add_argument('--arm')
    args=ap.parse_args()
    need(os.name=='nt' and ROOT==Path('D:/projPaperNew').resolve(),'local GPU launcher expects D:/projPaperNew')
    if args.phase=='worker':
        return worker(args.mode,args.seed,args.arm)
    start()
    plan=verify_plan()
    if args.phase in ('train','all'):
        for s in SEEDS:
            for a in ['u0']+plan['arm_order'][str(s)]:
                job('train',s,a)
    if args.phase in ('freeze','eval','all'):
        if args.phase=='eval':
            need(LOCK.exists(),'freeze before eval')
        freeze()
    if args.phase in ('eval','all'):
        order=[(s,a) for s in SEEDS for a in plan['arm_order'][str(s)]]
        order.insert(3,(0,'Nold'))
        for mode in MODES:
            for s,a in order:
                job(mode,s,a)
        freeze()
        result=sc.score(ROOT,RUN)
        save(RUN/'scores515.json',result)
        print(result['verdict'])
if __name__=='__main__':
    main()

