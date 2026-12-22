"""Hotdog 5.18. Invoke from D:/projPaperNew. No changes to the old scripts on disk."""
from pathlib import Path
import sys, os, json, argparse, shutil, subprocess, time, datetime
import numpy as np
from audit518 import BASE, ROOT, ENV, SEEDS, ARMS, TRAIN, audit, read, save, need, digest, sha
from mask518 import Hook, probe_result
OLD=Path('results/hotdog_transfer_516r')
OUT=Path('results/hotdog_mask_518')
PR=('pilot0','pilotRepeat','pilotM')
SRC='experiments/hotdog_'
PLAN='plan518.json'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def one(code,a,b):
    need(code.count(a)==1,('adapter drift',a))
    return code.replace(a,b)
def adapt(repo,action):
    f=repo/(SRC+action+'516r.py')
    src=f.read_text(encoding='utf-8-sig')
    if action=='train':
        src=one(src,'u0_ckpt_dir = out_root /','u0_ckpt_dir = shared518 /')
        src=one(src,'    dm.next_train_mitsuba = next_train_mitsuba',
            '    dm.next_train_mitsuba = next_train_mitsuba\n    if args.mode=="arm": hook518.start(trainer.pipeline)')
        src=one(src,'        return orig_next(step, pose_optimizer) if False else (sensor, batch)',
            '        return sensor, hook518.attach(batch,sched_state["meta"][-1])')
        src=one(src,'        res = orig_ti(step)',
            '        res = orig_ti(step)\n        if args.mode=="arm": hook518.step(step,res[1])')
        src=one(src,'    trainer.train_iteration = ti_wrapper',
            '    def once518(step):\n        ti_wrapper(step)\n        raise StopTrain("pilot518")\n'
            '    trainer.train_iteration = once518 if pilot518 else ti_wrapper')
        # A pilot always stops after one MI iteration. Never call that a full schedule.
        src=one(src,'    # ---- verify recorded camera schedule for MI range ----',
            '    if pilot518:\n        if exit_code or stop_reason!="pilot518" or hook518.count!=1: raise RuntimeError(stop_reason)\n        return')
    if action=='freeze':
        src=one(src,'u0_dir = C.GS_ROOT /','u0_dir = shared518 /')
        src=one(src,'u0_logs = C.R /','u0_logs = sharedlogs518 /')
        src=one(src,'for arm in ("J", "SU"):','for arm in ("SU",):')
        src=one(src,'"updates": {"J": 320, "SU": 320}','"updates": {"SU": 320}')
        src=one(src," J {d['locks']['J']['checkpoint'][:12]} "," ")
        src=one(src,'"script": str(SELF),','"script": str(SELF), "adapter":adapter518, "plan518":ph518,')
    compile(src,str(f),'exec')
    return f,src
def sources(repo):
    paths=[SRC+t+'516r.py' for t in ('train','eval','relight','freeze','guard','common')]
    paths+=['experiments/head_train513.py','Head_5_15/score515.py','Head_5_14/score514.py',
            'Hotdog_5_16R/revision516.py','third_party/nerf-emitter-main/nerfstudio/pipelines/mitsuba_sdf.py',
            'third_party/nerf-emitter-main/differentiable-sdf-rendering/python/opt_configs.py',
            'third_party/nerf-emitter-main/differentiable-sdf-rendering/python/losses.py']
    refs={k:sha(repo/k) for k in paths}
    adapters={a:digest(adapt(repo,a)[1].encode()) for a in ('train','freeze','eval','relight')}
    return dict(original=refs,in_memory=adapters,
                package={p.name:sha(p) for p in ROOT.iterdir() if p.suffix in ('.py','.md','.json')})
def oldmeta(repo):
    p=repo/OLD
    plan=read(p/'plan516r.json','3d751c73b2dfaca93dc38c0f92b45a50b8b2c7869e1e4acb1b674b2b581db104')
    lights=read(p/'lights516.json','5fd341c2aba89d9839b1b7f7266a194794f2d87dcc7644ae41855a042f2583c9')
    need(tuple(sorted(plan['data']['training_hashes']))==TRAIN,'split')
    need(lights['plan_sha256']==sha(p/'plan516r.json'),'original plan bytes')
    need(sha(p/'lights/HU.pt')==lights['SU'] and sha(p/'lights/J.npz')==lights['direction_file_sha256'],'light drift')
    return plan,lights
def make_plan(repo,work):
    import hotdog_common516r as C
    need(C.ROOT.resolve()==repo,'use original Windows workspace')
    git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
    need(git('rev-parse','HEAD')==BASE,'wrong baseline')
    need(not git('diff','--name-only','HEAD','--','experiments','third_party','Hotdog_5_16R',
                 'results/hotdog_attribution_517',OLD.as_posix()),'modified inputs')
    need(not work.exists() or not any(work.iterdir()),'use a new empty work directory')
    work.mkdir(parents=True,exist_ok=True)
    need(repo not in work.parents and work!=repo,'put heavy outputs outside checkout')
    old,light=oldmeta(repo)
    need(C.plan_and_sha()[0]==old,'original source or data drift')
    chk=audit(repo)
    free=shutil.disk_usage(work).free/2**30
    need(free>=14,('provision 14 GiB scratch or change --work before lock',free))
    r=repo/OUT
    need(not r.exists() or not any(r.iterdir()),'output exists')
    import score515 as sc
    plan=dict(stage='5.18',utc=now(),commit=BASE,repo=str(repo),work=str(work),free_gib=free,
        old_plan=sha(repo/OLD/'plan516r.json'),old_lights=sha(repo/OLD/'lights516.json'),
        evidence517=chk['validated'],code=sources(repo),seeds=SEEDS,arms=ARMS,
        schedules={str(s):sc.schedule_hash(s) for s in SEEDS},
        intervention='HUM only: training PNG first channel >127, area, 10 * native multiscale_l1, MI 2000..2319',
        common='independent u0 per seed, shared within pair, fixed HU.pt + J.npz, 320 MI x 6',
        primary='HUM-HU0 XML macro PSNR, 20 paired cameras, RNG515 20k, >=0.20 and CI_low>0 and all seed/env means positive',
        guards='XML MAE, LPIPS nonincreasing, novel PSNR >= -0.10, hot HUM/HU0 <=1.10',
        diagnostic='IoU and coverage MAE on final 10 training batches, first-step gradients, one historical HR',
        records=600,credentials=24,held_out=False)
    save(r/PLAN,plan)
    copy_same(r/PLAN,work/PLAN)
    print('LOCK',sha(r/PLAN),work)
def load(repo):
    p=read(repo/OUT/PLAN)
    need(str(repo)==p['repo'] and p['commit']==BASE and p['code']==sources(repo),'plan or code drift')
    need(sha(Path(p['work'])/PLAN)==sha(repo/OUT/PLAN),'plan drift')
    old,_=oldmeta(repo)
    return p,Path(p['work']),old
def paths(work,label,s):
    return work/'evidence'/label,work/'models'/label/f's{s}'
def pilot_report(work,seed):
    roots=[paths(work,l,seed)[0]/'logs'/f's{seed}_SU' for l in PR]
    q=probe_result(roots)
    rows=[read(r/'loss518.jsonl') for r in roots]
    starts=[read(r/'train_SU_start.json') for r in roots]
    for k in ('params_sha256_start','u0_source_checkpoint_sha256','voxel_sha256','opt_keys','lr','t','train_files'):
        need(starts[0][k]==starts[1][k]==starts[2][k],('pilot start',k))
    ids=lambda row:[(t['stem'],t['index'],t['mask_digest']) for t in row['slot']]
    need(ids(rows[0])==ids(rows[1])==ids(rows[2]),'pilot images')
    need(rows[0]['mask_loss']==rows[1]['mask_loss']==0<rows[2]['mask_loss'],'pilot loss')
    need(all(np.mean([t['iou'] for t in row['slot']])>0 for row in rows),'empty shape')
    q['losses']=rows
    q['rgb_check']=[grad_report_images(roots,k) for k in ('obs','pred','mask')]
    q['pass']=q['pass'] and all(x['passed'] for x in q['rgb_check'])
    return q
def grad_report_images(roots,k):
    sets=[{p.name:p for p in (r/'diag/step0').glob('cam*_'+k+'.npy')} for r in roots]
    need(len(sets[0])==6 and sets[0].keys()==sets[1].keys()==sets[2].keys(),k)
    v=[np.concatenate([np.load(t[n],allow_pickle=False).astype(float).ravel() for n in sorted(t)]) for t in sets]
    rel=lambda x: float(np.abs(x-v[0]).sum()/max(1e-18,np.abs(v[0]).sum()))
    return dict(type=k,repeat=rel(v[1]),mask=rel(v[2]),
                passed=bool(rel(v[2])<=max(1e-6,5*rel(v[1])) if k!='obs' else rel(v[2])==rel(v[1])==0))
def copy_same(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists(): shutil.copy2(src,dst)
    need(sha(src)==sha(dst),('copy',dst))
def job(repo,action,label,seed,env):
    plan,work,old=load(repo)
    import hotdog_common516r as C
    import hotdog_guard516r as guard
    pilot=label in PR
    need(seed in SEEDS and label in ARMS+PR,'job axes')
    need(not pilot or (action=='train' and seed==SEEDS[0]),'invalid pilot')
    if action!='pretrain' and not pilot:
        need(read(work/'probe518.json')['pass'] is True,'pilot failed')
    r,out=paths(work,label,seed)
    common,shared=paths(work,ARMS[0],seed)
    C.SEEDS=SEEDS
    C.WORK=work/'scratch'/label
    C.GS_ROOT=out.parent
    C.R=r
    # LIGHT_DIR and GEOM_DIR stay on frozen historical assets.
    for name in ['plan516r.json','lights516.json']: copy_same(repo/OLD/name,r/name)
    log=r/'logs'/f's{seed}_SU'
    hook=Hook('HUM' if label in ('HUM','pilotM') else 'HU0',log,C.DATA,old['data']['training_hashes'],pilot)
    code='train' if action=='pretrain' else action
    f,src=adapt(repo,code)
    if action=='pretrain':
        need(label=='HU0','shared pretraining only')
        args=['pretrain','--seed',str(seed),'--out-root',str(out)]
    elif action=='train':
        args=['arm','--seed',str(seed),'--out-root',str(out),'--arm','SU']
    elif action=='freeze':
        args=[]
    else:
        link=read(work/'frozen518.json')
        need(link['plan']==sha(repo/OUT/PLAN),'plan mismatch')
        for arm in ARMS:
            need(link['endpoints'][arm]==sha(work/'evidence'/arm/'endpoints516.json'),'endpoint drift')
        args=['--root',str(r/f's{seed}'),'--arm','SU']
        if action=='relight':
            need(env in ENV,env)
            args+=['--env',env]
        else: need(action=='eval','task')
    if code=='train':
        need(not (out/('u0' if action=='pretrain' else 'SU')).exists(), 'isolate previous partial model directory')
        need(not (r/'logs'/f's{seed}_{"u0" if action=="pretrain" else "SU"}').exists(),'isolate prior logs')
    sys.argv=[str(f)]+args
    ctx=dict(__name__='__main__',__file__=str(f),hook518=hook,pilot518=pilot,
        shared518=shared.parent if action=='freeze' else shared,sharedlogs518=common,
        adapter518=digest(src.encode()),ph518=sha(repo/OUT/PLAN))
    exec(compile(src,str(f),'exec'),ctx)
    if code=='train':
        g=guard.summary()
        need(g['blocked']==[] and g['mode']=='train' and g['installed'],'guard')
        if action=='train': need(hook.count==(1 if pilot else 320),'MI count')
        save(r/'logs'/f's{seed}_{"u0" if action=="pretrain" else "SU"}'/'guard518.json',g)


def readlines(p): return [json.loads(t) for t in p.read_text(encoding='utf8').splitlines() if t.strip()]
def check_training(work,plan):
    ep={a:read(work/'evidence'/a/'endpoints516.json') for a in ARMS}
    proof={}
    ids=set()
    for s in SEEDS:
        starts=set()
        series=[]
        state=[]
        for a in ARMS:
            r,out=paths(work,a,s)
            d=ep[a]['seeds'][str(s)]
            l=d['locks']['SU']
            light=read(r/'lights516.json',plan['old_lights'])
            need(l['light']==light['SU'] and l['direction']==light['direction'],'light changed')
            starts.add((d['u0'],d['u0_sidecar_sha256'],d['u0_config_sha256']))
            need(d['schedule_sha256']==plan['schedules'][str(s)] and d['paired_steps_verified'] and
                 d['updates']=={'SU':320} and l['checkpoint'] not in ids,'training evidence')
            ids.add(l['checkpoint'])
            p=r/'logs'/f's{s}_SU'
            init=read(p/'train_SU_start.json')
            params=init['params_sha256_start']
            need(any('reflectance' in k for k in params) and any('sdf.data' in k for k in params),'starting tensors')
            need(init['sidecar_restored']['sha256']==d['u0_sidecar_sha256'],'state restore')
            state.append({k:init[k] for k in ('params_sha256_start','voxel_sha256','opt_keys','lr','t','train_files')})
            guard=read(p/'guard518.json')
            need(not guard['blocked'] and guard['installed'] and guard['mode']=='train','train guard')
            loss=readlines(p/'loss518.jsonl')
            logs=readlines(p/'steps.jsonl')
            logs=[z for z in logs if z['step']>=2000]
            need(len(loss)==len(logs)==320,'step count')
            pairs=[]
            for i,(x,y) in enumerate(zip(loss,logs)):
                need(x['step']==y['step']==i+2000 and len(x['slot'])==len(y['images'])==6,'batch')
                need((x['mask_loss']>0 if a=='HUM' else x['mask_loss']==0) and
                     x['loss_fn']=='multiscale_l1','wrong loss')
                for t,z in zip(x['slot'],y['images']):
                    need(t['mask_attached']==(a=='HUM') and t['index']==z['image_idx'] and
                         t['stem']==z['stem'] and t['stem'] in TRAIN,'training data')
                    pairs.append([z[k] for k in ('image_idx','stem','sensor_film_size','render_seed_base','spp','spp_per_batch')])
            series.append(pairs)
            tail=[t for row in loss[-10:] for t in row['slot']]
            proof[f'{a}_{s}']=dict(loss_sha=sha(p/'loss518.jsonl'),paired_slots=digest(json.dumps(pairs).encode()),
                    iou60=float(np.mean([t['iou'] for t in tail])),alpha_mae60=float(np.mean([t['mask_mae'] for t in tail])),
                    mi_seconds=sum(z['wall_s'] for z in logs),mi_peak_mib=max(z['gpu_peak_mib'] for z in logs))
        need(len(starts)==1 and series[0]==series[1],'different starts or rays')
        need(state[0]==state[1],'initial SDF, albedo, learning rates or train files differ')
        u=next(iter(starts))[0]
        need(u not in ids,'reused u0')
        ids.add(u)
    return proof
def orchestrate(repo,phase):
    plan,work,old=load(repo)
    ph=sha(repo/OUT/PLAN)
    records=work/'jobs'
    records.mkdir(exist_ok=True)
    def go(action,a,s,e=''):
        key='_'.join([action,a,str(s),e]).strip('_')
        mark=records/(key+'.json')
        if mark.exists():
            need(read(mark)['plan']==ph,'stale job')
            return
        need(shutil.disk_usage(work).free>2*2**30,'low free space, preserve evidence and expand volume')
        log=records/(key+'.log')
        need(not log.exists(),f'incomplete job {key}, isolate its partial outputs first')
        cmd=[sys.executable,'-u',str(ROOT/'run518.py'),'job','--repo',str(repo),'--action',action,'--label',a,'--seed',str(s)]
        if e: cmd+=['--env',e]
        print('RUN',key,log,flush=True)
        start=time.monotonic()
        tmp=work/'tmp'
        tmp.mkdir(exist_ok=True)
        with log.open('xb') as f:
            status=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=repo,
                         env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp))).returncode
        need(status==0,(key,status,str(log)))
        save(mark,dict(plan=ph,cmd=cmd,wall_s=time.monotonic()-start,utc=now(),log_sha=sha(log)))
    go('pretrain','HU0',SEEDS[0])
    for p in PR: go('train',p,SEEDS[0])
    q=pilot_report(work,SEEDS[0])
    save(work/'probe518.json',q)
    save(repo/OUT/'probe518.json',q)
    print('PROBE',q['sdf'],q['rho'],q['pass'])
    need(q['pass'],'pilot validation failed; inspect evidence and stop before formal training')
    if phase=='pilot':return
    for i,s in enumerate(SEEDS):
        go('pretrain','HU0',s)
        for a in (ARMS if i%2==0 else ARMS[::-1]): go('train',a,s)
    for a in ARMS: go('freeze',a,SEEDS[0])
    proof=check_training(work,plan)
    frozen=dict(plan=ph,proof=proof,probe=sha(work/'probe518.json'),
            endpoints={a:sha(work/'evidence'/a/'endpoints516.json') for a in ARMS})
    save(work/'frozen518.json',frozen)
    save(repo/OUT/'frozen518.json',frozen)
    if phase=='train':return
    for i,s in enumerate(SEEDS):
        for j,e in enumerate(('',*ENV)):
            for a in (ARMS if (i+j)%2==0 else ARMS[::-1]): go('relight' if e else 'eval',a,s,e)
    from score518 import score
    result=score(repo,work,old,frozen)
    save(repo/OUT/'scores518.json',result)
    selected={}
    for folder in (work/'jobs',work/'evidence'):
        for f in sorted(folder.rglob('*')):
            if f.is_file() and f.suffix=='.json' and (folder==records or
                 any(k in ('export','credentials') for k in f.relative_to(folder).parts) or
                 f.name in ('endpoints516.json','guard518.json','schedule_check.json','checkpoints.json',
                            'train_SU_start.json','train_SU_light_witness.json','u0_witness.json')):
                rel=f.relative_to(work)
                copy_same(f,repo/OUT/rel)
                selected[rel.as_posix()]=sha(f)
    save(repo/OUT/'manifest518.json',dict(plan=ph,evidence=selected,work=str(work),
        scores=sha(repo/OUT/'scores518.json'),probe=frozen['probe'],freeze=sha(work/'frozen518.json')))
    print('RESULT',result['verdict'])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['plan','pilot','train','all','job'])
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--work',type=Path,default=Path('E:/projPaperNew_518'))
    p.add_argument('--action',choices=['pretrain','train','freeze','eval','relight'])
    p.add_argument('--label',choices=ARMS+PR)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--env',choices=ENV)
    a=p.parse_args()
    repo=a.repo.resolve()
    sys.path.insert(0,str(repo/'experiments'))
    if a.phase=='plan':make_plan(repo,a.work.resolve())
    elif a.phase=='job': job(repo,a.action,a.label,a.seed,a.env)
    else: orchestrate(repo,a.phase)
if __name__=='__main__':main()

