"""5.16R: additive protocol. CPU only. No checkpoint is synthesized or renamed."""
import argparse, datetime, hashlib, json, re, subprocess, sys
from pathlib import Path

BASE = '793629e8c1cbb2491743e77f03a47706a26ee1a3'
HN = 'a7aec3bc99cf9ccd953a2d55ce530c51b377ebbb4ce21c358cd87066359c5ad9'
CFG = '9c9741704f739896b4b43621aff0782a1a585fc72b54466f7124bda21ba4840c'
SIZE = 444391395
VENDOR = Path('third_party/nerf-emitter-main')
RESULTS = Path('results/hotdog_transfer_516r')
EXP = 'hotdog-diffuse_bedroom_v2'
CAPTURE = EXP.replace('_bedroom', '_in_bedroom') + '_rotated'
CK = 'nerfstudio_models/step-000002319.ckpt'
ORIG = VENDOR/'outputs/synthetic'/EXP/'sdf-nerfacto/v1'
TARGET = VENDOR/'outputs/synthetic/hotdog_transfer_516r/HR'/EXP/'sdf-nerfacto/v1'
ENV = ('lythwood','ballroom','cathedral_prerotate')
TEX = ('lythwood.exr','ballroom.hdr','env.exr')
SEEDS = (123,2027,3407)
TEST = ['%04d'%v for v in range(9,190,10)] + ['0198']
TRAIN = sorted(set('%04d'%i for i in range(200))-set(TEST))
CALIB = '0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196'.split()
HERE = Path(__file__).resolve().parent
def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()
def iskey(x):
    return isinstance(x,str) and bool(re.fullmatch('[a-f0-9]{64}',x))
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,doc):
    payload=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        need(read(p)==json.loads(payload),('refuse overwrite',p))
        return
    with p.open('x',encoding='utf-8',newline='\n') as f:
        f.write(payload)
def candidate(p):
    p=Path(p)
    size=p.stat().st_size if p.is_file() else None
    digest=sha(p) if size==SIZE else None
    return dict(size=size,sha256=digest,matches_HN=(size==SIZE and digest==HN))
def historical(repo):
    hist=repo/'results/hotdog_train'
    path=hist/'novel256/official.json'
    a=read(path)
    files=[i+'.exr' for i in TEST]
    need(a['files']==files==[r['file'] for r in a['per_frame']], 'historical view order')
    met=('psnr','ssim','lpips')
    novel={k:sum(r[k] for r in a['per_frame'])/20 for k in met}
    need(all(abs(novel[k]-a['mean'][k])<1e-5 for k in met),'novel means')
    need(abs(novel['psnr']-33.12575702667236)<1e-5,'novel anchor')
    xml={}
    hashes={'novel':sha(path)}
    for e,expected in zip(ENV,(31.06360626220703,31.11683464050293,31.266443252563477)):
        path=hist/'relight'/e/'metric.json'
        doc=read(path)
        p=doc['provenance']
        need(p['checkpoint_sha256']==HN and p['run']==EXP and int(p['checkpoint_step'])==2319
             and p['effective_spp']==512 and p['mock_zero_rotation'] and p['eval_use_mask']
             and p['frames']==['%04d.exr'%i for i in range(20)]
             and p['test_data'].replace('\\','/').endswith('/hotdog-diffuse_in_'+e),('historical binding',e))
        xml[e]={k:doc['results'][k] for k in met}
        need(abs(xml[e]['psnr']-expected)<1e-6,e)
        hashes[e]=sha(path)
    return dict(name='HN-archive',checkpoint_sha256=HN,expected_bytes=SIZE,
                original_path=(ORIG/CK).as_posix(),historical_model_replayed=False,
                novel=novel,by_env=xml,relight={k:sum(t[k] for t in xml.values())/3 for k in met},
                source_sha256=hashes,comparison='descriptive only; no paired inference or speed')
def config_path(repo,provided):
    opts=[Path(provided)] if provided else [repo/'results/hotdog_train/config.yml', repo/ORIG/'config.yml']
    for p in opts:
        if not p.is_absolute():
            p=repo/p
        if p.is_file() and sha(p)==CFG:
            return p.resolve()
    raise ValueError('original config hash mismatch; use --config PATH to the unedited YAML')
def data_refs(repo):
    vm=repo/VENDOR
    data=vm/'data/instant-ngp'
    cap=data/CAPTURE
    meta=read(cap/'transforms.json')
    ids=[Path(str(t['file_path']).replace('\\','/')).stem for t in meta['frames']]
    need(ids==['%04d'%i for i in range(200)],'check camera ordering before using TEST split')
    need(len(set(CALIB))==32 and set(CALIB)<=set(TRAIN),'calibration split')
    # No pixel file from TEST or relighting is opened, stat-ed or hashed.
    train={}
    for f in TRAIN:
        image=cap/'images'/(f+'.exr')
        mask=cap/'masks'/(f+'.png')
        need(image.is_file() and mask.is_file(),('training files',f))
        train[f]=[sha(image),sha(mask)]
    xml={}
    for e,tex in zip(ENV,TEX):
        td=data/'relight_evaluate'/('hotdog-diffuse_in_'+e)
        assets=vm/'scenes/emitters'/e
        need(len(read(td/'transforms.json')['frames'])==20,('XML views',e))
        xml[e]=dict(transforms_sha256=sha(td/'transforms.json'),
                    xml_sha256=sha(assets/'scene.xml'),texture_sha256=sha(assets/'textures'/tex))
    need(len({v['transforms_sha256'] for v in xml.values()})==1,'unmatched XML cameras')
    return dict(transforms_sha256=sha(cap/'transforms.json'),relight=xml,training_hashes=train,
                voxel_sha256=sha(vm/'scenes/init_voxels/hotdog-diffuse/sdf-data-.vol'))
def source_refs(repo):
    files=['Head_5_14/score514.py','Head_5_14/audit514.py','Head_5_14/reference513.json',
           'Head_5_15/score515.py','experiments/head_train513.py',
           'third_party/nerf-emitter-main/nerfstudio/engine/trainer.py',
           'third_party/nerf-emitter-main/nerfstudio/scripts/train.py',
           'third_party/nerf-emitter-main/nerfstudio/pipelines/mitsuba_sdf.py']
    original=repo/'Hotdog_5_16'
    for n in ['plan516.py','score516.py','audit516.py','test516.py','RUN_5_16.md']:
        need((original/n).is_file(),('keep original package',n))
    files+=[f.relative_to(repo).as_posix() for f in sorted(original.rglob('*'))
            if f.is_file() and f.suffix.lower() in ('.md','.py','.json') and '__pycache__' not in f.parts]
    out={s:sha(repo/s) for s in files}
    for s in ('revision516.py','native516r.py','RUN_5_16R.md','test516r.py'):
        out['Hotdog_5_16R/'+s]=sha(HERE/s)
    return out
def make_plan(repo,config=None,existing=False):
    current=subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(repo),text=True).strip()
    if current!=BASE:
        need(existing and subprocess.call(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=str(repo))==0,'baseline')
    cfg=config_path(repo,config)
    return dict(protocol='5.16R',baseline=BASE,archive=historical(repo),
        config=str(cfg),config_sha256=CFG,source=source_refs(repo),data=data_refs(repo),
        arms=['SU','J'],aliases={'SU':'HU','J':'HJ','N':'HR'},seeds=list(SEEDS),fit_seed=42,
        train_stems=TRAIN,calib=CALIB,test=TEST,render_seeds=[0,1000],novel_spp=256,
        relight_spp=512,relight_seed=0,envs=list(ENV),n_total=4608,
        native=dict(fresh_runs=1,seed='archived machine.seed',step=2319,pretrain=2000,mi_updates=320,
                    target=TARGET.as_posix(),opt='diffuse-12-relativel1-hqq',load_mask=False),
        primary='HU-HR relight macro PSNR conditional on one fresh HR',
        secondary='HU-HJ shell increment; HU-HR novel quality/speed',
        ci='20 camera clusters, 20000 draws RNG 515, fixed training seeds; novel rotation strata 4x5',
        decision='RUN_5_16R.md and revision516.py, no endpoint selection')
def verified(repo):
    p=repo/RESULTS/'plan516r.json'
    plan=read(p)
    expected=make_plan(repo,plan['config'],existing=True)
    need({k:v for k,v in plan.items() if k!='utc'}==expected and bool(plan.get('utc')),'plan drift')
    return plan,sha(p)

def scoring_modules(repo):
    root=repo/'Head_5_15'
    sys.path.insert(0,str(root))
    import score515 as sc
    need(Path(sc.__file__).resolve()==(root/'score515.py').resolve(),'wrong scorer')
    old,_,_=sc.previous(repo)
    need(old.TEST==TEST and tuple(sc.SEEDS)==SEEDS and sc.MODES[1:]==ENV,'scorer axes changed')
    return sc,old
def validate_gs(run,ph,sc):
    light=read(run/'lights516.json')
    need(light['plan_sha256']==ph and light['fit_seed']==42,'light provenance')
    need(light['n_shell']+light['n_local']==4608 and min(light['n_shell'],light['n_local'])>0,'geometry')
    ids=[light[k] for k in ('J','SU','direction','geometry','near_tensor')]
    need(all(map(iskey,ids)) and len(set(ids))==5 and sc.DKEY not in ids,'need Hotdog light locks')
    gs=read(run/'endpoints516.json')
    need(gs['plan_sha256']==ph and gs['lights_sha256']==sha(run/'lights516.json'),'endpoint provenance')
    need(set(gs['seeds'])==set(map(str,SEEDS)),'training seeds')
    seen={HN}
    for s in SEEDS:
        d=gs['seeds'][str(s)]
        need(d['paired_steps_verified'] is True and d['schedule_sha256']==sc.schedule_hash(s),'paired steps')
        need(d['updates']=={'J':320,'SU':320} and set(d['locks'])=={'J','SU'},'GS arm updates')
        need(iskey(d['u0']) and d['u0'] not in seen,'reused u0')
        seen.add(d['u0'])
        for a in ('J','SU'):
            r=d['locks'][a]
            need(r['light']==light[a] and r['direction']==light['direction'],'emitter binding')
            need(iskey(r['config']) and iskey(r['checkpoint']) and r['checkpoint'] not in seen,'GS endpoint')
            seen.add(r['checkpoint'])
    return gs,seen
def validate_hr(repo,run,ph,seen):
    doc=read(run/'hr516r.json')
    start=read(repo/TARGET/'started516r.json')
    need(start['plan_sha256']==ph and start['source']==CFG and start['seed']==doc['machine_seed']
         and start['config']==doc['locks']['N']['config'],'HR pre-launch binding')
    need(doc['name']=='HR' and doc['plan_sha256']==ph and doc['original_config']==CFG,'HR provenance')
    need(doc['pretrain']==2000 and doc['mi_updates']==320 and doc['step']==2319
         and doc['native_field_changed'] is True and doc['fresh'] is True,'HR training evidence')
    need(list(doc['locks'])==['N'],'HR must use the native N route')
    row=doc['locks']['N']
    need(row['checkpoint'] not in seen and row['light'] is None and row['direction'] is None,'HR identity')
    need(row['checkpoint']==sha(repo/TARGET/CK) and row['config']==sha(repo/TARGET/'config.yml'),'HR files')
    return doc
def exports(root,a,ref,sc,old,data,checks,files,run):
    for k in sc.MODES:
        nov=k=='novel'
        folder=root/('novel' if nov else 'relight')/'credentials'
        cp=folder/('credentials_'+('' if nov else k+'_')+a+'.json')
        ep=root/'export'/k/(a+'.json')
        for p in [cp,ep]:
            files[p.relative_to(run).as_posix()]=sha(p)
        ds=read(cp)['eval_dataset']
        name=CAPTURE if nov else 'hotdog-diffuse_in_'+k
        need(ds['data_root'].replace('\\','/').rstrip('/').endswith('/'+name),('wrong dataset',name))
        need(ds['width']==ds['height']==512 and ds['cached_train_len']==0,'image protocol')
        rows=read(ep)['rows']
        need(len(rows)==(40 if nov else 20),'row count')
        if nov:
            need(all(iskey(r['gt_exr_sha256']) and iskey(r['gt_mask_sha256']) for r in rows),'novel GT')
        else:
            sig=tuple((r['frame'],r['gt_exr_sha256'],r['gt_mask_sha256']) for r in
                      old.ordered(rows,[(f,0) for f in sc.REL]))
            need(all(iskey(i) and iskey(j) for _,i,j in sig) and checks.setdefault('XML_'+k,sig)==sig,
                 ('XML GT mismatch',k))
    # One verified Hotdog transform hash for all XML environments. No repository edit.
    prev=sc.TRANSFORM
    try:
        sc.TRANSFORM=data['relight'][ENV[0]]['transforms_sha256']
        return sc.collect(root,a,ref,old,data,checks)
    finally:
        sc.TRANSFORM=prev
def delta_archive(system,arc):
    out={}
    for k in ('novel','relight'):
        out[k]={m:system[k][m]-v for m,v in arc[k].items()}
    out['by_env']={e:{m:system['by_env'][e][m]-v for m,v in arc['by_env'][e].items()} for e in ENV}
    return out
def report(sc,sets,hr,arc):
    per,systems,speeds={},{},[]
    for i,s in enumerate(SEEDS):
        u,j=sets['SU'][i],sets['J'][i]
        systems[str(s)+'_HU']=sc.absolute(u)
        systems[str(s)+'_HJ']=sc.absolute(j)
        per[str(s)]={'HU-HJ':sc.contrast(u,j)}
        if hr is not None:
            per[str(s)].update({'HU-HR':sc.contrast(u,hr),'HJ-HR':sc.contrast(j,hr)})
            speeds.append(float(hr['hot'].mean()/u['hot'].mean()))
    u,j=sc.average(sets['SU']),sc.average(sets['J'])
    systems['HU']=sc.absolute(u)
    systems['HJ']=sc.absolute(j)
    pooled={'HU-HJ':sc.contrast(u,j)}
    if hr is not None:
        systems['HR']=sc.absolute(hr)
        pooled.update({'HU-HR':sc.contrast(u,hr),'HJ-HR':sc.contrast(j,hr)})
    def stable(pair,task):
        v=pooled[pair][task]['psnr']
        return bool(all(d[pair][task]['psnr']['mean']>0 for d in per.values())
                    and v['ci'][0]>0 and (task=='novel' or all(d['mean']>0 for d in v['by_env'].values())))
    verdict={'shell_increment':stable('HU-HJ','relight'),'historic_replay':False,
             'primary_HU_HR':None,'novel_PSNR':None,'novel_quality_and_speed':None}
    if hr is not None:
        b=pooled['HU-HR']
        nn=stable('HU-HR','novel')
        guards=all(b['novel'][k]['mean']*d>0 for k,d in zip(sc.MET[1:],(1,-1,-1)))
        verdict.update(primary_HU_HR=stable('HU-HR','relight'),novel_PSNR=nn,novel_auxiliary=guards,
                       novel_faster_all=min(speeds)>1,novel_quality_and_speed=nn and guards and min(speeds)>1,
                       XML_all_metrics=all(t['mean']*d>0 for k,d in zip(sc.MET,(1,1,-1,-1))
                                           for t in b['relight'][k]['by_env'].values()))
    diffs={a:delta_archive(z,arc) for a,z in systems.items()}
    verdict['HU_above_archive_XML_descriptive']=bool(
       all(diffs[str(s)+'_HU']['relight']['psnr']>0 for s in SEEDS)
       and all(x['psnr']>0 for x in diffs['HU']['by_env'].values()))
    return dict(systems=systems,by_seed=per,pooled=pooled,hot_HR_over_HU=speeds or None,
                archive=arc,minus_archive_descriptive=diffs,verdict=verdict,
                records=600 if hr is None else 700,credentials=24 if hr is None else 28,
                scope='Fixed GS assets, three GS seeds, at most one new native run. No HN replay. Camera CI only.')
def score(repo,plan,ph,full):
    run=repo/RESULTS
    sc,old=scoring_modules(repo)
    locks,seen=validate_gs(run,ph,sc)
    checks,files={},{}
    def get(root,a,ref):
        return exports(root,a,ref,sc,old,plan['data'],checks,files,run)
    sets={a:[get(run/('s'+str(s)),a,locks['seeds'][str(s)]) for s in SEEDS] for a in ('SU','J')}
    hr=get(run/'HR','N',validate_hr(repo,run,ph,seen)) if full else None
    out=report(sc,sets,hr,plan['archive'])
    need(len(files)==out['credentials']*2,'evidence count')
    out.update(plan_sha256=ph,endpoints_sha256=sha(run/'endpoints516.json'),
               hr_sha256=sha(run/'hr516r.json') if full else None,files=files)
    return out
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cmd',choices=['audit','candidate','plan','verify','check-gs','score-gs','score-full'])
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--config',type=Path)
    ap.add_argument('--file',type=Path)
    args=ap.parse_args()
    repo=args.repo.resolve()
    run=repo/RESULTS
    p=run/'plan516r.json'
    if args.cmd=='audit':
        print(json.dumps(historical(repo),indent=2))
        return
    if args.cmd=='candidate':
        v=candidate(args.file or repo/ORIG/CK)
        print(json.dumps(v))
        if not v['matches_HN']:
            raise SystemExit(2)
        return
    if args.cmd=='plan' and not p.exists():
        need(not (repo/'results/hotdog_transfer_516/plan516.json').exists(),'original plan exists: review first')
        need(not (repo/TARGET).exists(),'HR directory exists before lock')
        need(not any((run/s).exists() for s in ['lights516.json','endpoints516.json','hr516r.json','HR','s123','s2027','s3407']),'outputs before lock')
        scoring_modules(repo)
        doc=make_plan(repo,args.config)
        doc['utc']=now()
        save(p,doc)
    plan,ph=verified(repo)
    print('Verified',p,ph)
    if args.cmd=='check-gs':
        validate_gs(run,ph,scoring_modules(repo)[0])
        print('GS lock metadata OK. Also verify physical files against these digests before evaluation.')
    if args.cmd.startswith('score-'):
        out=score(repo,plan,ph,args.cmd=='score-full')
        dest=run/('scores516r_'+args.cmd.split('-')[1]+'.json')
        save(dest,out)
        print(dest,sha(dest),out['verdict'])
if __name__=='__main__':
    main()
