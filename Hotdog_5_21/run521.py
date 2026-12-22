"""Windows orchestrator. Uses the old GS endpoints read-only; does not train."""
from pathlib import Path
import argparse,sys,subprocess,datetime,time,os,shutil
import numpy as np
from audit521 import BASE,PRE,OLD,PH,OUT,LL,EPL,TOKEN,FRAMES,SEEDS,TRAIN,need,read,sha,save,audit,digest
from score521 import score,GEO
from native521 import paths,make_maps,worker
HERE=Path(__file__).resolve().parent
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def head(repo):return subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
def sources(repo):
    package={}
    for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,n=line.split('  ')
        need(Path(n).name==n and sha(HERE/n)==h,('package',n))
        package[n]=h
    need(set(package)=={x.name for x in HERE.iterdir() if x.suffix in ['.md','.json','.py']},'package entries')
    files=read(repo/PRE/'plan520.json',PH)['code']['files']
    files={k:v for k,v in files.items() if k.startswith(('third_party/','gs_env/','Hotdog_5_19/'))
           or k in ['experiments/hotdog_common516r.py','experiments/hotdog_guard516r.py']}
    files.update({'Hotdog_5_17/surface517.py':'d5ffa0feef6ce14e74f79887b81c97d5e08ac217d142310092a5a519abd25273',
                  'Hotdog_5_17/audit517.py':'054b43601dfe2eddc01a919d01e07e6eb8dcde72ce5d88d906ad593f6deb40b2',
                  'experiments/hotdog_light516r.py':'8b3cedf0466565b14a16aebe64569fe079db078864ae1d4a1684d09a6f8ec5f3'})
    src={}
    for k,h in files.items():
        b=(repo/k).read_bytes();lf=b.replace(b'\r\n',b'\n')
        need(h in (digest(b),digest(lf),digest(lf.replace(b'\n',b'\r\n'))),('source',k))
        src[k]=digest(b)
    return dict(source=src,package=package)
def inputs(repo):
    import torch
    l=read(repo/OLD/'lights516.json',LL)
    q=read(repo/OLD/'plan516r.json','3d751c73b2dfaca93dc38c0f92b45a50b8b2c7869e1e4acb1b674b2b581db104')
    r=repo/OLD
    data=repo/'third_party/nerf-emitter-main/data/instant-ngp/hotdog-diffuse_in_bedroom_v2_rotated'
    tr=read(data/'transforms.json',q['data']['transforms_sha256'])
    rotations={Path(f['file_path'].replace('\\','/')).stem:float(f['rotation']) for f in tr['frames'] if
               Path(f['file_path'].replace('\\','/')).stem in FRAMES}
    need(rotations=={f:90*(int(f)//50) for f in FRAMES},'camera strata')
    for f in TRAIN:
        need([sha(data/'images'/(f+'.exr')),sha(data/'masks'/(f+'.png'))]==q['data']['training_hashes'][f],('data',f))
    h={f'{s}_{g}':paths(repo,s,g)[2] for s in SEEDS for g in GEO}
    z={'lights/A0.pt':l['J'],'lights/HU.pt':l['SU'],'lights/J.npz':l['direction_file_sha256'],
       'geometry/geometry_meta.json':l['geometry_meta_sha256'],'geometry/geometry.pt':read(repo/PRE/'plan520.json',PH)['inputs']['geometry']}
    for f,v in z.items():need(sha(r/f)==v,('asset',f))
    a,b=[torch.load(str(r/'lights'/f),map_location='cpu',weights_only=False) for f in ('A0.pt','HU.pt')]
    for k in ['centers','scales','quats','opacities']:need(torch.equal(a[k],b[k]),k)
    ns=l['n_shell']
    x,y=a['sh'],b['sh']
    need(x.shape==y.shape and torch.equal(x[ns:],y[ns:]) and torch.equal(x[:ns,1:],y[:ns,1:]),'non-shell/DC edits')
    changed=int((x[:ns,0]!=y[:ns,0]).any(dim=1).sum().item())
    need(changed>0,'identical lights')
    return dict(sha=z,hosts=h,rotations=rotations,n_changed=changed,training_hashes_checked=180)
def plan(repo,work):
    d=repo/OUT
    need(head(repo)==BASE and repo==Path('D:/projPaperNew').resolve(),'Windows baseline')
    need(work!=repo and repo not in work.parents and (not work.exists() or not any(work.iterdir())),'fresh external directory')
    need(not d.exists() or not any(d.iterdir()),'fresh results')
    code=sources(repo)
    checked=audit(repo)
    controls=inputs(repo)
    work.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(work).free/2**30
    need(free>3,('reserve 3 GiB',free))
    save(d/'audit521.json',checked)
    p=dict(utc=now(),base=BASE,repo=str(repo),work=str(work),code=code,controls=controls,free_gib=free,
        audit=sha(d/'audit521.json'),seeds=list(SEEDS),frames=FRAMES,draws=2,spp=256,
        design='2 geometries x 2 shell lights x 3 materials x 3 paired seeds x 16 training cameras x 2 renders',
        scope='Conditional frozen-endpoint mechanism diagnostic only. No tuning, training, XML or test pixels.',
        thresholds='score521.py and RUN_5_21.md locked by SHA256SUMS')
    save(d/'plan521.json',p);save(work/'plan521.json',p)
    print('Locked',sha(d/'plan521.json'),FRAMES,'changed rows',controls['n_changed'])
def locked(repo,offline=False):
    d=repo/OUT
    p=read(d/'plan521.json');work=Path(p['work']);ph=sha(d/'plan521.json')
    need(ph==sha(work/'plan521.json') and p['repo']==str(repo) and p['base']==BASE and p['frames']==FRAMES,'plan')
    need(p['code']==sources(repo) and p['audit']==sha(d/'audit521.json'),'code/audit')
    if not offline:need(head(repo)==BASE,'baseline drift')
    return p,work,ph
def validate(repo,work,ph,lane,s,g,l):
    key=f'{s}_{g}_{l}'
    r=read(repo/OUT/lane/(key+'.json'))
    frames=FRAMES[::4] if lane=='pilot' else FRAMES
    d=work/lane/key;z=read(repo/OLD/'lights516.json',LL)
    m=read(repo/OUT/'maps'/f'{s}_{g}.json')
    need((r['plan'],r['seed'],r['geometry'],r['lamp'])==(ph,s,g,l),'job drift')
    need(r['direction']==z['direction'] and r['light_sha']==z['J' if l=='J' else 'SU'] and
         r['host_sha']==m['receiver'] and r['sdf']==m['sdf'] and r['original']==m['albedo'],'source')
    need(r['restored'] and max(r['roundtrip'])<=1e-5 and r['guard']['mode']=='train' and
         not r['guard']['blocked'] and r['neural_calls']==0 and r['gs_calls']>0,'job guards')
    need(list(r['frames'])==frames and r['n_renders']==6*len(frames) and r['token']==TOKEN and
         r['proposal_sha']==sha(work/lane/f'{s}_{g}_G.npz'),'paired proposal')
    for f,a in r['frames'].items():need(sha(d/(f+'.npz'))==a['hash'],'pixel data')
    return r
def run(repo,phase):
    p,work,ph=locked(repo);d=repo/OUT
    need(inputs(repo)==p['controls'] and audit(repo)==read(d/'audit521.json'),'source drift')
    def task(mode,s,g='J',l='U'):
        path=work/f'{mode}_{s}_{g}_{l}.log'
        status=d/'process'/f'{mode}_{s}_{g}_{l}.json'
        if status.exists():
            u=read(status)
            need(u['log']==sha(path) and u['plan']==ph and u['exit_code']==0,'old process')
            return
        need(shutil.disk_usage(work).free>2**30 and not path.exists(),('disk or prior attempt',path))
        tmp=work/'temp';tmp.mkdir(exist_ok=True)
        cmd=[sys.executable,'-u',str(HERE/'run521.py'),mode,'--repo',str(repo),'--seed',str(s),'--geo',g,'--lamp',l]
        t=time.monotonic();print(now(),path,flush=True)
        env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with path.open('xb') as log:
            rc=subprocess.run(cmd,env=env,cwd=repo,stdout=log,stderr=subprocess.STDOUT).returncode
        rec=dict(utc=now(),wall_s=time.monotonic()-t,log=sha(path),exit_code=rc,plan=ph)
        save(status,rec);need(rc==0,('inspect',path,rc))
    def maps(s):
        task('maps',s)
        for g in GEO:
            key=f'{s}_{g}'
            m=read(d/'maps'/(key+'.json'))
            need(m['plan']==ph and all(sha(work/'maps'/key/(k+'.npy'))==v for k,v in m['hashes'].items()),'maps')
    def pair(lane,s,g):
        rr=[]
        for l in 'UJ':
            task(lane,s,g,l)
            rr.append(validate(repo,work,ph,lane,s,g,l))
        a,b=rr
        for k in ('installed','direction','proposal_sha','map_sha','sdf','original','host_sha'):need(a[k]==b[k],k)
        need(a['shell_sha']!=b['shell_sha'],'identical live shell')
        for f in a['frames']:need(a['frames'][f]['pair']==b['frames'][f]['pair'],'camera or GT mismatch')
        return rr
    maps(SEEDS[0])
    a,b=pair('pilot',SEEDS[0],'U')
    # No GT quality selection. Require material and light to change live renders and projection to be usable.
    cov=[];diff=[];dm=[];look=[]
    for f in FRAMES[::4]:
        x=[]
        for l,r in [('U',a),('J',b)]:
            info=r['frames'][f];cov.append(info['coverage']);look.append(info['lookup'])
            with np.load(work/'pilot'/f'{SEEDS[0]}_U_{l}'/(f+'.npz'),allow_pickle=False) as v:
                x.append(v['im_U'].astype(float))
                dm.append(float(np.abs(x[-1]-v['im_J']).mean()))
        diff.append(float(np.abs(x[0]-x[1]).mean()))
    ok=bool(min(cov)>=.90 and np.mean(cov)>=.95 and max(look)<=1e-3 and np.mean(diff)>1e-7 and np.mean(dm)>1e-7)
    save(d/'pilot521.json',dict(plan=ph,coverage=cov,lookup=look,shell_mad=diff,material_mad=dm,ok=ok))
    print('Pilot',ok,flush=True)
    if phase=='pilot' or not ok:return
    for s in SEEDS:
        if s!=SEEDS[0]:maps(s)
        for g in GEO:pair('jobs',s,g)
    locked(repo);need(inputs(repo)==p['controls'],'final input hashes')
    z=score(repo,work,ph)
    save(d/'scores521.json',z)
    files={x.relative_to(d).as_posix():sha(x) for x in sorted(d.rglob('*.json')) if x.name!='manifest521.json'}
    need(sum(x.startswith('jobs/') for x in files)==12 and sum(x.startswith('process/') for x in files)==17,'count')
    save(d/'manifest521.json',dict(plan=ph,files=files,assets_after=True))
    print(z['decision'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('plan','pilot','all','maps','jobs'))
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--work',type=Path,default=Path('E:/projPaperNew_521'))
    ap.add_argument('--seed',type=int,choices=SEEDS)
    ap.add_argument('--geo',choices=tuple(GEO));ap.add_argument('--lamp',choices=tuple(GEO))
    a=ap.parse_args();repo=a.repo.resolve()
    if a.phase=='plan':plan(repo,a.work.resolve())
    elif a.phase in ('all','pilot') and a.seed is None:run(repo,a.phase)
    else:
        p,w,h=locked(repo)
        need(a.seed in SEEDS and a.geo in GEO and a.lamp in GEO,'job')
        if a.phase=='maps':make_maps(repo,w,h,a.seed)
        else:
            if a.phase=='jobs':need(read(repo/OUT/'pilot521.json')['ok'],'pilot')
            else:need(a.phase=='pilot' and a.seed==SEEDS[0] and a.geo=='U','pilot configuration')
            worker(repo,w,h,a.seed,a.geo,a.lamp,pilot=a.phase=='pilot')
