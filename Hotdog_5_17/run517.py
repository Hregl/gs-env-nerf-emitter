"""Hotdog 5.17. Run from the project root in the local 5.16R environment."""
import argparse, datetime, hashlib, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from audit517 import R, OUT, ENV, SEEDS, BASE, need, read, save, sha, audit, bound
from surface517 import ALB, SDF, sample, prepare
from score517 import jobs,jobpath,one,score
HERE=Path(__file__).resolve().parent
RENDERER='f6e6e9e184624f995db78913d33f928f8ca30c9a423138265d47c2f044ddfdf4'
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def checkout(repo):
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(repo),text=True).strip()
def files(repo):
    old=['experiments/hotdog_'+k+'516r.py' for k in ('relight','guard','common')]
    old+=['results/hotdog_transfer_516r/'+k for k in ('scores516r_full.json','endpoints516.json','hr516r.json','plan516r.json')]
    src={p:sha(repo/p) for p in old}
    src.update({'Hotdog_5_17/'+f.name:sha(f) for f in HERE.iterdir() if f.suffix in ('.py','.md')})
    return src
def plan(repo,work):
    need(checkout(repo)==BASE,'start from 6810699, no reset')
    bound(repo/'experiments/hotdog_relight516r.py',RENDERER)
    out=repo/OUT
    need(not (out/'jobs').exists(),'jobs predate plan')
    need(work.name.lower()=='hotdog_517' and not work.exists(),'choose a fresh heavy directory ending in hotdog_517')
    evidence=audit(repo)
    save(out/'audit517.json',evidence)
    doc=dict(baseline=BASE,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             work=str(work),source=files(repo),job_list=list(jobs()),n_records=len(list(jobs()))*20,
             scope='Exploratory frozen XML attribution. No training, selection or new confirmatory claim.',
             recipe='RUN_5_17.md + score517.py',audit=sha(out/'audit517.json'))
    save(out/'plan517.json',doc)
    print('plan',sha(out/'plan517.json'))
def check(repo):
    p=repo/OUT/'plan517.json'
    doc=read(p)
    need(doc['source']==files(repo) and doc['baseline']==BASE,'changed source or lock')
    need(doc['job_list']==[list(k) for k in jobs()] and sha(repo/OUT/'audit517.json')==doc['audit'],'job drift')
    return Path(doc['work']),sha(p)
def engine(repo):
    sys.path.insert(0,str(repo/'experiments'))
    import hotdog_relight516r as h
    os.environ['PAIR_EVAL_SEED']='0'
    need(h.C.ROOT.resolve()==repo,'5.16R root mismatch')
    return h
def info(h,s,host):
    root,arm=('s%d'%s,'SU') if host=='U' else ('HR','N')
    z=h.resolve_arm(h.C.R/root,arm)
    need(sha(z['checkpoint'])==z['lock']['checkpoint'] and sha(z['config'])==z['lock']['config'],'asset drift')
    return z
def load(h,z):
    # Load only local endpoints already verified against the 5.16R export and checkpoint lock.
    import inspect
    kw={'weights_only':False} if 'weights_only' in inspect.signature(h.torch.load).parameters else {}
    state=h.torch.load(str(z['checkpoint']),map_location='cpu',**kw)
    need(int(state['step'])==2319,'wrong step')
    def array(k):
        return state['pipeline'][k].detach().cpu().numpy().astype('f4',copy=True)
    sdf=array(SDF)
    if sdf.ndim==4 and sdf.shape[3]==1:
        sdf=sdf[...,0]
    return sdf,array(ALB)
def maps(repo,work,ph):
    h=engine(repo)
    for s in SEEDS:
        z={a:info(h,s,a) for a in 'UR'}
        pairs={a:load(h,z[a]) for a in 'UR'}
        for host,other in [('U','R'),('R','U')]:
            folder=work/'maps'/str(s)/host
            done=repo/OUT/'maps'/('%d_%s.json'%(s,host))
            if done.exists():
                m=read(done)
                need(m['plan']==ph and all(sha(folder/f)==v for f,v in m['hashes'].items()),'map drift')
                continue
            folder.mkdir(parents=True,exist_ok=False)
            x,a=pairs[host]
            y,b=pairs[other]
            own,cross,valid,report=prepare(x,y,a,b)
            need(np.isfinite(own).all() and np.isfinite(cross).all(),'invalid reflectance')
            vals={host+'.npy':own,other+'.npy':cross,'valid.npy':valid}
            for k,v in vals.items():
                np.save(str(folder/k),v,allow_pickle=False)
            save(done,dict(seed=s,host=host,plan=ph,receiver=z[host]['lock']['checkpoint'],
                donor=z[other]['lock']['checkpoint'],sdf=digest(x),albedo=digest(a),stats=report,
                tensor_sha={k:digest(v) for k,v in vals.items()},hashes={k:sha(folder/k) for k in vals}))
            print(s,host,report,flush=True)
            del own,cross,valid,vals
        del pairs

def probe(h,pipe,valid,alb):
    """20 fixed stratified camera grids, no label access. Validity is trilinear stencil weight."""
    mi=h.mi
    cams=pipe.datamanager.eval_dataset.cameras
    shape=pipe.sdf_object
    yy,xx=np.mgrid[2:512:4,2:512:4]
    pos=mi.Point2f(((xx.ravel()+.5)/512).astype('f4'),((yy.ravel()+.5)/512).astype('f4'))
    tex=mi.load_dict({'type':'volume','volume':{'type':'gridvolume','data':mi.TensorXf(alb)}})
    bsdf=mi.load_dict({'type':'diffuse','reflectance':tex})
    fractions=[];lookup=[]
    def vec(v):
        return np.stack([np.asarray(v[i]).reshape(-1) for i in range(3)],axis=1)
    with h.dr.suspend_grad():
        for j in range(20):
            sensor=pipe.get_mi_sensor(cams,j,filter_type='gaussian')
            ray,_=sensor.sample_ray(mi.Float(0),mi.Float(.5),pos,mi.Point2f(.5,.5),mi.Bool(True))
            pi=shape.ray_intersect_preliminary(ray,active=mi.Bool(True))
            t=np.asarray(pi.t).reshape(-1)
            hit=np.isfinite(t)&(t>0)
            need(hit.sum()>0,'no camera hits')
            si=shape.compute_surface_interaction(ray,pi.t)
            p=vec(si.p)[hit]
            need(np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'hit coordinates')
            a=vec(bsdf.eval_diffuse_reflectance(si))[hit]
            lookup.append(float(np.abs(sample(alb,p)-a).mean()))
            fractions.append(float(np.clip(sample(valid,p).mean(),0,1)))
    need(max(lookup)<=1e-3,('grid-volume convention check',max(lookup)))
    return fractions,lookup

def worker(repo,work,ph,s,cell,env):
    need((s,cell,env) in set(jobs()),'unknown job')
    h=engine(repo)
    host=cell[0]
    z=info(h,s,host)
    arm=z['arm']
    root=jobpath(repo,s,cell,env)
    root.mkdir(parents=True,exist_ok=False)
    newwork=work/'raw'/str(s)/cell/env
    newwork.mkdir(parents=True,exist_ok=False)
    # No changes to the archived scripts. Only output destinations and the explicitly labelled
    # material intervention differ. Original source identities and all guards remain checked.
    h.C.WORK=newwork
    h.resolve_arm=lambda path,a: dict(z,root=root) if Path(path)==root and a==arm else fail('bad output binding')
    original=h.C.verify_eval_dataset
    mi=h.mi
    state={}
    def inspect_state(pipe,mode,env=None):
        ev=original(pipe,mode,env=env)
        need(not state and mode=='relight','unexpected dataset entry')
        params=mi.traverse(pipe.sdf_scene)
        def getalb():
            return np.asarray(params[ALB],dtype='f4').copy()
        def getsdf():
            v=params[SDF] if SDF in params else pipe.opt[SDF]
            return np.asarray(v,dtype='f4').copy()
        a=getalb()
        sdf=getsdf()
        parts=dict(plan=ph,env=env,cell=cell,seed=s,receiver=z['lock']['checkpoint'],
                   baseline_albedo=digest(a),sdf=digest(sdf),map_sha=None,coverage=[],lookup_mae=[])
        state.update(params=params,orig=a,getalb=getalb,getsdf=getsdf,parts=parts)
        w=a
        if cell[1]!='0':
            mfile=repo/OUT/'maps'/('%d_%s.json'%(s,host))
            m=read(mfile)
            folder=work/'maps'/str(s)/host
            need(m['plan']==ph and m['receiver']==z['lock']['checkpoint'] and
                 m['sdf']==digest(sdf) and m['albedo']==digest(a),'live volume mismatch')
            def take(name):
                f=folder/name
                need(sha(f)==m['hashes'][name],('map changed',name))
                return np.load(str(f),allow_pickle=False)
            w=take(cell[1]+'.npy')
            valid=take('valid.npy')
            need(w.shape==a.shape and np.isfinite(w).all(),'wrong intervention tensor')
            parts.update(map_sha=sha(mfile),donor=m['donor'],material_source=m['receiver'] if cell[1]==host else m['donor'])
            params[ALB]=mi.TensorXf(w)
            params.update()
            parts['coverage'],parts['lookup_mae']=probe(h,pipe,valid,w)
        need(np.array_equal(w,getalb()) and np.array_equal(sdf,getsdf()),'installation check')
        parts['installed']=digest(w)
        return ev
    h.C.verify_eval_dataset=inspect_state
    try:
        h.run_one(root,arm,env)
        meta=state['parts']
        meta['sdf_unchanged']=digest(state['getsdf']())==meta['sdf']
        meta['albedo_bound']=digest(state['getalb']())==meta['installed']
        need(meta['sdf_unchanged'] and meta['albedo_bound'],'changed during render')
    finally:
        if state and cell[1]!='0':
            params=state['params']
            params[ALB]=mi.TensorXf(state['orig'])
            params.update()
            need(np.array_equal(state['orig'],state['getalb']()),'restore failed')
    meta.update(restored=True,export=sha(root/'export'/env/(arm+'.json')),
        credential=sha(root/'relight/credentials'/('credentials_'+env+'_'+arm+'.json')))
    save(root/'done517.json',meta)
def fail(msg):
    raise ValueError(msg)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['plan','maps','render','score','worker'])
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--work',type=Path,default=Path('E:/projPaperNew_516r_work/hotdog_517'))
    p.add_argument('--job',nargs=3)
    args=p.parse_args()
    repo=args.repo.resolve()
    if args.command=='plan':
        plan(repo,args.work.resolve())
        return
    work,ph=check(repo)
    if args.command=='maps':
        maps(repo,work,ph)
    elif args.command=='worker':
        s,c,e=args.job
        worker(repo,work,ph,int(s),c,e)
    elif args.command=='render':
        audit(repo)
        for s,c,e in jobs():
            root=jobpath(repo,s,c,e)
            if not (root/'done517.json').exists():
                need(not root.exists(),('incomplete job, preserve it separately before rerun',root))
                need(shutil.disk_usage(work).free>1024**3,'check scratch disk')
                subprocess.run([sys.executable,'-u',str(HERE/'run517.py'),'worker','--repo',str(repo),
                                '--job',str(s),c,e],check=True,cwd=str(repo))
            one(repo,s,c,e,ph)
        print('48 jobs complete')
    else:
        audit(repo)
        score(repo)
if __name__=='__main__':
    main()
