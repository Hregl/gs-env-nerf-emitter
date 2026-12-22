"""Read-only archive audit. Optional local NPZ pass checks pre/post validation."""
import argparse, json, hashlib, statistics as st
from pathlib import Path
import numpy as np
BASE='3827f99bb258153665fc9fca9d7953d19e0ecf22'
OLD=Path('results/hotdog_guiding_519')
OUT=Path('results/hotdog_start_520')
SEEDS=(5181,5182,5183)
PLAN='e4710adbc7bc9bdc01c64ca43b60d02dfc8bf968811fef0e3dbbb39a3cc426ea'
MAN='61dd4aa55a8143cd84356927831cba0369535a40d6fe8a97ebbecb5ed4c169d5'
TOKEN='1664ee80fa0dab7475d38f58cb63d8f7ae7b1ba30110519e0714dc826d4cace5'
STAGES=('sdf_grad_band','sdf_valid_band','sdf_update_band')
def need(ok,what):
    if not ok:raise ValueError(str(what))
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as z:
        for b in iter(lambda:z.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(f,expected=None):
    b=Path(f).read_bytes()
    if expected:need(digest(b)==expected or digest(b.replace(b'\r\n',b'\n'))==expected,('hash',f))
    return json.loads(b.decode('utf8'))
def save(f,d):
    f=Path(f)
    f.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(d,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    if f.exists():need(b==f.read_bytes(),('immutable',f))
    else:
        with f.open('xb') as t:t.write(b)
def stats(t):
    return dict(n=len(t),total=sum(t),median=st.median(t),min=min(t),max=max(t))
def clip_check(raw,valid,upd):
    a,b,u=[np.asarray(v,dtype='d') for v in (raw,valid,upd)]
    need(a.ndim==2 and len(a)==6 and a.shape==b.shape==u.shape and a.size and
         all(np.isfinite(x).all() for x in (a,b,u)),'draws or values')
    hit=np.abs(a)>.1
    e=float(np.max(np.abs(b-a.clip(-.1,.1))))
    def vc(x):return np.square(x-x.mean(0)).sum(0)/5.
    v=vc(a)
    # Separate sites with ANY exceedance over the 6 draws from all other sites.
    return dict(clip_max_abs=e,clip_reproduced=e<=1e-7,
                exceeds=int(hit.sum()),entries=int(a.size),site_fraction=float(hit.any(0).mean()),
                raw_variance_share_at_ever_clipped_sites=float(v[hit.any(0)].sum()/max(1e-30,v.sum())),
                trace={k:float(vc(x).sum()) for k,x in zip(STAGES,(a,b,u))})
def local520(root,s,jobs,q):
    files={a:[root/f's{s}'/(a+str(j))/'arrays.npz' for j in range(6)] for a in 'FG'}
    missing=[f.parent.name for vs in files.values() for f in vs if not f.is_file()]
    if missing:return dict(checked=False,missing=missing)
    band=None
    r={}
    for a,fs in files.items():
        data=[]
        for p in fs:
            need(sha(p)==jobs[p.parent.name]['arrays_sha'],('519 array drift',p))
            with np.load(p,allow_pickle=False) as z:
                if band is None:band=z['band'].copy()
                need(band.dtype==bool and band.any() and np.array_equal(band,z['band']),'band')
                data.append([z[k[:-5]][band] for k in STAGES])
        r[a]=clip_check(*zip(*data))
        for k,v in r[a]['trace'].items():
            need(np.isclose(v,q['variance'][k][a],rtol=1e-8,atol=1e-13),(s,a,k,v))
    return dict(checked=True,arms=r)
def audit(repo,local=False):
    d=repo/OLD
    m=read(d/'manifest519.json',MAN)
    need(m['plan']==PLAN and len(m['files'])==57,'manifest')
    plan=read(d/'plan519.json',PLAN)
    read(d/'pilot519.json',m['pilot'])
    scores=read(d/'scores519.json',m['scores'])
    need(scores['plan']==PLAN and scores['decision']['recommend_paired_training'] is False,'locked result')
    t={k:[] for k in ('B','L','F','G_build','G_load')}
    by={};wall=0.
    for s in SEEDS:
        jobs={}
        for lab in plan['stages']:
            name=f'jobs/s{s}/{lab}.json'
            j=read(d/name,m['files'][name]); r=jobs[lab]=j['result']
            wall+=j['wall_s']
            a=lab[0]
            need((s,lab,a,2000,1,PLAN)==(r['seed'],r['label'],r['arm'],r['step'],r['builds'],r['plan']),'record')
            need(not r['guard']['blocked'] and min(r['gs_counts'])>0 and not r['calls']['nerf_eval'],'purity')
            if a in 'BL':
                need(r['bundle_rays']==2949120 and all(r['calls_during_build'][k]==180
                     for k in ('get_point_lights','field_forward','field_get_density','field_get_outputs')),'NeRF')
            else:need(not any(r['calls'].values()),'F/G dependencies')
            kind=a
            if a=='G':
                built=lab in ('G0','Grep')
                need(('build_G' in r)==built and r['effective']==[TOKEN],('proposal',lab))
                kind='G_build' if built else 'G_load'
            t[kind].append(r['build_seconds'])
        b=jobs['B0']
        need(len({tuple(jobs['B'+i]['effective']) for i in '012'})==3,'B diversity')
        for name,r in jobs.items():
            if name[0] in 'LF':need(r['effective']==b['effective'],'lock')
            for k in ('batch','initial','u0','ray_hash','light'):need(r[k]==b[k],k)
            offset=65536*(int(name[1]) if name[0] in 'FG' and name[1:].isdigit() else 0)
            need(len(r['render'])==len(b['render'])==6,'renders')
            for i,l in zip(r['render'],b['render']):
                need(i==dict(l,seed=l['seed']+offset,seed_grad=l['seed_grad']+offset),'offset')
        q=scores['by_seed'][str(s)]
        ratios={}
        for k,c in q['variance'].items():
            v=c['G']/c['F']
            need(abs(c['ratio']-v)<1e-10,'ratio')
            ratios[k]=v
        need(ratios['sdf_update_band']>.80,'variance screen')
        by[str(s)]={'ratios':ratios,'band_trace':{k:{a:q['variance'][k][a] for a in 'FG'} for k in STAGES}}
        if local:by[str(s)]['arrays']=local520(Path(plan['work']),s,jobs,q)
    need([len(v) for v in t.values()]==[9,6,21,6,15],'jobs')
    return dict(jobs=57,wall_s=wall,timers={a:stats(v) for a,v in t.items()},seed=by,
                recommend_paired_training=False,
                scope='JSON hashes, provenance and ratios. Only checked=true indicates local NPZ trace replay.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--arrays',action='store_true')
    x=p.parse_args()
    print(json.dumps(audit(x.repo.resolve(),x.arrays),indent=2,allow_nan=False))
