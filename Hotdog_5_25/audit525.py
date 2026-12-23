"""Read-only checks of 5.24R, with independent resampling and lamp grouping."""
from pathlib import Path
import argparse, sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Hotdog_5_24R'))
import audit524 as prior
import score524
from audit524 import need,read,save,sha,sig,equal,prev,old,sc,rel,SEEDS,TOKEN
import material524 as m24

BASE='40336928affca21018ea8565766af326ae5fbe79'
MAN='a20b5db5144fea1a6817e9b151214b4cb8ee81435edde4b4371122de3f8c7c2c'
PH='124d6598e14b86c699e7e8d969bcccb5b5eb806a0d343e0e82fa1861359f7079'
LOCK='ae475279123b02dffe4c0056a0e4824ad234e3a85fb704eca012896e7fff0a4d'
GEOM='bd323774cde99b1e1c2128891fd6623183f65f983cd8899461891d44e9df1a6d'
OUT=Path('results/hotdog_groups_525')
def geom(repo):
    doc=read(repo/prev.OLD/'geometry/geometry_meta.json',GEOM)
    z=doc['geometry']
    p=np.array([x['center'] for x in doc['strict']],float)
    need(p.shape==(8,3) and z['n_shell']==4551 and z['n_local']==57,'geometry dimensions')
    j=np.arange(4608)+.5
    t=np.arccos(1-2*j/4608)
    a=np.pi*(1+5**.5)*j
    h=np.asarray(z['hit_counts'])
    sel=np.flatnonzero(h>=3)
    need(len(h)==4608 and len(sel)==57 and sel.tolist()==z['selected_grid_ids']==z['local_grid_ids_all']
         and sel.tolist()==z['global_to_grid'][4551:],'near order')
    v=np.stack([np.sin(t)*np.cos(a),np.sin(t)*np.sin(a),np.cos(t)],1)[sel]
    r=np.linalg.norm(p,axis=1)
    dots=v@(p/r[:,None]).T
    g=dots.argmax(1)
    gap=np.sort(dots,axis=1)
    need((gap[:,-1]-gap[:,-2]).min()>1e-10 and set(g)==set(range(8)),'ambiguous geometry')
    loc=v*r[g,None]
    return dict(groups=g.tolist(),size=np.bincount(g).tolist(),depth=r.tolist(),grid=sel.tolist(),
        min_dot_margin=float(np.min(gap[:,-1]-gap[:,-2])),
        allview_median_px=[x['median_reproj_px'] for x in doc['strict']]),loc
def audit(repo):
    d=repo/prior.OUT
    p=read(d/'plan524.json',PH);q=read(d/'manifest524.json',MAN)
    need(q['plan']==PH and q['lock']==LOCK and q['assets_after'] and len(q['files'])==23,'manifest')
    for k,h in q['files'].items():read(d/k,h)
    for k,h in p['package'].items():
        raw=(prior.HERE/k).read_bytes()
        need(h in (old.digest(raw),old.digest(raw.replace(b'\r\n',b'\n'))),('5.24R package',k))
    rows=read(d/'rows524.json')
    scores=read(d/'scores524.json')
    equal(score524.score(rows),scores)
    need(scores['decision']['outcome']=='no_supported_material_gain','decision changed')
    idx=(np.random.default_rng(524).integers(8,size=(10000,4,8))+np.arange(4)[None,:,None]*8).reshape(-1,32)
    outputs={}
    for key in ('P-I','X-I','P-X'):
        left,right=key.split('-')
        results={}
        for name in ('psnr','mae','raw_mse','cross','half_pair_mse'):
            def val(k):
                return np.array([[np.mean(rows['eval'+str(s)][f][k][name]) for f in p['val']] for s in SEEDS])
            v=(val(left)-val(right)).mean(0)
            bef=scores['contrasts'][key][name]
            equal(float(v.mean()),bef['delta'])
            equal(np.percentile(v[idx].mean(1),[2.5,97.5]).tolist(),bef['ci'])
            loo=(v.sum()-v)/(len(v)-1)
            results[name]=dict(mean=float(v.mean()),median=float(np.median(v)),neg=int((v<0).sum()),
                min_frame=p['val'][int(v.argmin())],max_frame=p['val'][int(v.argmax())],
                loo=[float(loo.min()),float(loo.max())],max_loo_remove=p['val'][int(loo.argmax())])
        outputs[key]=results
    sols=read(d/'coefficients524.lock.json',LOCK)['solutions']
    a=np.array([[sols[str(s)][k]['beta'] for k in ['P','X0','X1','X2','X3']] for s in SEEDS])
    bound=np.abs(a)>=1-1e-9
    need(a.shape==(3,5,27,3) and np.max(abs(a))<=1+1e-10,'beta')
    n=0;calls=0
    for tag in p['jobs']:
        st=read(d/'process'/(tag+'.json'));rec=read(d/'jobs'/(tag+'.json'))
        need(st['plan']==rec['plan']==PH and st['exit_code']==0 and rec['neural_calls']==0
            and rec['guard']['mode']=='train' and not rec['guard']['blocked'] and rec['token']==TOKEN
            and rec['gs_calls']>0 and rec['restore']<=1e-5,'job')
        if tag.startswith('eval'):need(rec['lock']==LOCK,'coefficient lock')
        n+=rec['n_batch64'];calls+=rec['gs_calls']
    need(n==7968 and calls==2039808,'total')
    r=read(repo/prior.previous.OUT/'rows523.json','34512f4b1570ee995029a25be0d38fb61c5ccd4a467546b90fe7a84961631db8')
    def ratio(v):return v['O']/v['I']
    share=np.mean([[ratio(r['s'+str(s)][f]['mass']['fg']) for f in prior.NEW] for s in SEEDS],0)
    return dict(files=23,bootstrap=15,batch64=n,gs_calls=calls,contrasts=outputs,
        at_bound=int(bound.sum()),entries=int(a.size),P_bound=int(bound[:,0].sum()),P_entries=int(a[:,0].size),
        solutions_touching=int(bound.any((2,3)).sum()),groups=geom(repo)[0],
        old_fg_near=dict(under_1pct=int((share<.01).sum()),over_10pct=int((share>.1).sum()),mean=float(share.mean())))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path('.'))
    a=audit(ap.parse_args().repo.resolve());equal(a,read(HERE/'reference525.json'))
    print('5.24R audit OK',a['contrasts']['P-I']['cross'],a['groups']['size'])
