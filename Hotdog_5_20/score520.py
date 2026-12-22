"""First-update checks. Evaluate every seed and pair; never infer 320-step quality."""
from pathlib import Path
import argparse,sys,math
import numpy as np
from audit520 import BASE,SEEDS,PLAN,OLD,OUT,TOKEN,read,sha,need,save,stats
HERE=Path(__file__).resolve().parent
LABELS=('W0','Wrep','C0','X0','W1','C1')
PAIRS=(('W0','Wrep'),('W0','C0'),('C0','X0'),('W1','C1'))
CAP={'rgb':1e-5,'mask':1e-5,'rho_grad':1e-4,'rho_valid':1e-4,'sdf_grad':1e-4,
     'sdf_valid':1e-4,'sdf_grad_band':1e-4,'sdf_valid_band':1e-4,
     'sdf_update':1e-3,'sdf_update_band':2e-3,'rho_update':1e-3}
def prior(repo):
    sys.path.insert(0,str(repo/'Hotdog_5_19'))
    import run519
    need(Path(run519.__file__).resolve()==repo/'Hotdog_5_19/run519.py','import drift')
    return run519
def draw(lab):
    need(lab in LABELS,lab)
    return int(lab[-1]=='1')
def compare(a,b):
    av,bv=[np.asarray(x,dtype='d') for x in [a,b]]
    need(av.shape==bv.shape and av.size>0 and np.isfinite(av).all() and np.isfinite(bv).all(),'arrays')
    x=av.ravel();y=bv.ravel()
    d=np.abs(y-x)
    l2=lambda t:float(np.sqrt((t*t).sum()))
    return dict(rel_l2=l2(d)/max(1e-20,l2(x)),rel_l1=float(d.sum()/max(1e-20,np.abs(x).sum())),
                norm=l2(x),max_abs=float(d.max()))
def pair(a,b):
    band=a['band']
    need(band.dtype==bool and band.any(),'reference band')
    same=np.array_equal(band,b['band'])
    report={}
    for k,limit in CAP.items():
        use=k.endswith('_band')
        name=k[:-5] if use else k
        x,y=a[name],b[name]
        need(x.shape==y.shape,(name,'different shapes'))
        u=compare(x[band],y[band]) if use else compare(x,y)
        u['metric']='rel_l1' if k in ('rgb','mask') else 'rel_l2'
        u['limit']=limit
        u['ok']=u[u['metric']]<=limit
        report[k]=u
    bad=[k for k,v in report.items() if not v['ok']]
    return dict(common_band=same,count=int(band.sum()),deltas=report,failures=bad,
                passed=bool(same and not bad))
def verify_trace(r,lab,s,ph):
    need(r['plan']==ph and (r['label'],r['seed'],r['draw'])==(lab,s,draw(lab)),'wrong job')
    need(r['step']==2000 and r['builds']==1 and r['arm']=='G' and r['once'] and
         not r['disable_build'] and r['effective']==[TOKEN] and r['build_G']['token']==TOKEN,
         'missing independent GS proposal')
    need(r['guard']['installed'] and not r['guard']['blocked'] and r['guard']['mode']=='train','image guard')
    need(min(r['gs_counts'])>0 and len(r['render'])==len(r['batch'])==6,'GS direction or batch')
    need(set(r['calls'])>={'nerf_eval','bundle','get_point_lights','pc','cluster','field_forward',
                           'field_get_density','field_get_outputs','model_forward'}
         and not any(r['calls'].values()) and not any(r['calls_during_build'].values()),'model call')
    w=lab.startswith('W')
    tr=r['trace']
    need(not tr['denied'] and tr['start']==2000 and tr['loaded']==(1999 if w else None),
         'startup trace')
    need(tr['checkpoint_loader']==[w] and tr['pipeline_loads']==([1999] if w else []),'wrong loader path')
    need(tr['torch_count']==([1,1] if w else [0,0]) and len(tr['setup_calls'])==10 and not any(tr['setup_calls'].values()),
         'checkpoint or neural field access')
    need(tr['init_field']==tr['active_field'] if lab!='X0' else tr['init_field']!=tr['active_field'],
         'field intervention failed')
    need(tr['last_field']==tr['active_field'],'field changed within step')
    need(len(r['pdf'])==1 and r['pdf'][0]['min_pdf']>0,'pdf witness')
    return True
def summarize_seed(s,rows,data,ref):
    p={}
    for a,b in PAIRS:p[a+'_'+b]=pair(data[a],data[b])
    bad=[]
    for l,v in rows.items():
        expected=ref['G'+str(draw(l))]
        for k in ('batch','initial','ray_hash','light','render','scale','adjoint','effective','mode',
                  'model','field','gs_counts'):
            if v[k]!=expected[k]: bad.append(l+'/'+k)
        for k in ('init','mi_state','lr','t','voxel','opt_keys'):
            if v[k]!=rows['W0'][k]:bad.append(l+'/'+k)
        control=rows['W0' if l.startswith('W') else 'C0']['trace']
        if control['init_field']!=v['trace']['init_field']:bad.append(l+'/init_field')
        if v['trace']['unclassified_loads']:bad.append(l+'/unclassified_loads')
    diff_field=rows['W0']['trace']['init_field']!=rows['C0']['trace']['init_field']
    if not diff_field:bad.append('W0 and C0 fields unexpectedly identical')
    ok={k:v['passed'] for k,v in p.items()}
    verdict=('review_inputs' if bad else 'inconclusive_repeat' if not ok['W0_Wrep'] else
             'field_sensitive' if not ok['C0_X0'] else 'cold_mismatch' if not all(ok.values()) else
             'first_step_supported')
    return dict(seed=s,verdict=verdict,pair=p,nonmatching=bad,different_W_C_field=diff_field)
def score(repo,seeds,work,ph):
    prior(repo)
    from hook519 import load_props
    from proposal519 import token
    d=repo/OUT
    by={};walls={l:[] for l in LABELS}; times=[]
    for s in seeds:
        rows={};data={}
        ref={l:read(repo/OLD/'jobs'/f's{s}'/(l+'.json'))['result'] for l in ('G0','G1')}
        for l in LABELS:
            j=read(d/'jobs'/f's{s}'/(l+'.json'))
            r=rows[l]=j['result']
            folder=work/f's{s}'/l/'G0'
            need(r==read(folder/'done.json'),'JSON mirror')
            need(sha(work/f'{s}_{l}.log')==j['stdout_sha'],'log')
            verify_trace(r,l,s,ph)
            log=folder/'logs'/f's{s}_SU'
            for k,f in [('arrays_sha',folder/'arrays.npz'),('proposal_sha',folder/'proposal.npz'),
                       ('start_sha',log/'train_SU_start.json'),('steps_sha',log/'steps.jsonl')]:
                need(r[k]==sha(f),('file drift',f))
            need([token(x) for x in load_props(folder/'proposal.npz',1)]==[TOKEN],'proposal bytes')
            with np.load(folder/'arrays.npz',allow_pickle=False) as z:
                data[l]={k:z[k] for k in z.files}
            need(math.isfinite(j['wall_s']) and j['wall_s']>0,'timer')
            walls[l].append(j['wall_s'])
            times.append(r['build_seconds'])
        by[str(s)]=summarize_seed(s,rows,data,ref)
    ok=all(v['verdict']=='first_step_supported' for v in by.values())
    return dict(plan=ph,by_seed=by,jobs=len(seeds)*len(LABELS),wall_s={k:stats(t) for k,t in walls.items()},
            build_s=stats(times),pilot_ok=ok if len(seeds)==1 else None,
            first_step_supported=bool(ok and tuple(seeds)==SEEDS),full_training_allowed=False,
            scope='Fixed HU+J, MI step zero only. No assertion about later steps, image quality or light provenance.')
def replay(repo):
    from run520 import locked
    doc,work,ph=locked(repo,offline=True)
    d=repo/OUT
    m=read(d/'manifest520.json')
    need(m['plan']==ph,'plan')
    for k,v in m['files'].items():need(sha(d/k)==v,('changed',k))
    seeds=SEEDS if m['jobs']==18 else (SEEDS[0],)
    need(len(seeds)*6==m['jobs'],'count')
    out=score(repo,seeds,work,ph)
    need(read(d/'scores520.json')==out,'replay difference')
    print('Replay OK',m['jobs'],{s:q['verdict'] for s,q in out['by_seed'].items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    replay(p.parse_args().repo.resolve())
