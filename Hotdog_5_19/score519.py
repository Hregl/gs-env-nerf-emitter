"""Paired, conditional first-step diagnostics. No final-view or relighting claim."""
import argparse
from pathlib import Path
import numpy as np
from audit519 import require,read,sha,save,SEEDS,OUT
from proposal519 import token
from hook519 import load_props
from run519 import LABELS,args_for
def l2(z): return float(np.sqrt(np.square(z).sum()))
def compare(a,b):
    a,b=[np.asarray(t,float).reshape(-1) for t in (a,b)]
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'arrays')
    x,y=l2(a),l2(b)
    return dict(base_norm=x,other_norm=y,rel=l2(b-a)/max(1e-20,x),
                cos=float(np.sum(a*b))/max(1e-30,x*y),
                rel_l1=float(np.abs(b-a).sum()/max(1e-20,np.abs(a).sum())))
def variance(f,g):
    f,g=[np.asarray(t,float) for t in (f,g)]
    n=len(f)
    require(f.shape==g.shape and n==6 and np.isfinite(f).all() and np.isfinite(g).all(),'paired draws')
    def v(x):return float(np.sum((x-x.mean(0))**2)/(n-1))
    vf,vg=v(f),v(g)
    dm=g.mean(0)-f.mean(0)
    return dict(F=vf,G=vg,ratio=vg/max(vf,1e-30),mean_check=compare(f.mean(0),g.mean(0)),
                shift_vs_noise=float(n*np.sum(dm*dm)/max(v(g-f),1e-30)))
def validate_records(rows,base_hash):
    b=rows['B0']
    for label,d in rows.items():
        arm,j=args_for(label)
        require(d['plan']==base_hash and d['step']==2000 and d['label']==label and (d['arm'],d['draw'])==(arm,j),'job')
        require(d['guard']['blocked']==[] and d['guard']['mode']=='train' and min(d['gs_counts'])>0,'binding')
        for k in ('initial','batch','u0','light','ray_hash','emitters','adjoint','seed','scale'):
            require(d[k]==b[k],('not paired',label,k))
        require(len(d['render'])==6 and len(d['batch'])==6 and d['builds']==1,'steps')
        for x,y in zip(d['render'],b['render']):
            require(all(x[k]-y[k]==65536*j for k in ['seed','seed_grad']) and
                 (x['spp'],x['batch'])==(y['spp'],y['batch']),'seed mismatch')
        require(d['calls']['nerf_eval']==0,'non-GS evaluation')
        if arm in ('F','G'):require(not any(d['calls'].values()),'model queried in F/G')
        if arm in ('L','F'):require(d['effective']==b['effective'],'replay mismatch')
        if arm=='G':require(d['effective']==rows['G0']['effective'],'independent GS builds differ')
    for q in rows['G0']['pdf']:
        require(q['sample_pdf_rel']<=1e-5 and max(q['analytic_rel'],q['analytic_uniform_rel'])<.01 and q['min_pdf']>0,'G density')
def one_seed(repo,work,s,pilot):
    labels=LABELS[:9] if pilot else LABELS
    p=work/f's{s}'
    data={}
    rows={}
    wall={}
    for k in labels:
        job=read(repo/OUT/'jobs'/f's{s}'/(k+'.json'))
        rows[k]=r=job['result']
        wall[k]=job['wall_s']
        require(s==r['seed'] and r==read(p/k/'done.json'),'job mix')
        for f,key in [('arrays','arrays_sha'),('proposal','proposal_sha')]:
            require(sha(p/k/(f+'.npz'))==r[key],'file hash')
        proposals=load_props(p/k/'proposal.npz',r['emitters'])
        require(r['effective']==list(map(token,proposals)),'stored proposal')
        with np.load(p/k/'arrays.npz',allow_pickle=False) as ar:data[k]={name:ar[name] for name in ar.files}
    validate_records(rows,sha(work/'plan519.json'))
    b=rows['B0']
    outcomes=dict(model=b['model'],field=b['field'],implementation=b['implementation'],
        model_calls=b['calls_during_build'],bundle_rays=b.get('bundle_rays',0),
        B_rebuilds=[rows[k]['effective'] for k in ('B0','B1','B2')],
        before_lock={k:rows[k]['before_lock'] for k in ['L1','L2']},
        G=rows['G0']['build_G'],G_pdf=rows['G0']['pdf'],wall=wall,
        build_seconds={k:r['build_seconds'] for k,r in rows.items()},
        observed_model_path=all(rows[k]['calls_during_build'].get('bundle',0)>0 and
          rows[k]['calls_during_build'].get('get_point_lights',0)>0 for k in ['B0','B1','B2']),
        observed_field_path=all(sum(n for key,n in rows[k]['calls_during_build'].items() if key.startswith('field_'))>0
          for k in ['B0','B1','B2']))
    band=data['B0']['band']
    require(band.any() and all(np.array_equal(x['band'],band) for x in data.values()),'common SDF band')
    for rec in data.values():
        for k in ('sdf_grad','sdf_valid','sdf_update'):rec[k+'_band']=rec[k][band]
    pairs=[('B0',k) for k in ['B1','B2','L1','L2','F0']]+[('F0','Frep'),('G0','Grep')]
    keys=[k for k in data['B0'] if k!='band']
    outcomes['pairs']={i+'_'+j:{k:compare(data[i][k],data[j][k]) for k in keys} for i,j in pairs}
    def med(which,key):
        return float(np.median([outcomes['pairs']['B0_'+which+t][key]['rel'] for t in '12']))
    outcomes['repeat']={k:dict(native=med('B',k),locked=med('L',k),
       frozen=outcomes['pairs']['F0_Frep'][k]['rel'],gs=outcomes['pairs']['G0_Grep'][k]['rel'],
       skip_effect=outcomes['pairs']['B0_F0'][k]['rel']) for k in keys}
    if not pilot:
        def draws(a,k):return [data[a+str(i)][k] for i in range(6)]
        outcomes['variance']={k:variance(draws('F',k),draws('G',k)) for k in keys}
    return outcomes
def decisions(summaries):
    rows=list(summaries.values())
    require(len(rows)==3,'seeds')
    def influence(r):
        x=r['repeat']['sdf_grad']
        return (len({tuple(y) for y in r['B_rebuilds']})>1 and x['native']>=.10 and
                x['locked']<=.25*x['native'] and x['skip_effect']<=.25*x['native'])
    def stable(r):
        return all(max(r['repeat'][k][t] for t in ('frozen','gs'))<=.10 for k in ['sdf_grad','sdf_update'])
    def sane(r):
        x=r['variance']['rgb']
        return x['F']>0 and x['G']>0 and x['mean_check']['rel_l1']<=.05 and x['shift_vs_noise']<=3.
    def better(r):
        v=r['variance']
        return (v['sdf_update_band']['F']>0 and v['sdf_update_band']['ratio']<=.80 and
               v['rgb']['ratio']<=1.05 and v['rho_update']['ratio']<=1.10 and
               v['sdf_update_band']['mean_check']['cos']>=.90 and
               v['sdf_update_band']['shift_vs_noise']<=3.)
    flags=dict(native_point_light_calls=all(r['observed_model_path'] for r in rows),
          native_field_calls=all(r['observed_field_path'] for r in rows),
          guiding_sensitive_seeds=sum(influence(r) for r in rows),
          stable_replay_seeds=sum(stable(r) for r in rows),
          mean_screen_seeds=sum(sane(r) for r in rows),
          variance_screen_seeds=sum(better(r) for r in rows))
    flags['guiding_sensitivity_supported']=flags['guiding_sensitive_seeds']>=2
    flags['recommend_paired_training']=bool(flags['stable_replay_seeds']==flags['mean_screen_seeds']==3
            and flags['variance_screen_seeds']>=2 and
            all(r['variance']['sdf_update_band']['ratio']<=1.10 for r in rows))
    return flags
def analyze(repo,work,seeds,pilot=False):
    by={str(s):one_seed(repo,work,s,pilot) for s in seeds}
    require(len(set(row['G']['token'] for row in by.values()))==1,'G changed across u0 seeds')
    return dict(plan=sha(work/'plan519.json'),by_seed=by,pilot=pilot,
          decision=None if pilot else decisions(by),
          scope='MI first step only. No claim of final image quality or complete removal of NeRF.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    a=p.parse_args()
    repo=a.repo.resolve()
    d=repo/OUT
    m=read(d/'manifest519.json')
    work=Path(read(d/'plan519.json',m['plan'])['work'])
    for key,h in m['files'].items():read(d/key,h)
    y=analyze(repo,work,SEEDS)
    old=read(d/'scores519.json',m['scores'])
    def match(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
        if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
        if isinstance(a,float):return bool(np.isclose(a,b,rtol=1e-10,atol=1e-12))
        return a==b
    require(match(y,old),'local replay differs')
    print('Replay OK',y['decision'])

