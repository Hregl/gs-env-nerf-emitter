"""Diagnostic two-factor contrasts. Higher always means better in the decomposition."""
import numpy as np
from audit517 import need,save,read,sha,source,ordered,summary,index,ENV,MET,SEEDS,OUT,R,REL
CELLS=('UU','UR','RU','RR')
def decompose(c):
    uu,ur,ru,rr=[c[k] for k in CELLS]
    ma=ur-uu; mb=rr-ru
    ga=ru-uu; gb=rr-ur
    m=(ma+mb)*.5
    g=(ga+gb)*.5
    need(np.allclose(m+g,rr-uu,atol=1e-9,rtol=0),'unclosed')
    return dict(gap=rr-uu,material=m,geometry=g,interaction=mb-ma,
                M_on_U=ma,M_on_R=mb,G_on_U=ga,G_on_R=gb,M_minus_G=m-g)
def aggregate(x,ix):
    need(x.shape==(3,3,20) and np.isfinite(x).all(),'axes')
    v=x.mean((0,1))
    return dict(**summary(v,ix),by_seed=x.mean((1,2)).tolist(),by_env=x.mean((0,2)).tolist(),
                per_camera=v.tolist())
def analyze(c,nu,nr,coverage_ok,repeat_ok):
    ix=index(rng=517)
    metrics={}
    for j,name in enumerate(MET):
        sign=1 if j<2 else -1
        terms=decompose({k:c[k][...,j]*sign for k in CELLS})
        terms['native_gap']=(nr[...,j]-nu[...,j])*sign
        terms['closure_bias']=terms['gap']-terms['native_gap']
        metrics[name]={k:aggregate(x,ix) for k,x in terms.items()}
    # Same factorial decomposition in a second scale. Positive effects reduce 10^(-PSNR/10).
    lm=decompose({k:-10.**(-v[...,0]/10.) for k,v in c.items()})
    metrics['negative_MSE_from_PSNR']={k:aggregate(x,ix) for k,x in lm.items()}
    p=metrics['psnr']
    mae=metrics['fg_srgb_mae']
    bias={}
    for cell,x in [('UU',nu),('RR',nr)]:
        delta=c[cell][...,0]-x[...,0]
        bias[cell]=dict(MAD=float(np.abs(delta).mean()),abs_p90=float(np.percentile(np.abs(delta),90)),
                       by_seed_mad=np.abs(delta).mean((1,2)).tolist(),mean=float(delta.mean()))
    stable=bool(all(b['MAD']<=.10 and b['abs_p90']<=.25 and max(b['by_seed_mad'])<=.15 for b in bias.values())
                and abs(p['closure_bias']['mean'])<=.10)
    ok=stable and coverage_ok and repeat_ok and p['gap']['ci'][0]>0
    def wins(effect,sgn):
        m=p[effect]
        ss=('M_on_U','M_on_R') if sgn==1 else ('G_on_U','G_on_R')
        return (ok and m['mean']>=.6*p['gap']['mean'] and m['ci'][0]>0
              and min(m['by_seed']+m['by_env'])>0 and all(p[k]['mean']>0 for k in ss)
              and min(sgn*t for t in p['M_minus_G']['ci'])>0 and mae[effect]['mean']>0)
    reversal=any(p[i]['mean']*p[j]['mean']<0 for i,j in [('G_on_U','G_on_R'),('M_on_U','M_on_R')])
    coupled=abs(p['interaction']['mean'])>=.5*abs(p['gap']['mean']) or reversal
    label='indeterminate'
    if ok:
        label='coupled' if coupled else ('material' if wins('material',1) else
              'geometry' if wins('geometry',-1) else 'mixed_or_uncertain')
    return dict(identity_bias=bias,coverage_ok=bool(coverage_ok),replay_ok=bool(repeat_ok),
        self_ok=stable,interpretation=label,metrics=metrics,
        caveat='Positive = reduction in error (negate MAE/LPIPS). Geometry includes transfer effects. Diagnostic only.')
def jobs():
    for env in ENV:
        for s in SEEDS:
            for cell in ('U0','R0')+CELLS:
                if cell=='R0' and s!=SEEDS[0]:
                    continue
                yield s,cell,env
def jobpath(repo,s,cell,env):
    return repo/OUT/'jobs'/('s%d'%s)/cell/env
def one(repo,s,cell,env,ph):
    root=jobpath(repo,s,cell,env)
    is_u=cell[0]=='U'
    b='SU' if is_u else 'N'
    baseline=source(repo,s,'HU' if is_u else 'HR',env)
    f=root/'export'/env/(b+'.json')
    fp=root/'relight/credentials'/('credentials_'+env+'_'+b+'.json')
    z=read(root/'done517.json')
    need((z['seed'],z['cell'],z['env'],z['plan'])==(s,cell,env,ph),'job key')
    need(sha(f)==z['export'] and sha(fp)==z['credential'],'output binding')
    y=read(f)
    cred=read(fp)
    for k in ('step','checkpoint_sha256','source_config_sha256','arm','emitter','eval_use_mask','effective_spp',
              'mock_zero_rotation','pre_mult_mask','eval_mode','training_updates'):
        need(y[k]==baseline[k],('protocol',k))
    need(cred['guard']['blocked']==[] and cred['guard']['installed'] and cred['guard']['train_cache_disabled']
         and cred['process']['complete'] and cred['process']['rows']==20 and cred['env']==env,'credential')
    need(cred['checkpoint_sha256']==y['checkpoint_sha256'] and cred['protocol']['effective_spp']==512 and
         cred['protocol']['seed']==0 and not cred['protocol']['denoise'],'bad protocol')
    need(z['sdf_unchanged'] and z['albedo_bound'] and z['restored'],'intervention')
    need(z['receiver']==baseline['checkpoint_sha256'],'receiver')
    if cell[1]=='0':
        need(z['installed']==z['baseline_albedo'] and not z['map_sha'],'native modified')
    else:
        mf=repo/OUT/'maps'/('%d_%s.json'%(s,cell[0]))
        m=read(mf)
        donor=source(repo,s,'HR' if is_u else 'HU',env)['checkpoint_sha256']
        need(sha(mf)==z['map_sha'] and m['host']==cell[0] and m['plan']==ph and m['seed']==s,'map lock')
        need(z['donor']==m['donor']==donor and z['receiver']==m['receiver'],'donor')
        need(z['material_source']==(z['receiver'] if cell[0]==cell[1] else donor),'albedo src')
        need(z['sdf']==m['sdf'] and z['baseline_albedo']==m['albedo'] and
             z['installed']==m['tensor_sha'][cell[1]+'.npy'],'live volume hash')
        need(len(z['lookup_mae'])==20 and max(z['lookup_mae'])<=1e-3,'layout')
    values=[];base=[]
    for row,ref in zip(ordered(y,env),ordered(baseline,env)):
        for k in ('gt_exr_sha256','gt_mask_sha256','fg_pixels','frame','seed'):
            need(row[k]==ref[k],('film binding',k))
        need(all(row[k]==0 for k in ['nerf_queries','gs_query_rays','gs_query_calls','gs_eval_calls']),'light leak')
        values.append([row[k] for k in MET])
        base.append([ref[k] for k in MET])
    v=np.array(values)
    need(np.isfinite(v).all() and v.shape==(20,4),'metrics')
    return v,np.array(base),z
def score(repo):
    d=repo/OUT
    ph=sha(d/'plan517.json')
    cells={i:np.full((3,3,20,4),np.nan) for i in CELLS+('U0','R0')}
    errors=[];coverage=[];bindings={};manifest={}
    for s,cell,env in jobs():
        v,b,z=one(repo,s,cell,env,ph)
        manifest[str((s,cell,env))]=sha(jobpath(repo,s,cell,env)/'done517.json')
        if cell=='R0':
            cells[cell][:,ENV.index(env)]=v
        else:
            cells[cell][SEEDS.index(s),ENV.index(env)]=v
        if cell.endswith('0'):
            errors.append(np.abs(v-b).max(0))
        else:
            pair=(s,cell[0])
            masks=z['coverage']
            need(len(masks)==20 and all(0<=t<=1 for t in masks),'surface probe')
            need(bindings.setdefault(pair,z['map_sha'])==z['map_sha'],'inconsistent support')
            coverage.append(dict(seed=s,cell=cell,env=env,mean=float(np.mean(masks)),minimum=float(min(masks))))
    e=np.max(errors,axis=0)
    replay=bool(e[0]<=.01 and max(e[1:])<=1e-4)
    valid=all(x['mean']>=.95 and x['minimum']>=.90 for x in coverage)
    response={h:np.mean(np.abs(cells[h+h][...,0]-cells[h+other][...,0]),(1,2)).tolist()
              for h,other in [('U','R'),('R','U')]}
    sensitivity=all(min(k)>1e-5 for k in response.values())
    report=analyze(cells,cells['U0'],cells['R0'],valid,replay)
    report.update(cross_response_mad=response,sensitivity_ok=sensitivity)
    if not sensitivity:
        report['interpretation']='indeterminate'
    report.update(plan=ph,records=len(manifest)*20,job_hashes=manifest,coverage=coverage,max_replay_error=e.tolist(),
                  means={k:dict(zip(MET,v.mean((0,1,2)).tolist())) for k,v in cells.items()})
    save(d/'attribution517.json',report)
    print(report['interpretation'],{k:round(t['mean'],5) for k,t in report['metrics']['psnr'].items()})
    return report

