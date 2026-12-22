"""Two independent draws per cell. Ratios of equal-frame sums, never a mean of pixel ratios."""
from pathlib import Path
import argparse
import numpy as np
from audit521 import FRAMES, SEEDS, OLD, OUT, TOKEN, need, read, sha, save
GEO='JU'
MATS='0JU'
def pick(f,inside,outside):
    rng=np.random.default_rng(521000+int(f))
    def take(a,n):
        ids=np.flatnonzero(a)
        need(len(ids)>=min(n,512),'foreground or background missing')
        return np.sort(rng.choice(ids,min(n,len(ids)),replace=False))
    return take(inside,8192),take(outside,2048)
def srgb(x):
    x=x.clip(0,1)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
def metrics(x,y):
    d=srgb(x)-srgb(y)
    return dict(psnr=(-10*np.log10(np.maximum(1e-30,(d*d).mean((1,2))))).tolist(),
                mae=np.abs(d).mean((1,2)).tolist(),raw_mse=((x-y)**2).mean((1,2)).tolist())
def cross(x,y):
    return float(.5*((x[0]*y[1]).mean()+(x[1]*y[0]).mean()))
def terms(c,y,g):
    # keys are LIGHT, MATERIAL (geometry held fixed). Arrays [2,P,3].
    need(g in GEO and set(c)=={l+m for l in GEO for m in MATS},'cells')
    need(y.ndim==2 and y.shape[1]==3 and len(y)>0 and np.isfinite(y).all(),'target')
    need(all(x.shape==(2,*y.shape) and np.isfinite(x).all() for x in c.values()),'pair shape')
    a,b,d,e=[c[k] for k in ('JJ','UJ','JU','UU')]
    L=(b-a+e-d)*.5
    M=(d-a+e-b)*.5
    I=e-b-d+a
    R=(a+b+d+e)*.25-y
    q=lambda v:cross(v,v)
    ll,mm=q(L),q(M)
    cancel=-2*cross(L,M)
    gt_inter=-2*cross(R,I)
    D=q(b-y)+q(d-y)-q(a-y)-q(e-y)
    scale=max(1.,*(abs(q(z)) for z in (a,b,d,e)))
    need(max(abs(D-(cancel+gt_inter)),abs(q(e-a)-ll-mm+cancel))<=1e-10*scale,'identity')
    z={k:metrics(v,y) for k,v in c.items()}
    def ps(k):return np.array(z[k]['psnr'])
    matched=.5*(ps('JJ')+ps('UU')-ps('UJ')-ps('JU'))
    mat0={l:(ps(l+g)-ps(l+'0')).tolist() for l in GEO}
    # Keep the observed RGB reference fixed. Project globally AFTER aggregation, no fitted light.
    def dotgt(v):return (v*y).mean(1).tolist()
    return dict(LL=ll,MM=mm,II=q(I),cancel=cancel,gt_interaction=gt_inter,D=D,
        together=q(e-a),diff=q(b-d),signal_draw=(L**2+M**2).mean((1,2)).tolist(),
        cancel_draw=(-2*L*M).mean((1,2)).tolist(),proj_L=dotgt(L),proj_M=dotgt(M),
        gt2=(y*y).mean(0).tolist(),matched_psnr=matched.tolist(),
        light_on_J=(ps('UJ')-ps('JJ')).tolist(),light_on_U=(ps('UU')-ps('JU')).tolist(),
        native_light=(ps('U0')-ps('J0')).tolist(),self_bias=mat0,
        self_energy=float(np.mean([((c[l+g]-c[l+'0'])**2).mean() for l in GEO])),cells=z)
def ratio(a,b):
    return float(a/b) if b>1e-18 else None
def summarize(rows,ci=True):
    def data(k):return np.array([r[k] for r in rows],float)
    def avg(k):return float(data(k).mean())
    ll,mm,cc=map(avg,('LL','MM','cancel'))
    den=ll+mm
    k=ratio(cc,den)
    L,M,Y=[data(t).mean(0) for t in ('proj_L','proj_M','gt2')]
    need(np.min(Y)>0,'no reference signal')
    glob=float(-np.mean((L[0]*M[1]+L[1]*M[0])/Y))
    own=np.abs(np.array([[r['self_bias'][l] for l in GEO] for r in rows]))
    rs=data('signal_draw').mean(0)
    eff=[ratio(a,b) for a,b in zip(data('cancel_draw').mean(0),rs)]
    match=avg('matched_psnr')
    o=dict(n=len(rows),LL=ll,MM=mm,II=avg('II'),cancel=cc,den=den,kappa=k,matched=match,
           by_draw=eff,matched_by_draw=data('matched_psnr').mean(0).tolist(),
           gain_component=glob,remaining_component=cc-glob,global_fraction=ratio(glob,cc),
           together=avg('together'),interaction=avg('gt_interaction'),D=avg('D'),
           light_on_J=avg('light_on_J'),light_on_U=avg('light_on_U'),native_light=avg('native_light'),
           self_mad=float(own.mean()),self_p90=float(np.percentile(own,90)),self_energy=avg('self_energy'),
           background_psnr_delta=float(np.mean([np.mean(r['background']['U']['psnr'])-np.mean(r['background']['J']['psnr'])
                                                  for r in rows])) if 'background' in rows[0] else None,
           means={key:{m:float(np.mean([r['cells'][key][m] for r in rows])) for m in ('psnr','mae','raw_mse')}
                  for key in rows[0]['cells']})
    if not ci:return o
    need(len(rows)==16,'16 equal-weight cameras')
    rng=np.random.default_rng(521)
    ix=(rng.integers(4,size=(10000,4,4))+np.arange(4)[None,:,None]*4).reshape(-1,16)
    num=data('cancel');total=data('LL')+data('MM')
    x=num[ix].mean(1);y=total[ix].mean(1)
    good=(y>1e-18)&(data('LL')[ix].mean(1)>0)&(data('MM')[ix].mean(1)>0)
    o['invalid_bootstrap']=int((~good).sum())
    o['ci']=None if not good.all() else np.percentile(x/y,[2.5,97.5]).tolist()
    o['match_ci']=np.percentile(data('matched_psnr')[ix].mean((1,2)),[2.5,97.5]).tolist()
    o['by_rotation']=[ratio(a.sum(),b.sum()) for a,b in zip(num.reshape(4,4),total.reshape(4,4))]
    o['loo']=[ratio(num.sum()-a,total.sum()-b) for a,b in zip(num,total)]
    return o
def decide(group):
    need(set(group)==set(GEO),'geometry')
    def check(h):
        p=h['pooled'];by=list(h['seeds'].values())
        stable=all(t['LL']>1e-18 and t['MM']>1e-18 and t['self_mad']<=.10 and t['self_p90']<=.25 and
                   t['self_energy']<=.10*t['MM'] and t['ci'] is not None and abs(t['kappa'])<=1.05 for t in by+[p])
        cov=h['coverage_mean']>=.95 and h['coverage_min']>=.90 and h['lookup_max']<=.001
        if not stable or not cov:return 'uncertain_controls'
        present=(p['kappa']>=.30 and p['ci'][0]>0 and all(t['kappa']>0 for t in by)
                 and min(p['by_draw'])>0 and sum(v is not None and v>0 for v in p['by_rotation'])>=3
                 and all(t is not None and t>0 for t in p['loo']))
        if not present:return 'weak_or_inconsistent'
        return ('matched_advantage' if p['matched']>=.20 and p['match_ci'][0]>0 and
                 min(t['matched'] for t in by)>0 and min(p['matched_by_draw'])>0 else 'cancellation_only')
    verdict={g:check(group[g]) for g in GEO}
    vs=set(verdict.values());coupled=vs<={'matched_advantage','cancellation_only'}
    both=vs=={'matched_advantage'}
    branch='inconclusive' if 'uncertain_controls' in vs else 'no_common_cancellation'
    if coupled:branch='cancellation_without_robust_fit_gain'
    if both:
        fractions=[group[g]['pooled']['global_fraction'] for g in GEO]
        branch=('global_rgb_component' if min(fractions)>=.60 else
                'residual_component' if max(fractions)<=.40 else 'mixed_component')
    return dict(by_geometry=verdict,common_cancellation=coupled,matched_both=both,branch=branch,
                full_training_allowed=False,quality_claim=False)
def combine(rows):
    # Average sufficient statistics for each camera across the three fixed training seeds.
    def mix(x):
        if isinstance(x[0],dict):return {k:mix([v[k] for v in x]) for k in x[0]}
        return np.mean(x,axis=0).tolist()
    r=mix(rows)
    # For projection use a separate channel subspace per seed, then average contributions.
    for name in ('proj_L','proj_M','gt2'):
        r[name]=np.concatenate([v[name] for v in rows],axis=-1).tolist()
    return r
def score(repo,work,ph):
    groups={};rows={};identities={};live={}
    for g in GEO:
        seeds={};aligned=[];cover=[];looks=[]
        for s in SEEDS:
            key=f'{s}_{g}'
            records={}
            for l in GEO:
                rec=read(repo/OUT/'jobs'/f'{key}_{l}.json')
                need((rec['plan'],rec['seed'],rec['geometry'],rec['lamp'])==(ph,s,g,l),'axis')
                need(rec['guard']['mode']=='train' and not rec['guard']['blocked'] and rec['restored']
                    and rec['token']==TOKEN and rec['gs_calls']>0 and rec['neural_calls']==0,'routing')
                need(list(rec['frames'])==FRAMES and rec['n_renders']==96,'budget')
                live.setdefault(l,rec['shell_sha'])
                need(live[l]==rec['shell_sha'],'changed shell within lamp')
                records[l]=rec
            for k in ('host_sha','map_sha','sdf','original','direction','token','installed','proposal_sha'):
                need(records['J'][k]==records['U'][k],('pair',k))
            need(live['U']!=live['J'] and records['J']['light_sha']!=records['U']['light_sha'],'lamp switch')
            rows[key]=cam=[]
            for f in FRAMES:
                x={};bg={};target=None;w=None
                for l,rec in records.items():
                    frame=rec['frames'][f]
                    path=work/'jobs'/f'{key}_{l}'/(f+'.npz')
                    need(sha(path)==frame['hash'],'data drift')
                    if w is None:w=frame['pair']
                    need(w==frame['pair'] and frame['dir_calls']>0,'camera, GT, sample or binding')
                    cover.append(frame['coverage']);looks.append(frame['lookup'])
                    with np.load(path,allow_pickle=False) as z:
                        if target is None:target=z['y'].astype(float);outer=z['bg_y'].astype(float)
                        need(np.array_equal(target,z['y']) and np.array_equal(outer,z['bg_y']),'target')
                        for m in MATS:x[l+m]=z['im_'+m].astype(float)
                        bg[l]=metrics(z['bg'].astype(float),outer)
                identities.setdefault(f,w)
                need(w==identities[f],'inconsistent camera across receivers/seeds')
                r=terms(x,target,g)
                r.update(background=bg)
                cam.append(r)
            seeds[str(s)]=summarize(cam);aligned.append(cam)
        pooled=summarize([combine(x) for x in zip(*aligned)])
        groups[g]=dict(seeds=seeds,pooled=pooled,coverage_mean=float(np.mean(cover)),
                       coverage_min=float(min(cover)),lookup_max=float(max(looks)))
    return dict(plan=ph,n_images=1152,groups=groups,decision=decide(groups),camera_rows=rows)
def replay(repo):
    from run521 import locked
    p,work,ph=locked(repo,offline=True)
    m=read(repo/OUT/'manifest521.json')
    need(m['plan']==ph and m['assets_after'],'manifest')
    for k,v in m['files'].items():need(sha(repo/OUT/k)==v,('drift',k))
    out=score(repo,work,ph)
    need(out==read(repo/OUT/'scores521.json'),'replay changed')
    print('Replay OK 1152',out['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    replay(p.parse_args().repo.resolve())

