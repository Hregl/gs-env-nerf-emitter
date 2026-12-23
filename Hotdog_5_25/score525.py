"""Verification, frozen gains and matched-camera analysis. No calibration on validation views."""
from pathlib import Path
import argparse
import numpy as np
from audit525 import need,sha,sig,save,read,sc,OUT,TOKEN,SEEDS,prior,equal,PH,BASE,geom
from groups525 import (JOBS,VAL,FIT,PILOT,EVAL_NAMES,TRAIN_NAMES,NPIX,Y,bases,
                       check_fit,verify_eval,solve,modes)

def checked(repo,w,ph,stage,lh=None):
    d=repo/OUT
    need(sha(d/'plan525.json')==ph and sha(w/'plan525.json')==ph,'plan copies')
    seen={};n=0;err=[];replay=[];history=[];gs=0;cost=0.;keys=None
    for tag,(s,lane,fs) in JOBS.items():
        if lane!=stage:continue
        r=read(d/'jobs'/(tag+'.json'));a=read(d/'process'/(tag+'.json'))
        need(r['plan']==a['plan']==ph and a['exit_code']==0 and a['log']==sha(w/(tag+'.log'))
             and r['job']==tag and r['seed']==s and r['phase']==stage and r['lock']==lh
             and list(r['frames'])==fs and r['proposal']==sha(w/tag/'proposal.npz'),'process '+tag)
        old=read(repo/prior.OUT/'jobs'/('eval'+str(s)+'.json'))
        need(all(old[k]==r[k] for k in ['host','light','shell','direction','original','sdf']),'binding')
        need(r['groups']==geom(repo)[0]['groups'] and r['keys']['I']==r['direction'],'lamp groups')
        if keys is None:keys=r['keys']
        need(keys==r['keys'],'gains vary by host')
        q=r['pdf'];g=r['guard']
        need(g['mode']=='train' and g['installed'] and not g['blocked'] and r['neural_calls']==0
             and not any(r['counters'].values()) and r['gs_calls']>0 and r['token']==TOKEN
             and q['min_pdf']>0 and q['sample_pdf_rel']<=1e-5 and max(q['analytic_rel'],q['analytic_uniform_rel'])<.01,'guard')
        expected={'pilot':105,'fit':1586,'eval':1028}[stage]
        need(r['n_batch64']==expected and r['restore']<=1e-5,'batches')
        gs+=r['gs_calls'];n+=r['n_batch64'];cost+=a['wall_s'];replay.append(r['restore'])
        den=diff=0.
        for f,b in r['frames'].items():
            names=EVAL_NAMES if stage=='eval' else TRAIN_NAMES
            need(b['hash']==sha(w/tag/(f+'.npz')) and b['draws']==bases(f,stage) and
                 set(b['gs'])==set(names)==set(keys)==set(b['seconds']) and min(b['gs'].values())>0
                 and sorted(b['order'])==sorted(names) and min(b['seconds'].values())>0,'frame')
            common={k:b[k] for k in ('gt','fg','bg','pix','sensor','env','index','idx','n_fg','n_bg')}
            need(seen.setdefault(f,common)==common,'camera pair')
            err.append(b['closure']['rel'])
            need(err[-1]<=1e-5,'closure')
            if stage!='eval':
                den+=b['closure']['den'];diff+=b['closure']['diff']
                if stage=='pilot':
                    history.append(b['history']['psnr'])
                    need(history[-1]<=1e-4,'5.23R pilot')
        if stage!='eval':need(den>0 and diff<=1e-4*den,'insufficient response')
    need(n>0,'missing run')
    return dict(plan=ph,phase=stage,batch64=n,neural_calls=0,gs_calls=gs,wall_s=cost,
        max_restore=max(replay),max_closure=max(err),max_history_psnr_abs=max(history or [0.]),
        cameras=len(seen),ok=True,keys=keys)
def unpack(w,tag,f,b):
    fp=w/tag/(f+'.npz')
    need(sha(fp)==b['hash'],'altered arrays')
    with np.load(fp,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    if tag.startswith('eval'):
        need(all(sig(a[k])==b[k] for k in ('fg','bg','gt')) and
            all(a[k].dtype==bool and int(a[k].sum())==b['n_'+k] for k in ('fg','bg')) and
            not (a['fg']&a['bg']).any(),'masks/GT')
    else:
        need(sig(a['pix'])==b['pix'] and len(a['pix'])==len(a['y'])==NPIX and
             np.all(np.diff(a['pix'])>0) and a['pix'][0]>=0 and a['pix'][-1]<512**2,'subsample')
        equal(check_fit(a['y'],a['blocks'])[2],b['closure'])
    return a
def fitted(repo,w,ph):
    path=repo/OUT/'jobs/fit.json'
    data={}
    for f,b in read(path)['frames'].items():
        a=unpack(w,'fit',f,b);data[f]=(a['y'],a['blocks'])
    return dict(plan=ph,inputs={'fit':sha(path)},groups=geom(repo)[0]['groups'],fit_seed=123,
        fit_frames=FIT,**solve(data),full_training_allowed=False,quality_claim=False)
def frame(a,t):
    images={k:a[k] for k in EVAL_NAMES}
    err=verify_eval(images,t)
    gt=a['gt'].astype(float)
    need(gt.ndim==3 and gt.shape[-1]==3 and np.isfinite(gt).all(),'GT')
    row={'closure':err}
    for region in ('fg','bg'):
        mask=a[region];y=gt[mask]
        need(mask.dtype==bool and mask.shape==gt.shape[:2] and mask.any(),'mask')
        row[region]={}
        for k,v in images.items():
            pred=v[:,mask].astype(float)
            u=sc.metrics(pred,y)
            r=pred-y
            u['cross']=float(np.mean(r[0]*r[1]))
            u['half']=float(.5*np.mean((r[0]-r[1])**2))
            u['luma']=float(pred.mean((0,1))@Y)
            need(abs(np.mean(u['raw_mse'])-u['cross']-u['half'])<1e-8*max(1.,np.mean(u['raw_mse'])),'MSE')
            row[region][k]=u
    return row
def pixels(repo,w):
    rows={}
    lock=read(repo/OUT/'gains525.lock.json')
    modes('eval',lock)
    for s in SEEDS:
        tag='eval'+str(s);rows[tag]={}
        for f,b in read(repo/OUT/'jobs'/(tag+'.json'))['frames'].items():
            a=unpack(w,tag,f,b)
            v=frame(a,lock['T'][0])
            equal(v['closure'],b['closure']['rel'])
            v['seconds']=b['seconds']
            rows[tag][f]=v
    return rows
def paired(d,idx):
    need(d.shape in ((3,32,2),(3,32)) and np.isfinite(d).all(),'paired axes')
    v=d.mean(2) if d.ndim==3 else d
    a=v[1:].mean(0)
    t=(a.sum()-a)/31
    return dict(delta=float(a.mean()),ci=np.percentile(a[idx].mean(1),[2.5,97.5]).tolist(),
        seeds=v.mean(1).tolist(),draws=d[1:].mean((0,1)).tolist() if d.ndim==3 else None,
        groups=a.reshape(4,8).mean(1).tolist(),pos=int((a>1e-6).sum()),neg=int((a<-1e-6).sum()),
        all3=float(v.mean()),camera=dict(zip(VAL,a.tolist())),median=float(np.median(a)),
        worst=VAL[int(a.argmin())],worst_delta=float(a.min()),loo=[float(t.min()),float(t.max())])
def decide(z,mass,timing):
    f=z['fg'];p=f['B-I']['psnr'];v=f['B-T']['psnr']
    def positive(x,m):
        return x['delta']>=m and x['ci'][0]>0 and min(x['seeds'][1:]+x['draws'])>0 and x['loo'][0]>0
    gates=dict(foreground=positive(p,.20),increment=positive(v,.10),
        rotations=sum(t>0 for t in p['groups'])>=3 and min(p['groups'])>=-.10,
        mae=f['B-I']['mae']['delta']<0 and f['B-T']['mae']['delta']<0,
        transport=max(abs(x-1) for x in mass['B_over_T'][1:])<=.03,
        background=z['bg']['B-I']['psnr']['delta']>=-.10,
        render=max(timing['B_over_I'][1:])<=1.10)
    ok=all(gates.values())
    return dict(gates=gates,outcome='propose_separate_paired_training' if ok else 'stop_group_gain',
        full_training_allowed=False,test_access_allowed=False,model_selected=False,quality_claim=False)
def score(rows):
    tags=['eval'+str(s) for s in SEEDS]
    need(set(rows)==set(tags) and all(set(x)==set(VAL) for x in rows.values()),'eval inventory')
    idx=(np.random.default_rng(525).integers(0,8,(10000,4,8))+8*np.arange(4)[None,:,None]).reshape(-1,32)
    comp={};means={}
    for mask in ('fg','bg'):
        comp[mask]={k:{} for k in ('B-I','B-T','T-I')};means[mask]={k:{} for k in EVAL_NAMES}
        for metric in ('psnr','mae','raw_mse','cross','half','luma'):
            t={}
            for k in EVAL_NAMES:
                t[k]=np.array([[rows[h][f][mask][k][metric] for f in VAL] for h in tags],float)
                means[mask][k][metric]=float(t[k][1:].mean())
            for key,c in comp[mask].items():
                l,r=key.split('-');c[metric]=paired(t[l]-t[r],idx)
        if mask=='fg':
            m={k:(t[k]-t['S']).mean(1) for k in ('B','T','I')}
            need(min(np.min(q) for q in m.values())>0,'no aggregate near signal')
            mass={k:v.tolist() for k,v in m.items()}
            mass['B_over_T']=(m['B']/m['T']).tolist()
            mass['T_over_I']=(m['T']/m['I']).tolist()
            tg=(t['T']-t['S']).reshape(3,4,8).mean(2)
            bg=(t['B']-t['S']).reshape(3,4,8).mean(2)
            mass['B_over_T_groups']=[[float(b/c) if c>1e-12 else None for b,c in zip(bv,tv)]
                                      for bv,tv in zip(bg,tg)]
    tm={k:np.asarray([[rows[h][f]['seconds'][k] for f in VAL] for h in tags]) for k in EVAL_NAMES}
    timing={k:np.median(v,axis=1).tolist() for k,v in tm.items()}
    timing['B_over_I']=(np.median(tm['B'],axis=1)/np.median(tm['I'],axis=1)).tolist()
    return dict(primary_seeds=[2027,3407],seed_order=list(SEEDS),means=means,contrasts=comp,mass=mass,
        timing=timing,decision=decide(comp,mass,timing))
def replay(repo,thin):
    d=repo/OUT
    m=read(d/'manifest525.json')
    need(m['assets_after'] and m['plan']==sha(d/'plan525.json') and
         m['lock']==sha(d/'gains525.lock.json'),'manifest')
    files={n+'.json' for n in ('plan525','audit525','fit525','pilot525','eval525','gains525.lock','rows525','scores525','cost525')}
    files.update(root+'/'+tag+'.json' for tag in JOBS for root in ('process','jobs'))
    need(set(m['files'])==files,'manifest inventory')
    for f,h in m['files'].items():read(d/f,h)
    p=read(d/'plan525.json')
    need(p['base']==BASE and p['previous']==PH and p['val']==VAL and p['fit']==FIT,'protocol')
    r=read(d/'rows525.json')
    result=score(r);equal(result,read(d/'scores525.json'))
    lock=read(d/'gains525.lock.json')
    modes('eval',lock)
    need(lock['plan']==m['plan'] and lock['inputs']=={'fit':m['files']['jobs/fit.json']} and
         lock['fit_frames']==FIT and lock['fit_seed']==123 and lock['groups']==p['geometry']['groups'],'fit provenance')
    need(max(abs(x-lock['T'][0]) for x in result['mass']['T_over_I'])<1e-4,'validation transport closure')
    if not thin:
        w=Path(p['work'])
        need(sha(w/'gains525.lock.json')==m['lock'],'lock copies')
        for stage in ('pilot','fit','eval'):
            equal(checked(repo,w,m['plan'],stage,m['lock'] if stage=='eval' else None),read(d/(stage+'525.json')))
        for f,b in read(d/'jobs/pilot.json')['frames'].items():unpack(w,'pilot',f,b)
        equal(fitted(repo,w,m['plan']),lock)
        equal(pixels(repo,w),r)
    print('Replay OK',('thin' if thin else 'pixels + gains'),result['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--thin',action='store_true')
    arg=p.parse_args();replay(arg.repo.resolve(),arg.thin)
