"""Recompute from packed fit and held-out pixels, or replay the small archive."""
import argparse
from pathlib import Path
import numpy as np
from audit524 import need,sha,sig,save,read,sc,OUT,TOKEN,SEEDS,equal,PH,BASE,previous
from material524 import K,SIZE,MODES,group,JOBS,VAL,FIT,PILOT,moments,fit_all,closure,draws

def checked(repo,w,ph,phase,lh=None):
    """Read-only validation of all job manifests and per-image digests."""
    d=repo/OUT
    need(sha(d/'plan524.json')==ph and sha(w/'plan524.json')==ph,'plan copies')
    ref=read(repo/previous.OUT/'plan523.json',PH)
    seen={};n=0;err=[];replay=[];history=[];gs=0;cost=0.
    for tag,(s,lane,fs) in JOBS.items():
        if lane!=phase:continue
        r=read(d/'jobs'/(tag+'.json'));a=read(d/'process'/(tag+'.json'))
        need(r['plan']==a['plan']==ph and a['exit_code']==0 and a['log']==sha(w/(tag+'.log'))
             and r['job']==tag and r['seed']==s and r['phase']==phase and r['lock']==lh
             and list(r['frames'])==fs and r['proposal']==sha(w/tag/'proposal.npz'),'process '+tag)
        host=ref['assets']['hosts'][str(s)+'_U']
        old=read(repo/previous.OUT/'jobs'/('s'+str(s)+'.json'))
        need(host['checkpoint']==r['host'] and all(old[k]==r[k] for k in
             ['host','light','shell','direction','original','sdf']),'receiver '+tag)
        q=r['pdf'];g=r['guard']
        need(g['mode']=='train' and g['installed'] and not g['blocked'] and r['neural_calls']==0 and
             not any(r['counters'].values()) and r['gs_calls']>0 and r['token']==TOKEN and
             q['min_pdf']>0 and q['sample_pdf_rel']<=1e-5 and max(q['analytic_rel'],q['analytic_uniform_rel'])<.01,'guards')
        expected={'pilot':4*(2*(K+2)+4)+1,'fit':32*2*(K+1)+4*2+1,'eval':32*3*2*4+4}[phase]
        need(r['n_batch64']==expected and r['restore']<=1e-5,'draws or restore')
        gs+=r['gs_calls'];n+=r['n_batch64'];cost+=a['wall_s'];replay.append(r['restore'])
        if phase=='eval':
            need(set(r['applied'])=={'P','X0','X1','X2','X3'},'missing fits')
            equal(r['grid'],read(d/'jobs'/('fit'+str(s)+'.json'))['grid'])
        for f,b in r['frames'].items():
            need(b['hash']==sha(w/tag/(f+'.npz')) and b['draws']==draws(f,phase)
                 and b['binding']['I']==r['original'] and b['n']==(b['n_fg'] if phase=='eval' else SIZE),'frame')
            common={k:b[k] for k in ('gt','fg','pix','sensor','env','index','idx','sampled','n_fg')}
            need(seen.setdefault(f,common)==common,'camera pair')
            if phase!='eval':
                need(all(b[k]==old['frames'][f][k] for k in ('gt','fg','sensor','env','index','idx')),'old camera')
                has_probe=f in PILOT
                need(set(b['binding'])=={'I',*[str(j) for j in range(K)]}|({'probe'} if has_probe else set()),'basis keys')
                need(has_probe==(b['closure'] is not None),'probe frame')
                if has_probe:
                    err.append(b['closure']['max_rel'])
                    need(err[-1]<=.002,'probe closure')
                if phase=='pilot':
                    history.append(b['history']['psnr'])
                    need(history[-1]<=1e-4,'5.23R pilot')
            else:
                for name in ('P','X'):
                    key=name if name=='P' else name+str(group(f))
                    u=r['applied'][key]
                    need(b['binding'][key]==u['sha'] and np.max(np.abs(u['mean_shift']))<2e-7,'candidate')
    need(n>0,'no batches')
    return dict(plan=ph,phase=phase,batch64=n,neural_calls=0,gs_calls=gs,wall_s=cost,
                max_restore=max(replay),probes=len(err),max_probe=max(err or [0.]),
                max_history_psnr_abs=max(history or [0.]),cameras=len(seen),ok=True)
def load_arrays(w,tag,f,b):
    fp=w/tag/(f+'.npz')
    need(sha(fp)==b['hash'],'changed NPZ')
    with np.load(fp,allow_pickle=False) as npz:data={k:npz[k] for k in npz.files}
    need(sig(data['pix'])==b['pix'] and sig(data['y'])==b['sampled'] and
        data['y'].shape==(b['n'],3) and data['pix'].shape==(b['n'],) and
        np.all(np.diff(data['pix'])>0) and data['pix'][0]>=0 and data['pix'][-1]<512*512,'pixels')
    return data
def fitted(repo,w,ph):
    d=repo/OUT;solutions={};inputs={}
    for s in SEEDS:
        tag='fit'+str(s)
        path=d/'jobs'/(tag+'.json')
        job=read(path);inputs[tag]=sha(path)
        m=np.asarray(job['grid']['mass'])
        need(m.shape==(K,3) and np.min(m)>=0 and np.allclose(m.sum(0),1),'basis mass')
        blocks={}
        for f in FIT:
            b=job['frames'][f];a=load_arrays(w,tag,f,b)
            if f in PILOT:equal(closure(a['y'],a['imgs'],a['probe'],m),b['closure'])
            blocks[f]=moments(a['y'],a['imgs'])
        solutions[str(s)]=fit_all(blocks,m)
    return dict(plan=ph,inputs=inputs,solutions=solutions,method='fixed HU diffuse, centered 3x3x3',
                full_training_allowed=False,quality_claim=False)
def frame_stats(x,y):
    need(x.shape==(2,len(y),3) and np.isfinite(x).all() and np.isfinite(y).all() and len(y)>0,'eval pixels')
    x=x.astype(float);y=y.astype(float)
    z=sc.metrics(x,y);r=x-y
    z.update(cross=float(np.mean(r[0]*r[1])),half_pair_mse=float(.5*np.mean((x[0]-x[1])**2)))
    need(abs(z['cross']+z['half_pair_mse']-np.mean(z['raw_mse']))<1e-9*max(1.,np.mean(z['raw_mse'])),'loss closure')
    return z
def pixels(repo,w):
    rows={}
    for s in SEEDS:
        tag='eval'+str(s);rows[tag]={}
        for f,b in read(repo/OUT/'jobs'/(tag+'.json'))['frames'].items():
            a=load_arrays(w,tag,f,b)
            rows[tag][f]={k:frame_stats(a[k],a['y']) for k in MODES}
    return rows
def paired(d,idx):
    need(d.shape in ((3,32,2),(3,32)) and np.isfinite(d).all(),'paired axes')
    v=d.mean(2) if d.ndim==3 else d
    a=v.mean(0)
    g=a.reshape(4,8)
    return dict(delta=float(a.mean()),ci=np.percentile(a[idx].mean(1),[2.5,97.5]).tolist(),
                seeds=v.mean(1).tolist(),draws=d.mean((0,1)).tolist() if d.ndim==3 else None,
                groups=g.mean(1).tolist(),positive=int((a>1e-6).sum()),negative=int((a<-1e-6).sum()),
                camera=dict(zip(VAL,a.tolist())),worst=VAL[int(a.argmin())],
                worst_delta=float(a.min()),loo_min=float(((a.sum()-a)/31).min()))
def classify(p,x):
    a=p['psnr'];b=x['psnr']
    gates=dict(fg=a['delta']>=.2 and a['ci'][0]>0 and a['loo_min']>0,
          consistent=min(a['seeds']+a['draws'])>0 and sum(q>0 for q in a['groups'])>=3 and min(a['groups'])>=-.1,
          mae=p['mae']['delta']<0,cross=p['cross']['delta']<0,
          transfer=b['delta']>0 and b['ci'][0]>0 and min(b['seeds'])>0 and
                   sum(q>0 for q in b['groups'])>=3 and min(b['groups'])>=-.1 and x['mae']['delta']<0)
    ok=all(gates.values())
    result='request_separate_xml_protocol' if ok else ('transfer_failed' if
        all(v for k,v in gates.items() if k!='transfer') else 'no_supported_material_gain')
    return dict(gates=gates,outcome=result,worthy_of_later_validation=ok,full_training_allowed=False,
         test_access_allowed=False,model_selected=False,quality_claim=False)
def score(rows):
    need(set(rows)=={'eval'+str(s) for s in SEEDS} and all(set(x)==set(VAL) for x in rows.values()),'eval set')
    idx=(np.random.default_rng(524).integers(0,8,(10000,4,8))+8*np.arange(4)[None,:,None]).reshape(-1,32)
    means={k:{} for k in MODES}
    contrasts={k:{} for k in ('P-I','X-I','P-X')}
    for metric in ('psnr','mae','raw_mse','cross','half_pair_mse'):
        t={}
        for k in MODES:
            t[k]=np.asarray([[rows['eval'+str(s)][f][k][metric] for f in VAL] for s in SEEDS],float)
            need(t[k].shape==((3,32) if metric in ('cross','half_pair_mse') else (3,32,2)),'metric axes')
            means[k][metric]=float(t[k].mean())
        for label,v in contrasts.items():
            a,b=label.split('-');v[metric]=paired(t[a]-t[b],idx)
    return dict(means=means,contrasts=contrasts,decision=classify(contrasts['P-I'],contrasts['X-I']))
def replay(repo,thin):
    d=repo/OUT
    m=read(d/'manifest524.json')
    need(m['assets_after'] and m['plan']==sha(d/'plan524.json') and
         m['lock']==sha(d/'coefficients524.lock.json'),'manifest')
    need(all(sha(d/f)==h for f,h in m['files'].items()),'changed results')
    p=read(d/'plan524.json')
    need(p['base']==BASE and p['previous']==PH and p['val']==VAL and p['fit']==FIT,'protocol')
    r=read(d/'rows524.json')
    equal(score(r),read(d/'scores524.json'))
    if not thin:
        w=Path(p['work'])
        for stage in ('pilot','fit','eval'):
            equal(checked(repo,w,m['plan'],stage,m['lock'] if stage=='eval' else None),read(d/(stage+'524.json')))
        equal(fitted(repo,w,m['plan']),read(d/'coefficients524.lock.json'))
        equal(pixels(repo,w),r)
    print('Replay OK',('thin' if thin else 'pixels + coefficients'),score(r)['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--thin',action='store_true')
    arg=p.parse_args()
    replay(arg.repo.resolve(),arg.thin)
