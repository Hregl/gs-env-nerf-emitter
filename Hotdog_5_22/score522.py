"""Hold-out calibration, diagnostics and replay. NumPy only, no new training."""
from pathlib import Path
import argparse
import numpy as np
from audit522 import OLD,OUT,PH,need,read,save,sha,sig,FRAMES,SEEDS,sc,equal,audit
import scale522 as k
KEYS=('im_0','im_J','im_U','bg')
def inputs(repo,work,old,s,g,f,bg):
    arrays=[]
    for d,p,l in [(OLD,old,'J'),(OLD,old,'U'),(OUT,work,'U')]:
        key=f'{s}_{g}_{l}'
        z=read(repo/d/'jobs'/(key+'.json'))
        rec=z['frames'][f]
        fp=p/'jobs'/key/(f+'.npz')
        need(sha(fp)==rec['hash'],'pixel digest')
        with np.load(fp,allow_pickle=False) as data:
            names=['bg','bg_y','bg_pix']
            if not bg:names+=['im_0','im_J','im_U','pix','y']
            a={n:data[n] for n in names}
        for n,h in [('bg_y','bg_gt'),('bg_pix','bg'),('y','gt'),('pix','pix')]:
            if n in a:need(sig(a[n])==rec['pair'][h],('pixel axis',key,f,n))
        if arrays:
            for n in names:
                if n not in KEYS:need(np.array_equal(arrays[0][n],a[n]),'nonidentical GT or pixel axis')
        arrays.append({n:v.astype(float) for n,v in a.items()})
    return arrays
def calibrations(measured):
    c=k.counts()
    gains={};info={}
    for arm in k.ARMS:
        stats=np.asarray(measured['all' if arm.startswith('all') else 'shell'])
        need(stats.shape==(16,2,3,3),'background moments')
        gains[arm],info[arm],gains[arm+'_tied']=k.calibrate(stats,c,arm,True)
    return gains,info
def fit(repo,work,old):
    # Only requests background arrays. Never score an endpoint or a foreground cell here.
    m={'shell':[],'all':[]}
    for f in FRAMES:
        a={'shell':[],'all':[]}
        for s in SEEDS:
            for g in k.L:
                j,u,n=inputs(repo,work,old,s,g,f,True)
                for scope in a:
                    a[scope].append(k.bg_stats({'J':j['bg'],'U':u['bg']},n['bg'],n['bg_y'],scope=='all'))
        for scope in a:m[scope].append(np.mean(a[scope],axis=0).tolist())
    gains,info=calibrations(m)
    return dict(frames=FRAMES,stats=m,coefficients=info),gains
def summarize_terms(rows):
    # No fixed-fit CIs for calibrated effects. Bootstrap with refitting is in k.transfer.
    def brief(a):
        v=sc.summarize(a,ci=False)
        return {key:v[key] for key in ('LL','MM','cancel','kappa','matched','matched_by_draw',
          'gain_component','remaining_component','together','interaction','D','light_on_J',
          'light_on_U','native_light','self_energy','background_psnr_delta','means')}
    return brief([sc.combine(rr) for rr in zip(*rows)])
def results(mats,gains,c):
    rep={}
    for arm in k.ARMS:
        rep[arm]={}
        for g in k.L:
            mm=np.array(mats['all' if arm.startswith('all') else 'shell'][g])
            need(mm.shape==(3,16,3,4,4),'foreground moments')
            tied=gains[arm+'_tied']
            by={str(s):k.transfer(xx,c[:1],gains[arm][:1],tied[:1]) for s,xx in zip(SEEDS,mm)}
            rep[arm][g]=dict(pooled=k.transfer(mm.mean(0),c,gains[arm],tied),seeds=by,
                 seeds_positive=all(z['LL'][1]<min(z['LL'][0],z['tied_LL']) for z in by.values()))
    return rep
def evaluate(repo,work,old,locked,gains):
    oldscores=read(repo/OLD/'scores521.json')
    mats={scope:{g:[] for g in k.L} for scope in ('shell','all')}
    baselines={};scores={};camera={}
    for g in k.L:
        all_seeds={a:[] for a in k.ARMS}
        for s in SEEDS:
            rows={a:[] for a in k.ARMS}
            for m in mats.values():m[g].append([])
            for i,f in enumerate(FRAMES):
                j,u,n=inputs(repo,work,old,s,g,f,False)
                key=f'{s}_{g}';y=j['y'];by=j['bg_y']
                cells={l+m:q['im_'+m] for l,q in zip(k.L,[j,u]) for m in sc.MATS}
                near={m:n['im_'+m] for m in sc.MATS}
                ref=oldscores['camera_rows'][key][i]
                base=sc.terms(cells,y,g)
                base['background']={l:sc.metrics(q['bg'],by) for l,q in zip(k.L,[j,u])}
                equal(base,ref)
                for scope in mats:
                    m=k.matrix(cells,near,y,scope=='all')
                    mats[scope][g][-1].append(m.tolist())
                    equal(float(m[:,0,0].mean()),base['LL'])
                for arm in k.ARMS:
                    a=gains[arm][0,i//4]
                    whole=arm.startswith('all')
                    t=sc.terms(k.adj(cells,near,a,whole),y,g)
                    t['background']={l:sc.metrics(k.change(q['bg'],n['bg'],a[h],whole),by) for h,(l,q) in enumerate(zip(k.L,[j,u]))}
                    rows[arm].append(t)
            for a in k.ARMS:
                all_seeds[a].append(rows[a])
                camera.setdefault(a,{})[key]=[dict(frame=f,matched=r['matched_psnr'],
                    light_on_J=r['light_on_J'],light_on_U=r['light_on_U'],LL=r['LL'],MM=r['MM'],
                    C=r['cancel'],bg={l:r['background'][l]['psnr'] for l in k.L},
                    native={l:r['cells'][l+'0']['psnr'] for l in k.L}) for f,r in zip(FRAMES,rows[a])]
        baselines[g]=summarize_terms([oldscores['camera_rows'][f'{s}_{g}'] for s in SEEDS])
        scores[g]={a:summarize_terms(all_seeds[a]) for a in k.ARMS}
    fg=results(mats,gains,k.counts())
    for g in k.L:
        for a in k.ARMS:
            equal(fg[a][g]['pooled']['LL'],[baselines[g]['LL'],scores[g][a]['LL']])
    return dict(foreground=fg,baseline=baselines,calibrated=scores,decision=k.decision(locked['coefficients'],fg)),mats,camera
def analyze(repo,work,old,ph,replay=False):
    d=repo/OUT
    def store(name,v):
        if replay:equal(v,read(d/name))
        else:save(d/name,v)
    locked,gains=fit(repo,work,old)
    locked.update(plan=ph,primary=k.PRIMARY)
    store('gains522.json',locked)
    if not replay:
        save(work/'gains522.json',locked)
    need(sha(work/'gains522.json')==sha(d/'gains522.json'),'gain lock')
    result,m,camera=evaluate(repo,work,old,locked,gains)
    result.update(plan=ph,gain_lock=sha(d/'gains522.json'))
    store('moments522.json',m);store('camera522.json',camera);store('scores522.json',result)
    return result
def thin(repo):
    d=repo/OUT
    if (d/'manifest522.json').exists():
        man=read(d/'manifest522.json')
        need(man['assets_after'] and man['plan']==sha(d/'plan522.json'),'final manifest')
        for f,h0 in man['files'].items():read(d/f,h0)
    p=read(d/'plan522.json')
    h=sha(d/'plan522.json')
    b=read(d/'gains522.json');z=read(d/'scores522.json')
    need(p['frames']==b['frames']==FRAMES and z['plan']==h==b['plan'] and
         z['gain_lock']==sha(d/'gains522.json'),'locks')
    g,r=calibrations(b['stats']);equal(r,b['coefficients'])
    fg=results(read(d/'moments522.json'),g,k.counts())
    equal(fg,z['foreground']);equal(k.decision(r,fg),z['decision'])
    return z['decision']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--thin',action='store_true')
    a=p.parse_args();repo=a.repo.resolve()
    if not a.thin:
        import run522
        h,w,o=run522.locked(repo,offline=True)
        run522.validate(repo,w,o,h,False);run522.validate(repo,w,o,h,True)
        analyze(repo,w,o,h,True)
    print('Thin replay OK' if a.thin else 'Pixel and moment replay OK',thin(repo))
