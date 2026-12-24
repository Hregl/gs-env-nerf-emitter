"""Offline cached HU study. The only GPU operation is RGB OptiX denoising."""
import argparse,datetime,platform,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from audit526 import (HERE,SOURCE,BASE,OUT,MAN,PLAN,TAGS,FRAMES,SEEDS,need,read,save,sha,equal,audit,load)
from metrics526 import valid,average,inputs,analyze,endpoint_pair,summarize,decision,LIMITS

def package():
    files={}
    for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h,k=line.split('  ')
        need(Path(k).name==k and k not in files and sha(HERE/k)==h,('package',k))
        files[k]=h
    need(set(files)=={p.name for p in HERE.iterdir() if p.suffix in ('.py','.md','.json')},'package list')
    return files
def head(repo):
    return subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def index(doc,root):
    res={}
    for t in TAGS:
        for f in FRAMES:
            k=t+'/'+f+'.npz'
            path=root/k
            need(path.resolve()==path and path.is_file() and sha(path)==doc['jobs/'+t+'.json']['frames'][f]['hash'],
                 ('missing or changed original cache',path))
            res[k]=sha_from_frame(doc,t,f)
    return res
def sha_from_frame(doc,t,f):return doc['jobs/'+t+'.json']['frames'][f]['hash']
def plan(repo,work):
    need(head(repo)==BASE and repo==HERE.parent,'baseline or folder')
    hashes=package();doc=load(repo)
    a=audit(repo);equal(a,read(HERE/'reference526.json'))
    root=Path(doc['plan525.json']['work']).resolve()
    need(root.is_dir() and all(work!=p and p not in work.parents and work not in p.parents for p in [repo,root]),
         'dedicated scratch directory required')
    d=repo/OUT
    need(all(not k.exists() or not any(k.iterdir()) for k in [work,d]),'new plan requires clean folders')
    ids=index(doc,root)
    work.mkdir(exist_ok=True,parents=True)
    need(shutil.disk_usage(work).free>2*2**30,'2 GiB temporary headroom')
    record=dict(utc=now(),base=BASE,old=MAN,previous=PLAN,work=str(work),source=str(root),
        files=ids,package=hashes,seeds=SEEDS,primary_seeds=SEEDS[1:],frames=FRAMES,protocol='RUN_5_26.md',
        software=[sys.version,platform.platform(),np.__version__],limits=LIMITS,bootstrap=[526,20000],
        primary='foreground sRGB PSNR: D((I0+I1)/2) minus the mean of the two D(Ij) scores',
        inference='train subset diagnostic only',test_access_allowed=False,full_training_allowed=False,
        quality_claim=False,model_selected=False,xml_allowed=False,new_renders=0)
    save(d/'audit526.json',a)
    save(d/'plan526.json',record);save(work/'plan526.json',record)
    print('Locked',sha(d/'plan526.json'),len(ids),'files')
def locked(repo):
    d=repo/OUT
    p=read(d/'plan526.json');h=sha(d/'plan526.json')
    src=Path(p['source']);work=Path(p['work'])
    doc=load(repo)
    need(h==sha(work/'plan526.json') and p['old']==MAN and p['previous']==PLAN and p['package']==package() and
        p['base']==head(repo)==BASE and repo==HERE.parent and p['limits']==LIMITS and p['frames']==FRAMES and
        src==Path(doc['plan525.json']['work']).resolve() and p['seeds']==SEEDS and p['primary_seeds']==SEEDS[1:]
        and not any(p[k] for k in ['test_access_allowed','full_training_allowed','quality_claim','model_selected',
        'xml_allowed','new_renders']),'plan drift')
    need(p['files']=={t+'/'+f+'.npz':sha_from_frame(doc,t,f) for t in TAGS for f in FRAMES},'cache list')
    equal(audit(repo),read(d/'audit526.json'))
    return d,work,src,h,doc

def read_cache(root,doc,t,f,shape=(512,512)):
    need(t in TAGS and f in FRAMES,'outside sealed 5.25 training cache list')
    fp=root/t/(f+'.npz')
    q=doc['jobs/'+t+'.json']['frames'][f]
    need(fp.resolve()==fp and sha(fp)==q['hash'],('source hash',t,f))
    with np.load(fp,allow_pickle=False) as z:
        need(len(z.files)==7 and set(z.files)=={'I','B','T','S','fg','bg','gt'},'source names')
        x={k:z[k] for k in ('I','S','gt','fg','bg')}
    valid(x,q,shape)
    return x

class Plain:
    def __init__(self):
        import torch
        import mitsuba as mi
        mi.set_variant('cuda_ad_rgb')
        import drjit as dr
        self.mi=mi;self.dr=dr;self.torch=torch
        self.denoise=mi.OptixDenoiser(input_size=(512,512))
        self.info=dict(device=torch.cuda.get_device_name(0),backend=mi.variant(),
            mi=str(getattr(mi,'__version__','?')),drjit=str(getattr(dr,'__version__','?')),
            torch=str(torch.__version__),input='512x512 RGB float32 linear HDR, full frame, no AOVs')
    def __call__(self,x):
        inputs(x)
        a=self.mi.TensorXf(np.array(x,dtype='f4',order='C',copy=True))
        y=self.denoise(a)
        self.dr.eval(y)
        self.torch.cuda.synchronize()
        r=np.asarray(y,dtype='f4').copy()
        inputs(r)
        return r

def triplet(i,op,repeat):
    merged=average(i).astype('f4')
    v=np.stack([op(i[0].copy()),op(i[1].copy()),op(merged.copy())])
    need(v.shape==(3,)+i.shape[1:] and v.dtype==np.float32 and np.isfinite(v).all(),'full-frame denoiser')
    error=None
    if repeat:
        u=op(i[0].copy())
        error=float(np.mean(abs(u.astype(float)-v[0]))/max(1e-12,np.mean(abs(v[0].astype(float)))))
        need(error<=1e-5,('unrepeatable denoiser',error))
    return v,error

def walk(root,doc,den_loader=None,shape=(512,512)):
    den=den_loader is not None
    rows={t:{} for t in TAGS};paired={}
    for f in FRAMES:
        r=[];keys=None
        for t in TAGS:
            z=read_cache(root,doc,t,f,shape)
            ref=doc['jobs/'+t+'.json']['frames'][f]
            current=[ref[k] for k in ('gt','fg','bg','sensor','env','draws')]
            if keys is None:keys=current
            need(keys==current,'pairing changed')
            v=den_loader(t,f,z['I']) if den else None
            if den:need(v is not None,'OptiX unavailable')
            row,err=analyze(z,doc['rows525.json'][t][f],v)
            rows[t][f]=row
            if t!=TAGS[0]:r.append(err)
        paired[f]=endpoint_pair(*r)
    return dict(rows=rows,paired=paired),summarize(rows,paired,den)

def check_raw(stats,ref):
    fg=stats['areas']['fg'];g=ref['predicted_linear'];r=fg['linear_psnr']
    equal(fg['linear_mse']['merged'],g['mean512'])
    equal(fg['linear_mse']['single'],g['mean256'])
    equal(r['delta']['camera'],g['cameras'])
    equal(r['delta']['ci'],g['contrast']['ci'])
    need(r['delta']['win']==32,'archived linear prediction')
def run_raw(repo):
    d,w,root,h,doc=locked(repo)
    st=time.monotonic()
    a,s=walk(root,doc)
    check_raw(s,read(d/'audit526.json'))
    save(d/'raw_rows526.json',a);save(d/'raw526.json',s)
    print('Raw OK',s['areas']['fg']['psnr']['delta']['delta'],'seconds',round(time.monotonic()-st,2))

def denoise(repo):
    d,w,src,h,doc=locked(repo)
    s=read(d/'raw526.json');r=read(d/'raw_rows526.json')
    equal(summarize(r['rows'],r['paired'],False),s)
    check_raw(s,read(d/'audit526.json'))
    need(not (d/'manifest526.json').exists() and not (w/'den').exists(),'keep prior attempt and inspect')
    need(shutil.disk_usage(w).free>2*2**30,'free space')
    start=now();st=time.monotonic()
    op=Plain()
    hashes={};rep={};elapsed=[]
    def loader(t,f,i):
        before=time.monotonic()
        a,err=triplet(i,op,f==FRAMES[0])
        elapsed.append(time.monotonic()-before)
        if err is not None:rep[t]=err
        k=t+'/'+f+'.npy';fp=w/'den'/k
        fp.parent.mkdir(parents=True,exist_ok=True)
        with fp.open('xb') as fd:np.save(fd,a,allow_pickle=False)
        hashes[k]=sha(fp)
        if len(hashes)%12==0:print('Denoised',len(hashes),flush=True)
        return a
    rows,ds=walk(src,doc,loader)
    need(len(hashes)==96 and len(rep)==3,'denoised inventory')
    v=decision(s,ds)
    save(d/'den_rows526.json',rows);save(d/'den526.json',ds);save(d/'decision526.json',v)
    save(d/'den_index526.json',dict(plan=h,hashes=hashes,repeats=rep,versions=op.info,
         calls=291,re_rendered=0,start=start,end=now(),wall_s=time.monotonic()-st,
         tensor_and_optix_seconds=sum(elapsed),bytes=sum((w/'den'/k).stat().st_size for k in hashes)))
    need(locked(repo)[3]==h,'postflight')
    files={k:sha(d/k) for k in FILES}
    save(d/'manifest526.json',dict(plan=h,files=files,old=MAN))
    print('Recorded',v)
FILES=['plan526.json','audit526.json','raw_rows526.json','raw526.json','den_rows526.json',
       'den526.json','decision526.json','den_index526.json']
def replay(repo,thin=False):
    d=repo/OUT
    m=read(d/'manifest526.json')
    need(set(m['files'])==set(FILES) and m['old']==MAN and m['plan']==m['files']['plan526.json'],'manifest')
    a={k:read(d/k,v) for k,v in m['files'].items()}
    plan=a['plan526.json']
    need(plan['base']==BASE and plan['old']==MAN and plan['limits']==LIMITS and plan['frames']==FRAMES,'plan')
    for k,pin in plan['package'].items():
        need(k==Path(k).name and sha(HERE/k)==pin,('package file',k))
    equal(audit(repo),a['audit526.json'])
    idx=a['den_index526.json']
    need(idx['plan']==m['plan'] and idx['calls']==291 and idx['re_rendered']==0 and
         set(idx['hashes'])=={t+'/'+f+'.npy' for t in TAGS for f in FRAMES} and
         set(idx['repeats'])==set(TAGS) and max(idx['repeats'].values())<=1e-5,'den index')
    for k in ('raw','den'):
        rows=a[k+'_rows526.json']
        equal(summarize(rows['rows'],rows['paired'],k=='den'),a[k+'526.json'])
    check_raw(a['raw526.json'],a['audit526.json'])
    equal(decision(a['raw526.json'],a['den526.json']),a['decision526.json'])
    if not thin:
        d,w,src,h,doc=locked(repo)
        def stored(t,f,i):
            k=t+'/'+f+'.npy'
            path=w/'den'/k
            need(sha(path)==idx['hashes'][k],('OptiX output changed',k))
            return np.load(path,allow_pickle=False)
        for k,fn in [('raw',None),('den',stored)]:
            rows,stat=walk(src,doc,fn)
            equal(rows,a[k+'_rows526.json']);equal(stat,a[k+'526.json'])
    print('Replay OK','thin' if thin else 'full pixels',a['decision526.json']['outcome'])
    return a
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['plan','raw','optix','replay'])
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--work',type=Path,default=Path('E:/projPaperNew_526'))
    ap.add_argument('--thin',action='store_true')
    opt=ap.parse_args();repo=opt.repo.resolve()
    need(not opt.thin or opt.stage=='replay','--thin for replay only')
    if opt.stage=='plan':plan(repo,opt.work.resolve())
    elif opt.stage=='raw':run_raw(repo)
    elif opt.stage=='optix':denoise(repo)
    else:replay(repo,opt.thin)

