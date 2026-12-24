"""Read-only reconstruction at e3007ee. Requires NumPy and the archived lightweight JSON only."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent
BASE='e3007eede2266d56e8a20b5996140a32b93c9fe8'
SOURCE=Path('results/hotdog_groups_525')
OUT=Path('results/hotdog_budget_526')
MAN='bbb51b6232023f318a6f555e0eb54a0fe965cb3f4cfc09c6b33f8df87f089fd4'
PLAN='cac09d487eb84537281beeed0dd1d61e94e3291353374f22f912509127a4fb58'
LOCK='1d8d76a26f89c518f14b5547c5e8093289a9d8c3151d78cd23bc04e75c47224e'
SEEDS=[123,2027,3407]
FRAMES='0004 0011 0016 0023 0025 0032 0037 0044 0054 0061 0066 0073 0075 0082 0087 0094 0104 0111 0116 0123 0125 0132 0137 0144 0154 0161 0166 0173 0175 0182 0187 0194'.split()
TAGS=['eval'+str(s) for s in SEEDS]
TOKEN='1664ee80fa0dab7475d38f58cb63d8f7ae7b1ba30110519e0714dc826d4cace5'

def need(ok,msg):
    if not ok:raise ValueError(str(msg))
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as fd:
        for b in iter(lambda:fd.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(path,pin=None):
    data=Path(path).read_bytes()
    if pin is not None:need(pin in (digest(data),digest(data.replace(b'\r\n',b'\n'))),('SHA mismatch',path))
    return json.loads(data.decode('utf-8-sig'))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(x,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode('utf8')
    if p.exists():need(p.read_bytes()==b,('refuse overwrite',p))
    else:
        with p.open('xb') as f:f.write(b)
def equal(a,b,k=''):
    if isinstance(a,dict):
        need(isinstance(b,dict) and set(a)==set(b),k+' fields')
        for name,v in a.items():equal(v,b[name],k+'/'+name)
    elif isinstance(a,(list,tuple)):
        need(len(a)==len(b),k+' count')
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,k+'/'+str(i))
    elif isinstance(a,(float,np.floating)):
        need(np.isclose(a,b,atol=2e-11,rtol=1e-8),(k,a,b))
    else:need(a==b,(k,a,b))
def boot(seed=526,n=20000):
    return (np.random.default_rng(seed).integers(8,size=(n,4,8))+np.arange(4)[None,:,None]*8).reshape(n,32)
def signed(x,lower=False):
    x=np.asarray(x,float)
    need(x.shape==(32,) and np.isfinite(x).all(),'camera differences')
    u=-x if lower else x
    return dict(win=int((u>1e-6).sum()),tie=int((abs(u)<=1e-6).sum()),loss=int((u< -1e-6).sum()),
        best=FRAMES[u.argmax()],worst=FRAMES[u.argmin()],best_value=float(x[u.argmax()]),worst_value=float(x[u.argmin()]))
def describe(x,idx,lower=False):
    x=np.asarray(x,float)
    counts=signed(x,lower)
    leave=(x.sum()-x)/31.
    return dict(delta=float(x.mean()),ci=np.percentile(x[idx].mean(1),[2.5,97.5]).tolist(),
        groups=x.reshape(4,8).mean(1).tolist(),median=float(np.median(x)),loo=[float(leave.min()),float(leave.max())],**counts)
def load(repo):
    d=repo/SOURCE
    m=read(d/'manifest525.json',MAN)
    need(m['plan']==PLAN and m['lock']==LOCK and m['assets_after'] and len(m['files'])==19,'5.25 manifest')
    return {k:read(d/k,h) for k,h in m['files'].items()}
def audit(repo):
    doc=load(repo);p=doc['plan525.json'];score=doc['scores525.json'];rows=doc['rows525.json']
    need(p['val']==FRAMES and '0091' not in FRAMES and p['seeds']==SEEDS and p['primary_seeds']==SEEDS[1:]
         and p['validation_spp']==256 and not set(p['fit'])&set(FRAMES) and set(rows)==set(TAGS),'source split')
    need(doc['audit525.json']['contrasts']['P-I']['cross']['max_loo_remove']=='0091','old diagnostic')
    need(score['decision']['outcome']=='stop_group_gain' and
        {k for k,v in score['decision']['gates'].items() if not v}=={'increment','foreground'},'5.25 decision')
    jobs=0;calls=0;batches=0
    for tag in p['jobs']:
        q=doc['jobs/'+tag+'.json'];r=doc['process/'+tag+'.json']
        need(q['plan']==r['plan']==PLAN and r['exit_code']==0 and q['guard']['installed'] and
             q['guard']['mode']=='train' and not q['guard']['blocked'] and q['neural_calls']==0
             and q['token']==TOKEN and q['gs_calls']>0,('guard',tag))
        if tag in TAGS:
            need(q['lock']==LOCK and set(q['frames'])==set(rows[tag])==set(FRAMES),'tag/lock')
            for f in FRAMES:
                d=q['frames'][f];u=52520000+32*int(f)
                need(d['draws']==[u,u+16] and d['gs']['I']>0,'draw ids')
                ref=doc['jobs/eval123.json']['frames'][f]
                need(all(d[k]==ref[k] for k in ('gt','fg','bg','sensor','env','idx','index','n_fg','n_bg')),'frame pairing')
        jobs+=1;calls+=q['gs_calls'];batches+=q['n_batch64']
    need((jobs,calls,batches)==(5,1222400,4775),'totals')
    def mat(k,name,area='fg'):
        return np.array([[rows[t][f][area][k][name] for f in FRAMES] for t in TAGS],float)
    prev=boot(525,10000);contrasts={};tests=0
    for area in ('fg','bg'):
        for key in ('B-I','B-T','T-I'):
            left,right=key.split('-')
            for name in ('psnr','mae','raw_mse','cross','half','luma'):
                z=mat(left,name,area)-mat(right,name,area)
                if z.ndim==3:z=z.mean(axis=-1)
                x=z[1:].mean(0)
                ck=score['contrasts'][area][key][name]
                view=describe(x,prev,name in ('mae','raw_mse'))
                for k in ['delta','ci','loo','groups']:equal(view[k],ck[k],key+name)
                equal(x.tolist(),[ck['camera'][f] for f in FRAMES])
                if area=='fg' and name in ('mae','psnr'):contrasts[key+'_'+name]=view
                tests+=1
    m=mat('I','raw_mse');h=mat('I','half');c=mat('I','cross')
    e=m.mean(-1);fused=e-.5*h
    need(np.max(abs(c+h-e))<1e-10 and np.min(fused)>0,'linear closure')
    gain=10*np.log10(m).mean(-1)-10*np.log10(fused)
    main=gain[1:].mean(0)
    y=(1-mat('S','luma')/mat('I','luma'))[1:].mean(0)
    de=(mat('B','psnr')-mat('I','psnr'))[1:].mean((0,2))
    di=(mat('B','psnr')-mat('T','psnr'))[1:].mean((0,2))
    parts=[]
    for mask in (y<.01,(y>=.01)&(y<.5),y>=.5):
        parts.append(dict(n=int(mask.sum()),delta_BI=float(de[mask].mean()),delta_BT=float(di[mask].mean())))
    return dict(inputs=len(doc),prior_contrasts=tests,gs_calls=calls,batches=batches,
        paired=contrasts,descriptive_near_only=parts,prior0091_in_525=False,
        predicted_linear=dict(mean256=float(e[1:].mean()),mean512=float(fused[1:].mean()),
            relative_drop=float(1-fused[1:].mean()/e[1:].mean()),half_share=float(h[1:].sum()/e[1:].sum()),
            psnr256=float(-10*np.log10(m[1:]).mean()),psnr512=float(-10*np.log10(fused[1:]).mean()),
            seeds=gain.mean(1).tolist(),cameras=dict(zip(FRAMES,main.tolist())),
            contrast=describe(main,boot())))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    x=audit(ap.parse_args().repo.resolve());equal(x,read(HERE/'reference526.json'))
    print('Audit OK',x['inputs'],x['prior_contrasts'],x['predicted_linear']['contrast'])

