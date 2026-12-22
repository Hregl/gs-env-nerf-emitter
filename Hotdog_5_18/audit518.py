"""Independent paired, block-resampled check from archived per-frame exports."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np

BASE='42a19de8386a922233ec2d95ad1fb1f40a15e0b4'
ARCH=Path('results/hotdog_attribution_517')
ROOT=Path(__file__).resolve().parent
ENV=('lythwood','ballroom','cathedral_prerotate')
MET=('psnr','ssim','lpips','fg_srgb_mae')
SEEDS=(5181,5182,5183)
ARMS=('HU0','HUM')
REL=tuple(f'{i:04}' for i in range(20))
NOV=tuple(f'{i:04}' for i in range(9,190,10))+('0198',)
TRAIN=tuple(f'{i:04}' for i in range(200) if f'{i:04}' not in NOV)
def need(flag,why):
    if not flag: raise ValueError(str(why))
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def read(p,expect=None):
    b=Path(p).read_bytes()
    if expect is not None:
        need(expect in (digest(b),digest(b.replace(b'\r\n',b'\n'))),f'hash {p}')
    return json.loads(b.decode('utf-8-sig'))
def save(p,x):
    p=Path(p)
    b=(json.dumps(x,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode()
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists(): need(p.read_bytes()==b,'refusing overwrite '+str(p))
    else:
        with p.open('xb') as f: f.write(b)
def summary(v,ix):
    v=np.asarray(v,float)
    need(v.shape==(20,) and np.isfinite(v).all(),'bad camera vector')
    return dict(mean=float(v.mean()),ci=np.percentile(v[ix].mean(1),[2.5,97.5]).tolist(),
                positive=int((v>0).sum()),negative=int((v<0).sum()),per_camera=v.tolist())
def audit(repo):
    repo=Path(repo)
    m=read(repo/ARCH/'manifest517.json','8abecaea7513b207fd187d4a636dd75421aeb1084c9664b4d1a4210ba046c6d4')
    read(repo/ARCH/'plan517.json','261c06bf4cb829ccbb28c8fa36396833efcbddf9cfa4cec563992720a87e51a4')
    tab={x['path']:x['sha256'] for x in m['evidence']}
    a=read(repo/ARCH/'attribution517.json',m['attribution_sha256'])
    need(a['interpretation']=='mixed_or_uncertain','decision')
    cache={}
    def load(s,c,e):
        k=ARCH/'jobs'/f's{123 if c=="R0" else s}'/c/e/'export'/e/('N.json' if c in ('R0','RU','RR') else 'SU.json')
        if k not in cache:
            b=read(repo/k,tab[k.as_posix()])
            need(b['mode']==e and b['step']==2319 and b['effective_spp']==512,k)
            rows=sorted(b['rows'],key=lambda r:r['frame'])
            need([(r['frame'],r['seed']) for r in rows]==[(f,0) for f in REL],k)
            cache[k]=np.asarray([[r[y] for y in MET] for r in rows],float)
        return cache[k]
    cells=['UU','UR','RU','RR','U0','R0']
    q=np.array([[[load(s,c,e) for e in ENV] for s in (123,2027,3407)] for c in cells])
    need(len(cache)==48 and q.shape==(6,3,3,20,4) and np.isfinite(q).all(),'job layout')
    q=np.concatenate((q*[1,1,-1,-1],-10.**(-q[...,:1]/10)),axis=-1)
    u,m,g,r,u0,r0=q
    t=dict(M_on_U=m-u,M_on_R=r-g,G_on_U=g-u,G_on_R=r-m,interaction=r-g-m+u,
           gap=r-u,material=(r-u+m-g)/2,geometry=(r-u+g-m)/2,M_minus_G=m-g,
           native_gap=r0-u0,closure_bias=r-u-r0+u0)
    need(np.max(abs((t['geometry']-t['material'])-(g-m)))<1e-10,'G-M identity')
    need(np.max(abs(t['M_on_U']+t['G_on_U']+t['interaction']-t['gap']))<1e-10,'simple effects')
    ix=np.random.default_rng(517).integers(20,size=(20000,20))
    out={}
    n=0
    for i,j in enumerate((*MET,'negative_MSE_from_PSNR')):
        out[j]={}
        for k,x in dict(t,G_minus_M=g-m).items():
            y=x[...,i]
            z=summary(y.mean((0,1)),ix)
            z.update(by_env=y.mean((0,2)).tolist(),by_seed=y.mean((1,2)).tolist())
            if k!='G_minus_M' and not (i==4 and k in ['native_gap','closure_bias']):
                ref=a['metrics'][j][k]
                for name,val in z.items():
                    need(np.allclose(val,ref[name],rtol=0,atol=1e-10),(j,k,name))
                n+=1
            out[j][k]=z
    return dict(n_exports=len(cache),records=len(cache)*20,validated=n,metrics=out,
                note='positive = improvement, including MAE and LPIPS reductions; one HR')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',default='.')
    p.add_argument('--out')
    a=p.parse_args()
    x=audit(a.repo)
    print(x['records'],x['validated'])
    for k,v in x['metrics'].items():
        t=v['G_minus_M']
        print(k,'G - M',t['mean'],t['ci'],t['positive'],'env',t['by_env'])
    if a.out: save(a.out,x)
