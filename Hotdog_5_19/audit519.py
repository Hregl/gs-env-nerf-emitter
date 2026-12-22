"""Rebuild all paired 5.18 metrics from the 600 exports and eight HR files."""
from pathlib import Path
import json, hashlib, argparse
import numpy as np
BASE='cdc82655091f8959de103b436ba4f84e14dc384e'
SEEDS=(5181,5182,5183)
XML=('lythwood','ballroom','cathedral_prerotate')
TEST=[f'{v:04d}' for v in range(9,190,10)]+['0198']
TRAIN=sorted(set(f'{v:04d}' for v in range(200))-set(TEST))
REL=[f'{v:04d}' for v in range(20)]
MET=('psnr','ssim','lpips','fg_srgb_mae')
PRE=Path('results/hotdog_mask_518')
OLD=Path('results/hotdog_transfer_516r')
HERE=Path(__file__).resolve().parent
OUT=Path('results/hotdog_guiding_519')
def require(x,why):
    if not x:raise ValueError(str(why))
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p,h=None):
    b=Path(p).read_bytes()
    if h: require(h in (digest(b),digest(b.replace(b'\r\n',b'\n'))),('hash',p))
    return json.loads(b.decode('utf-8-sig'))
def save(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
    if p.exists():require(p.read_bytes()==b,('no overwrite',p))
    else:
        with p.open('xb') as f:f.write(b)
def metric(x,nov,lower):
    r=np.random.default_rng(515)
    ix=(r.integers(5,size=(20000,4,5))+5*np.arange(4)[None,:,None]).reshape(-1,20) if nov else r.integers(20,size=(20000,20))
    v=np.asarray(x,float)
    require(v.shape==(20,) and np.isfinite(v).all(),'camera means')
    return dict(mean=float(v.mean()),ci=np.percentile(v[ix].mean(1),[2.5,97.5]).tolist(),
                wins=int(((-v if lower else v)>0).sum()),by_view=v.tolist())
def audit(repo):
    d=repo/PRE
    s=read(d/'scores518.json','ecd5b81e3ab800e46fc44cfedfd494e48070074af2f0292cc39ec88e05134d33')
    p=read(d/'probe518.json','da368c7ee7efcda1e7b4f278b36d12c88c27ac7c1ea5a4c2823c607b35bd9e7d')
    m=read(d/'manifest518.json')
    locks=read(d/'frozen518.json','0bca8983fa9f184f0026551dd1dabd1710e85cd8eb66553a2f138eeefa775c36')
    require(m['scores']==sha(d/'scores518.json') or m['scores']=='ecd5b81e3ab800e46fc44cfedfd494e48070074af2f0292cc39ec88e05134d33','scores')
    hs=read(repo/'Hotdog_5_18/hr518.json')
    n=0
    table={}
    for a in ['HU0','HUM','HR']:
        hr=a=='HR'
        e=read(repo/OLD/'hr516r.json','4e5d542571580144a6a6091b01201eda659d5c951ec5bb57943ec0b95dcdc579') if hr else read(d/'evidence'/a/'endpoints516.json',locks['endpoints'][a])
        for t in [0] if hr else SEEDS:
            k='N' if hr else 'SU'
            ref=e['locks'][k] if hr else e['seeds'][str(t)]['locks'][k]
            g=Path('HR') if hr else Path(a)/f's{t}'
            def take(path):
                if hr:return read(repo/OLD/path,hs[path.as_posix()])
                j=path.as_posix()
                require(s['files'][j]==m['evidence']['evidence/'+j],j)
                return read(d/'evidence'/path,s['files'][j])
            for task in ('novel',*XML):
                v=task=='novel'
                data=take(g/'export'/task/(k+'.json'))
                cred=take(g/('novel' if v else 'relight')/'credentials'/('credentials_'+('' if v else task+'_')+k+'.json'))
                require(data['checkpoint_sha256']==cred['checkpoint_sha256']==ref['checkpoint'] and
                        data['source_config_sha256']==cred['source_config_sha256']==ref['config'] and
                        cred['guard']['blocked']==[] and data['step']==2319 and data['spp' if v else 'effective_spp']==(256 if v else 512),'binding')
                rows=sorted(data['rows'],key=lambda z:(z['frame'],z['seed']))
                require([(x['frame'],x['seed']) for x in rows]==[(i,j) for i in (TEST if v else REL) for j in ((0,1000) if v else (0,))],'rows')
                z=np.array([[x[l] for l in (MET+('raw_psnr',) if v else MET)] for x in rows],float)
                table[a,t,task]=z.reshape(20,-1,z.shape[-1]).mean(1)
                if not hr:n+=len(rows)
    require(n==600 and len(s['files'])==48,'exports')
    out={}
    for left,right in [('HUM','HU0'),('HU0','HR'),('HUM','HR')]:
        cmp=s['pooled'] if right=='HU0' else s['vs_archived_HR'][left]
        z=out[left+'-'+right]={}
        for typ in ['novel','relight']:
            nov=typ=='novel'
            x=np.array([[table[left,t,a]-table[right,0 if right=='HR' else t,a] for a in (['novel'] if nov else XML)] for t in SEEDS])
            z[typ]={}
            for i,key in enumerate(MET+(('raw_psnr',) if nov else ())):
                w=metric(x[...,i].mean((0,1)),nov,key in MET[2:])
                for l,val in w.items():
                    require(np.allclose(cmp[typ][key][l],val,rtol=0,atol=1e-9),(left,right,typ,key,l))
                z[typ][key]=w
            z[typ]['psnr']['by_seed_env']=x[...,0].mean(2).tolist()
    return dict(records=n,credentials=24,HR_records=100,verified_metrics=27,contrasts=out,
                repeat=p['rgb_check'],sdf=p['sdf'],rho=p['rho'],verdict=s['verdict'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=audit(args.repo)
    print(out['records'],out['verified_metrics'],out['verdict'])
    for name,t in out['contrasts'].items():
        print(name,{k:(v['psnr']['mean'],v['psnr']['wins']) for k,v in t.items()})
    if args.out:save(args.out,out)
