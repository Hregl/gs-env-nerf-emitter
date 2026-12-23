"""Read-only reconstruction of the 5.21 thin archive and optional pixel replay."""
from pathlib import Path
import sys, argparse
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Hotdog_5_21'))
import audit521 as prev
from audit521 import need,read,save,sha,sig,digest,TOKEN,FRAMES,SEEDS,OUT as OLD
import score521 as sc
BASE='b92a7c487c6e0a43259d9108be9d43abee100ad0'
PH='8bcc3f6fb621097793b9696159538009adf999214e6f5dd7f97a87064d3b8fca'
MAN='e61bffd38e581bffb662fd930cf95868f0b5a56feb1858b595172e6ff1e6f8ce'
OUT=Path('results/hotdog_scale_522')
def equal(a,b,path=''):
    if isinstance(a,dict):
        need(isinstance(b,dict) and set(a)==set(b),path)
        for k in a: equal(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        need(len(a)==len(b),path)
        for j,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'/'+str(j))
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        need(np.isclose(a,b,atol=1e-11,rtol=1e-8),(path,a,b))
    else:need(a==b,(path,a,b))
def project(rows):
    def avg(k):return np.asarray([r[k] for r in rows],float).mean(0)
    x,y,z=map(avg,('proj_L','proj_M','gt2'))
    ll,mm,c=map(avg,('LL','MM','cancel'))
    need(min(ll,mm,c,z.min())>1e-15,'projection denominator')
    a=x.sum(1);b=y.sum(1)
    gray=-(a@b[::-1])/(3*z.sum())
    rgb=-np.mean((x[0]*y[1]+x[1]*y[0])/z)
    return dict(C=float(c),C_gray=float(gray),C_rgb=float(rgb),gray_fraction=float(gray/c),
         rgb_fraction=float(rgb/c),extra_pp=float(100*(rgb-gray)/c),
         L=float(a.mean()/z.sum()),M=float(b.mean()/z.sum()),
         LL_gray_fraction=float(a.prod()/(3*z.sum()*ll)),MM_gray_fraction=float(b.prod()/(3*z.sum()*mm)),
         kappa=float(c/(ll+mm)),matched_db=float(avg('matched_psnr').mean()),
         D_error=float(abs(avg('D')-c-avg('gt_interaction'))))
def audit(repo,arrays=False):
    d=repo/OLD;ma=read(d/'manifest521.json',MAN)
    need(len(ma['files'])==41 and ma['assets_after'] and ma['plan']==PH,'manifest521')
    z={k:read(d/k,h) for k,h in ma['files'].items()}
    p=z['plan521.json'];r=z['scores521.json']
    need(p['frames']==FRAMES and p['seeds']==list(SEEDS) and p['controls']['n_changed']==4550 and
      r['n_images']==1152 and r['decision']['branch']=='global_rgb_component','protocol')
    for name in ['native521.py','audit521.py','score521.py','run521.py']:
        b=(repo/'Hotdog_5_21'/name).read_bytes()
        need(p['code']['package'][name] in [digest(b),digest(b.replace(b'\r\n',b'\n'))],name)
    res={}
    for g in 'JU':
        rr=[]
        for s in SEEDS:
            k=f'{s}_{g}';a=r['camera_rows'][k]
            need(len(a)==16,'rows')
            for l in 'JU':
                j=z[f'jobs/{k}_{l}.json']
                need((j['plan'],j['geometry'],j['seed'],j['lamp'])==(PH,g,s,l) and
                    list(j['frames'])==FRAMES and j['gs_calls']>0 and j['neural_calls']==0 and
                    j['n_renders']==96 and j['restored'] and j['token']==TOKEN and
                    j['guard']['mode']=='train' and not j['guard']['blocked'],'old job')
            equal(sc.summarize(a),r['groups'][g]['seeds'][str(s)])
            res[k]=project(a);rr.append(a)
        equal(sc.summarize([sc.combine(x) for x in zip(*rr)]),r['groups'][g]['pooled'])
        res[g]=project(sum(rr,[]))
        res[g]['old_rgb_per_seed']=r['groups'][g]['pooled']['global_fraction']
    equal(sc.decide(r['groups']),r['decision'])
    if arrays:
        work=Path(p['work'])
        need(sha(work/'plan521.json')==PH,'old work plan')
        equal(sc.score(repo,work,PH),r)
    return dict(files=len(z),jobs=12,images=1152,moments=res,decision=r['decision'],
                formal_process_s=read(d/'cost521.json')['by_kind']['jobs']['wall_s'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--repo',type=Path,default=Path('.'));a.add_argument('--arrays',action='store_true')
    args=a.parse_args();r=audit(args.repo.resolve(),args.arrays)
    equal(r,read(HERE/'reference522.json'))
    for g in 'JU':print(g,r['moments'][g])
    print('Audit OK',r['files'],r['images'],'pixels',args.arrays)
