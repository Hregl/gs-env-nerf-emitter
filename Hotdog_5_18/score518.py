"""Read only lightweight exports. HR is one fixed reference, not three retrained systems."""
import sys, argparse
from pathlib import Path
import numpy as np
from audit518 import SEEDS, ARMS, ENV, need, read, sha, ROOT, save
OLD=Path('results/hotdog_transfer_516r')
OUT=Path('results/hotdog_mask_518')
def modules(repo):
    sys.path.insert(0,str(repo/'Hotdog_5_16R'))
    import revision516 as rv
    need(Path(rv.__file__).resolve()==repo/'Hotdog_5_16R/revision516.py','revision module')
    sc,old=rv.scoring_modules(repo)
    return rv,sc,old
def get_hr(repo,plan,checks):
    rv,sc,old=modules(repo)
    r=repo/OLD
    ref=read(r/'hr516r.json','4e5d542571580144a6a6091b01201eda659d5c951ec5bb57943ec0b95dcdc579')
    known=read(ROOT/'hr518.json')
    need(len(known)==8 and ref['name']=='HR' and ref['fresh'] and ref['mi_updates']==320,'HR history')
    for key,expect in known.items(): read(r/key,expect)
    files={}
    z=rv.exports(r/'HR','N',ref,sc,old,plan['data'],checks,files,r)
    need(files.keys()==known.keys(),'HR export paths')
    need(abs(sc.absolute(z)['relight']['psnr']-31.417584260304768)<1e-8,'HR relight')
    return z
def verdict(comp,each,cost):
    r=comp['relight']
    p=r['psnr']
    criteria=dict(primary_delta=p['mean']>=.20,ci=p['ci'][0]>0,
        across_seeds=all(each[str(i)]['relight']['psnr']['mean']>0 for i in SEEDS),
        across_environments=all(p['by_env'][e]['mean']>0 for e in ENV))
    guards=dict(relight_mae=r['fg_srgb_mae']['mean']<=0,relight_lpips=r['lpips']['mean']<=0,
                novel_psnr=comp['novel']['psnr']['mean']>=-.10,hot_ratio=cost<=1.10)
    return dict(primary=criteria,guards=guards,primary_pass=all(criteria.values()),
                advance=all(criteria.values()) and all(guards.values()))
def compute(sc,ds,hr):
    avg={a:sc.average(ds[a]) for a in ARMS}
    systems={k:sc.absolute(v) for k,v in dict(avg,HR=hr).items()}
    pairs={str(s):sc.contrast(ds['HUM'][i],ds['HU0'][i]) for i,s in enumerate(SEEDS)}
    pooled=sc.contrast(avg['HUM'],avg['HU0'])
    ratio=systems['HUM']['hot_s']/systems['HU0']['hot_s']
    return dict(systems=systems,by_seed=pairs,pooled=pooled,hot_ratio=ratio,
        vs_archived_HR={a:sc.contrast(avg[a],hr) for a in ARMS},
        historical_time_ratio={a:systems['HR']['hot_s']/systems[a]['hot_s'] for a in ARMS},
        verdict=verdict(pooled,pairs,ratio),
        scope='HUM-HU0. XML macro. Fixed 3 training seeds and 3 environments. 20 camera clusters. RNG 515. HR historical, one seed, previously seen cameras. Not a new scene.')
def score(repo,work,plan,frozen):
    rv,sc,old=modules(repo)
    root=work/'evidence'
    checks,files={},{}
    lights=read(repo/OLD/'lights516.json','5fd341c2aba89d9839b1b7f7266a194794f2d87dcc7644ae41855a042f2583c9')
    ds={a:[] for a in ARMS}
    linking={}
    ids=set()
    for a in ARMS:
        ep=read(root/a/'endpoints516.json',frozen['endpoints'][a])
        need(ep['verification']['plan518']==frozen['plan'],'plan mismatch')
        for s in SEEDS:
            rec=ep['seeds'][str(s)]
            need(rec['paired_steps_verified'] and rec['updates']=={'SU':320} and
                 rec['schedule_sha256']==sc.schedule_hash(s),'schedule')
            k=(rec['u0'],rec['u0_sidecar_sha256'])
            need(linking.setdefault(s,k)==k,'broken pairing')
            t=rec['locks']['SU']
            need(t['light']==lights['SU'] and t['direction']==lights['direction'] and
                 t['checkpoint'] not in ids,'bad lock')
            ids.add(t['checkpoint'])
            ds[a].append(rv.exports(root/a/f's{s}','SU',rec,sc,old,plan['data'],checks,files,root))
    need(len(set(linking.values()))==3 and len(files)==48,'training seeds or credentials')
    hr=get_hr(repo,plan,checks)
    result=compute(sc,ds,hr)
    result.update(files=files,records=600,credentials=24,plan=frozen['plan'])
    proof=frozen['proof']
    result['mechanism']={str(s):{k:proof[f'HUM_{s}'][k]-proof[f'HU0_{s}'][k] for k in ('iou60','alpha_mae60')} for s in SEEDS}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    a=p.parse_args()
    repo=a.repo.resolve()
    r=repo/OUT
    frozen=read(r/'frozen518.json')
    read(r/'plan518.json',frozen['plan'])
    read(r/'probe518.json',frozen['probe'])
    out=score(repo,r,read(repo/OLD/'plan516r.json'),frozen)
    stored=read(r/'scores518.json')
    for z in (out,stored): z.pop('files')
    need(stored==out,'scores drift')
    print('Recheck OK',out['verdict'])
