"""Read-only CPU replay for §5.15 and the archived Hotdog reference. No image access."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
BASE='793629e8c1cbb2491743e77f03a47706a26ee1a3'
HN='a7aec3bc99cf9ccd953a2d55ce530c51b377ebbb4ce21c358cd87066359c5ad9'
CONFIG='9c9741704f739896b4b43621aff0782a1a585fc72b54466f7124bda21ba4840c'
SEEDS=(123,2027,3407)
ENVS=('lythwood','ballroom','cathedral_prerotate')
TEST='0009 0019 0029 0039 0049 0059 0069 0079 0089 0099 0109 0119 0129 0139 0149 0159 0169 0179 0189 0198'.split()
CALIB='0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196'.split()
def need(cond,msg):
    if not cond: raise ValueError(str(msg))
def read(p):
    def unique(items):
        d=dict(items)
        need(len(d)==len(items),'duplicate JSON key')
        return d
    return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=unique)
def dump(p,obj):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def digest(b):
    return hashlib.sha256(b).hexdigest()
def match_bytes(path,expected):
    b=Path(path).read_bytes()
    lf=b.replace(b'\r\n',b'\n')
    for name,blob in [('as_saved',b),('LF',lf),('CRLF',lf.replace(b'\n',b'\r\n'))]:
        if digest(blob)==expected:return expected,name
    raise ValueError(('mismatch beyond newline differences',path))
def old_modules(repo):
    sys.path.insert(0,str(repo/'Head_5_15'))
    import score515 as sc
    need(Path(sc.__file__).resolve().parent==repo/'Head_5_15','stale module')
    return sc
def target(repo):
    root=repo/'results/hotdog_train'
    q=read(root/'novel256/official.json')
    names=[f+'.exr' for f in TEST]
    need(q['files']==names and [x['file'] for x in q['per_frame']]==names,'historical frames')
    for k in ['psnr','ssim','lpips']:
        need(abs(np.mean([x[k] for x in q['per_frame']])-q['mean'][k])<1e-6,k)
    refs={}
    for e in ENVS:
        z=read(root/'relight'/e/'metric.json')
        w=z['provenance']
        need(w['checkpoint_sha256']==HN and w['run']=='hotdog-diffuse_bedroom_v2' and
             int(w['checkpoint_step'])==2319 and w['effective_spp']==512 and
             w['frames']==['%04d.exr'%i for i in range(20)] and w['eval_use_mask'] and
             w['mock_zero_rotation'] and w['load_mask'] and w['test_data'].endswith('_in_'+e),e)
        refs[e]={k:z['results'][k] for k in ['psnr','ssim','lpips']}
    return dict(ckpt=HN,config_from_docs=CONFIG,novel=q['mean'],relight=refs,
                macro_psnr=float(np.mean([r['psnr'] for r in refs.values()])))
def replay(repo):
    sc=old_modules(repo)
    root=repo/'results/head_replication_515'
    report=read(root/'scores515.json')
    expected={'plan515.json':report['plan_sha256'],'endpoints515.json':report['endpoint_lock_sha256']}
    matched={k:match_bytes(root/k,v) for k,v in expected.items()}
    original=sc.sha
    try:
        def restored(p):
            p=Path(p)
            if p.parent==root and p.name in expected:return matched[p.name][0]
            return original(p)
        sc.sha=restored
        z=sc.score(repo,root)
    finally:
        sc.sha=original
    from audit514 import check_equal
    check_equal(report,json.loads(json.dumps(z)))
    extra={}
    for p,t in z['pooled'].items():
        n=t['novel']
        groups={}
        for seed,s in z['by_seed'].items():
            x=s[p]['novel']
            groups[seed]=[x[k]['by_rotation'][2] for k in ('raw_psnr','psnr')]
        extra[p]=dict(relight=t['relight']['psnr']['mean'],relight_ci=t['relight']['psnr']['ci'],
             relight_loo=t['relight']['psnr']['loo_mean_range'],lost_all=t['relight']['psnr']['lost_all'],
             novel=n['psnr']['mean'],novel_ci=n['psnr']['ci'],raw=n['raw_psnr']['mean'],
             novel_group=n['psnr']['by_rotation'],raw_group=n['raw_psnr']['by_rotation'],
             group180_raw_then_official=groups)
    a={'base':BASE,'checked_records':z['records'],'credentials':z['credentials'],
       'verified_hashes':expected,'verdict':z['verdict'],'speed':z['hot_Nold_over_SU'],
       'paired':extra,'hotdog':target(repo)}
    return a,{k:v[1] for k,v in matched.items()}
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out,formats=replay(args.repo.resolve())
    from audit514 import check_equal
    check_equal(read(Path(__file__).with_name('reference515.json')),out)
    print('All 700 rows, 28 credentials, archived verdict and Hotdog anchors checked.',formats)
    print('SU-Nold',out['paired']['SU-Nold']['relight'],'SU-J',out['paired']['SU-J']['relight'])
    if args.out:dump(args.out,dict(out,verified_as=formats))

