"""Head §5.6. Read-only §5.5/§4.64 audit, 13-row lamp construction and §5.6 paired stats.
Python + NumPy only. Inputs must be linear RGB and original decoded tensor values.
All new lamp arrays in the audit are pre-render predictions, never image scores.
"""
from pathlib import Path
import argparse
import json
import numpy as np

C0 = 0.28209479177387814
Y = np.array([.2126,.7152,.0722])
START = 4605
N = 4618
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
ROT = [0,90,180,270]
HOSTS = ('gs','nerf')
METRICS = ['psnr','fg_srgb_psnr','fg_srgb_mae','ssim','lpips']
SEEDS = ('1','1001')


def check(test, text):
    if not test:
        raise ValueError(text)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def array(x, shape):
    v = np.asarray(x, dtype=np.float64)
    check(v.shape == shape and np.isfinite(v).all(), (v.shape, shape))
    return v


def rel(x,y):
    return float(np.sum(np.abs(x-y))/max(np.sum(np.abs(y)),1e-30))


def err(x,y):
    return float(np.max(np.abs(x-y)/np.maximum(np.abs(y),1e-30)))


def near_design(a,b,f,q):
    """Inputs are [13,3] decoded from A/B/F files and [13] verified q.
    Return only the 13 near rows. The full environment cannot be passed here.
    """
    a,b,f = (array(z,(13,3)) for z in (a,b,f))
    q = array(q,(13,))
    check(min(a.min(),b.min(),f.min(),q.min()) >= 0, 'negative emission or q')
    expect = a.copy()
    expect[[5,9]] *= .5
    np.testing.assert_allclose(b,expect,rtol=1e-6,atol=1e-6)
    ea,eb,ef = [q@z for z in (a,b,f)]
    check(min(ea.min(),eb.min(),ef.min()) > 0, 'zero denominator')
    g,h = eb/ea,ef/ea
    return {'Gn':a*g,'Un':b/g,'H':f/h,'Pcalc':a*h}


def decode(sh):
    sh = np.asarray(sh)
    check(sh.ndim==3 and sh.shape[0]==N and sh.shape[1]>=1 and sh.shape[2]==3,
          'Expected [4618,K,3] SH')
    return np.maximum(0., .5+C0*sh[:,0,:].astype(np.float64))


def check_sh(base_sh, trial_sh, target):
    """Call on arrays reloaded from the actual output checkpoint as well."""
    base_sh, trial_sh = map(np.asarray,(base_sh,trial_sh))
    check(base_sh.shape==trial_sh.shape and base_sh.dtype==trial_sh.dtype,'SH format changed')
    check(base_sh[:START].tobytes()==trial_sh[:START].tobytes(),'shell SH changed')
    check(base_sh[:,1:].tobytes()==trial_sh[:,1:].tobytes(),'non-DC SH changed')
    val = decode(trial_sh)[START:]
    np.testing.assert_allclose(val,array(target,(13,3)),rtol=2e-7,atol=1e-6)
    return val


def edit_sh(base_sh, target):
    """Use a CPU NumPy view of the base SH tensor. Never mutates it."""
    base_sh = np.asarray(base_sh)
    near = decode(base_sh)[START:]
    t = array(target,(13,3))
    check(np.min(t)>=0,'negative target')
    sh = base_sh.copy()
    ii = np.flatnonzero(np.any(t!=near,axis=1))
    sh[START+ii,0,:] = (t[ii]-.5)/C0
    check_sh(base_sh,sh,t)
    return sh


def summary(v):
    v = array(v,(16,))
    rng = np.random.default_rng(56)
    idx = rng.integers(0,4,(10000,4,4))+4*np.arange(4)[None,:,None]
    return dict(mean=float(v.mean()), wins=int((v>0).sum()),
                group_means=v.reshape(4,4).mean(1).tolist(),
                ci95=np.percentile(v[idx].mean((1,2)),[2.5,97.5]).tolist(),
                frame=dict(zip(FRAMES,v.tolist())))


def audit(repo):
    root=Path(repo)/'results'
    rd=lambda name:load(root/'head_capacity_55'/(name+'.json'))
    l=rd('lights55')
    f=rd('fit55')
    n=rd('native55')['native55']
    a=rd('analysis55')['hosts']
    e={k:array(x,(13,3)) for k,x in rd('verify55')['lamps'].items() if k in 'ABTFP'}
    qb=array(load(root/'head_radial_54'/'q_calib_gs.json')['q_band_local'],(3,13))
    q=qb.sum(0)
    np.testing.assert_allclose(q@e['A'],l['E_A'],rtol=1e-6)
    design=near_design(e['A'],e['B'],e['F'],q)
    np.testing.assert_allclose(design['Pcalc'],e['P'],rtol=1e-6,atol=1e-6)
    e.update(design)
    changed={}
    for tag in ('A','B','G','U','T','F','P'):
        v=(f['final']['light_'+tag] if tag in 'TFP' else l[tag])['changed_rows']
        check(len(set(v))==len(v) and all(0<=i<N for i in v),'changed_rows')
        changed[tag]=dict(shell=sum(i<START for i in v),near=[i for i in v if i>=START])
    out={'source':'86014d2','rot_order':ROT,'changed_rows':changed,
         'old_GU_valid_as_near_only':all(changed[k]['shell']==0 for k in 'GU'),
         'mask_evidence_from_errata55':rd('errata55')['core_ring_both_seeds']['gs'],
         'stale_GU_checks':rd('verify55')['calib_checks'],
         'locked_gain_B_A':((q@e['B'])/(q@e['A'])).tolist(),
         'locked_gain_A_F':((q@e['A'])/(q@e['F'])).tolist(),
         'predicted_near_only_no_render':{k:v.tolist() for k,v in design.items()},
         'calibrated':{},'paired55':{},'historical_64spp_not_official':{}}
    for tag,v in e.items():
        y=qb@v@Y
        out['calibrated'][tag]={'rgb_over_A':((q@v)/(q@e['A'])).tolist(),
                               'Y_share':(y/y.sum()).tolist()}
    for h in HOSTS:
        p=n[h]
        out['paired55'][h]={}
        for k in ['F-A','P-A','F-P','F-T','T-A']:
            d=p[k]['paired_psnr_by_frame']
            check(set(d)==set(FRAMES),'missing stem')
            s=summary([d[i] for i in FRAMES])
            np.testing.assert_allclose(s['mean'],a[h]['paired'][k]['mean'],atol=1e-10)
            np.testing.assert_allclose(s['group_means'],a[h]['paired'][k]['groups'],atol=1e-10)
            s['lpips_delta']=p[k]['mean']['lpips']
            out['paired55'][h][k]=s
        for stem in FRAMES:
            diff=lambda k:p[k]['paired_psnr_by_frame'][stem]
            check(abs(diff('F-A')-diff('P-A')-diff('F-P'))<1e-10,'pair inconsistency')
        old=load(root/'head_mixed_light_64'/(h+'64.json'))
        check(old['spp']==64 and sorted(old['frames'])==FRAMES,'old frame set')
        old=old['frames']
        def hist(tag):
            return np.array([[old[k]['modes'][tag]['seeds'][s]['fg_psnr'] for s in ('1','2')]
                             for k in FRAMES]).mean(1)
        out['historical_64spp_not_official'][h]={k:summary(hist(k)-hist('base'))
                                                    for k in ('lamp_nerf','rest_nerf','full')}
    return out


def read_scores(folder,h,tag):
    obj=load(Path(folder)/(h+'_'+tag+'.json'))
    check((obj['host'],obj['light'],obj['spp'],obj['spp_per_batch'])==(h,tag,256,64),'protocol')
    check(obj['seed_sequences']=={s:list(range(int(s),int(s)+4)) for s in SEEDS},'seed seq')
    frames=obj['frames']
    check(sorted(frames)==FRAMES,'frame list')
    for i,k in enumerate(FRAMES):
        check(frames[k]['group']==ROT[i//4] and set(frames[k]['seeds'])==set(SEEDS),k)
    return array([[[frames[k]['seeds'][s][m] for m in METRICS] for s in SEEDS] for k in FRAMES],
                 (16,2,len(METRICS)))


def score56(folder):
    report={}
    for h in HOSTS:
        x={k:read_scores(folder,h,k) for k in ['A','Gn','Un','B','F','P','H','M']}
        out={}
        def pair(d):
            u=summary(d[:,:,0].mean(1))
            u.update(per_seed=d[:,:,0].mean(0).tolist(),mean_metrics=dict(zip(METRICS,d.mean((0,1)).tolist())),
                     by_group_seed=d[:,:,0].reshape(4,4,2).mean(1).tolist())
            return u
        for k in 'Gn-A B-A B-Gn B-Un Un-A F-A F-P P-A H-A H-F M-A M-F M-H'.split():
            i,j=k.split('-')
            out[k]=pair(x[i]-x[j])
        for name,base,low,high,both in [('B','A','Gn','Un','B'),('F','A','P','H','F')]:
            s0=x[high]-x[base]
            s1=x[both]-x[low]
            a0=x[low]-x[base]
            a1=x[both]-x[high]
            out[name+'_factorial']=dict(spatial=pair((s0+s1)*.5),level=pair((a0+a1)*.5),
                                           interaction=pair(s1-s0))
            np.testing.assert_allclose((s0+s1+a0+a1)*.5,x[both]-x[base],atol=1e-12)
        report[h]=out
    return report


def selftest():
    rng=np.random.default_rng(56)
    base=rng.normal(size=(N,1,3)).astype('float32')
    a=np.zeros((13,3))
    a[[2,5,6,8,9]]=rng.uniform(1,2500,(5,3))
    base=edit_sh(base,a)
    a=decode(base)[START:]
    b=a.copy()
    b[[5,9]]*=.5
    f=rng.uniform(0,2800,(13,3))
    q=rng.uniform(1e-5,2e-4,13)
    targets=near_design(a,b,f,q)
    for tag,ref in [('Gn',b),('Un',a),('H',a),('Pcalc',f)]:
        sh=edit_sh(base,targets[tag])
        check(err(q@decode(sh)[START:],q@ref)<1e-5,'calibration')
        sh[0,0,0]+=.1
        try:
            check_sh(base,sh,targets[tag])
        except ValueError:
            pass
        else:
            raise AssertionError('missed shell contamination')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',required=True,type=Path)
    ap.add_argument('--eval-dir',type=Path)
    ap.add_argument('--out',type=Path,default=Path('audit56.json'))
    z=ap.parse_args()
    selftest()
    u=audit(z.repo)
    if z.eval_dir is not None:
        u['native56']=score56(z.eval_dir)
    z.out.parent.mkdir(parents=True,exist_ok=True)
    z.out.write_text(json.dumps(u,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Shell mutation guard passed. Archived G/U shell edits:',[u['changed_rows'][t]['shell'] for t in 'GU'])
    for h in HOSTS:
        for k in ('F-A','P-A','F-P'):
            print(h,k,np.round(u['paired55'][h][k]['group_means'],4))
    print('Report:',z.out)
