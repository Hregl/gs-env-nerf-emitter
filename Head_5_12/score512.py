"""Native matched contrasts, not an image synthesizer. Final gates also require physical checks."""
from pathlib import Path
import argparse
import numpy as np
from audit512 import HOSTS,MET,index,stats,read,dump,validate,need
OLD='J JC A S N'.split()
NEW='SL SB SF SU UC UO CT CZ'.split()
def measure(z):
    out={}
    for t in NEW+['JC']:
        out[t+'-J']=z[t]-z['J']
    for t in 'A N S SL SB SF'.split():
        out['SU-'+t]=z['SU']-z[t]
    for pre,p,q,b in [('reach','CT','CZ','JC'),('shared','UC','UO','SU')]:
        a=z[p]-z['J']
        c=z[q]-z['J']
        d=z[b]-z[q]
        e=z[b]-z[p]
        out.update({b+'-'+q:d,b+'-'+p:e,pre+'_int':d-a,
                    pre+'_'+p:(a+d)/2,pre+'_'+q:(c+e)/2})
        np.testing.assert_allclose((a+d+c+e)/2,z[b]-z['J'],rtol=0,atol=1.e-10)
    return out

def q_gate(v):
    p=v['psnr']
    return bool(p['mean']>=.20 and p['ci'][0]>0 and min(p['seeds'])>0 and min(p['groups'])>=-.10
                and v['fg_srgb_mae']['mean']<0 and v['lpips']['mean']<=0)
def run(folder):
    idx=index(512)
    res={}; means={}; eff={}
    for h in HOSTS:
        z={}
        for t in OLD+NEW:
            d=read(folder/f'{h}_{t}256.json')
            z[t]=validate(d,h,t,t in ['SL','SB','SF','SU','UC','UO','J','S'])
        eff[h]=measure(z)
        means[h]={t:dict(zip(MET,x.mean((0,1)).tolist())) for t,x in z.items()}
    eff['H']={k:v-eff['gs'][k] for k,v in eff['nerf'].items()}
    for h,e in eff.items():
        res[h]={k:{m:stats(x[:,:,i],idx) for i,m in enumerate(MET)} for k,x in e.items()}
    gates={}
    for h in HOSTS:
        u=res[h]
        gates[h]={k:q_gate(u[k]) for k in ['SU-J','SU-A','SU-N']}
        gates[h]['beyond_level']=bool(u['SU-SL']['psnr']['mean']>=.10 and u['SU-SL']['psnr']['ci'][0]>0)
        gates[h]['joint_psnr_advantage']=all(u[k]['psnr']['mean']>0 and u[k]['psnr']['ci'][0]>0 for k in ['SU-SB','SU-SF'])
    return dict(summary=res,means=means,metrics_only=gates,
                warning='Not an admission decision. Check regional metrics, integrity, L20, calibration and speed separately.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--eval-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    x=run(a.eval_dir)
    dump(a.out,x)
    print(x['metrics_only'])
