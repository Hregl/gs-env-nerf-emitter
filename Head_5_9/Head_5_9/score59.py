"""Run after native scoring. Archive a complete four- or eight-tag set per host."""
import argparse
from pathlib import Path
import numpy as np
from audit59 import HOSTS,MET,FRAMES,scores,summary,write

def analyze(z):
    A=z['A256']
    O=z['O256']
    Z=z['Z256']
    L=z['L256']
    a=(Z-A+O-L)/2
    b=(L-A+O-Z)/2
    np.testing.assert_allclose(a+b,O-A,rtol=1e-12,atol=1e-10)
    contrasts={'zero_marginal':a,'lit_marginal':b,'interaction':O-Z-L+A,
               'zero_minus_lit':Z-L,'Z-A':Z-A,'L-A':L-A,'O-L':O-L,'O-Z':O-Z,'O-A':O-A}
    if 'J256' in z:
        D,S,J=z['D256'],z['S256'],z['J256']
        contrasts.update({'D-A':D-A,'S-A':S-A,'J-A':J-A,'S-D':S-D,'J-S':J-S,
                          'J-D':J-D,'J-O':J-O,'J-N':J-z['N256'],'A-N':A-z['N256'],
                          'D-N':D-z['N256'],'S-N':S-z['N256']})
    result={k:summary(q) for k,q in contrasts.items()}
    lit=np.isin(FRAMES,'0016 0041 0054 0078 0091 0116 0128 0178'.split())
    for k,q in contrasts.items():
        result[k]['lit_dB']=float(q[lit,:,0].mean())
        result[k]['unlit_dB']=float(q[~lit,:,0].mean())
        result[k]['worst_three']=sorted(FRAMES,key=lambda f:result[k]['frame_db'][f])[:3]
    result['means']={k:dict(zip(MET,v.mean((0,1)).tolist())) for k,v in z.items()}
    if 'J256' in z:
        times={k:v[:,:,-1].sum() for k,v in z.items()}
        result['time_ratios']={k:dict(over_A=float(times[k]/times['A256']),
                                            N_over=float(times['N256']/times[k]))
                               for k in ('D256','S256','J256')}
    return result

def run(root,only_split=False):
    tags=['A256','O256','Z256','L256']
    if not only_split:
        tags+=['D256','S256','J256','N256']
    return {h:analyze({t:scores(root,h,t) for t in tags}) for h in HOSTS}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--eval-dir',required=True,type=Path)
    p.add_argument('--out',required=True)
    p.add_argument('--only-split',action='store_true')
    a=p.parse_args()
    rep=run(a.eval_dir,a.only_split)
    write(a.out,rep)
    for host,v in rep.items():
        print(host,{k:round(x['mean']['psnr'],5) for k,x in v.items() if 'mean' in x})
