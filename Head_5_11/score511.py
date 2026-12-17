"""Matched, stratified estimates for predeclared native interventions. No pixel synthesis."""
import argparse
from pathlib import Path
import numpy as np
from audit511 import FRAMES,SEEDS,HOSTS,MET,check_eval,read,require,stats,index,dump
from split511 import BITS

def effects(z):
    out={}
    for i,(a,b,r,d) in enumerate((('J','JB','JR','JE'),('JC','JBC','JRC','JEC'))):
        x,y,v,w=(z[t] for t in (a,b,r,d))
        b0,b1,r0,r1=y-x,w-v,v-x,w-y
        pb=(b0+b1)/2; pr=(r0+r1)/2
        vals={'B0':b0,'B1':b1,'R0':r0,'R1':r1,'B':pb,'R':pr,
              'IntBR':b1-b0,'E':w-x,'BminusR':pb-pr}
        out.update({k+'_C'+str(i):val for k,val in vals.items()})
    for k in ['B','R','E','IntBR','BminusR']:
        l,h=out[k+'_C0'],out[k+'_C1']
        out[k]=(l+h)/2
        out['camera_shift_'+k]=h-l
    out['C']=((z['JC']-z['J'])+(z['JEC']-z['JE']))/2
    for k in ('JC-J','N-JEC','N-J','JClear-J','JClear-A','JClear-S','JClear-N'):
        a,b=k.split('-')
        if a in z and b in z:out[k]=z[a]-z[b]
    np.testing.assert_allclose(out['B']+out['R'],out['E'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(out['E']+out['C'],z['JEC']-z['J'],atol=1e-10,rtol=0)
    if 'N' in z:
        np.testing.assert_allclose(out['B']+out['R']+out['C']+out['N-JEC'],out['N-J'],atol=1e-10,rtol=0)
    return out

def support(x,dom):
    return bool(x['mean']>=.50 and x['ci'][0]>0 and min(x['seeds'])>0 and
                sum(v>0 for v in x['groups'])>=3 and dom['ci'][0]>0)

def decide(host,idx):
    h=host['H']
    summary=lambda v:stats(v[:,:,0],idx)
    test={}
    for a,b in [('B','R'),('R','B')]:
        val=summary(h[a])
        diff=summary(h[a]-h[b])
        case=[summary(h[a+'_C'+str(c)])['mean'] for c in (0,1)]
        test[a]=dict(main=val['mean'],dominance_ci=diff['ci'],passes=support(val,diff),given_C=case)
    warnings=[]
    for c in (0,1):
        for k in ['B','R']:
            x,y=[float(h[k+str(i)+'_C'+str(c)][:,:,0].mean()) for i in (0,1)]
            if x*y<0:warnings.append('order reversal '+k+' C'+str(c))
        if abs(float(h['IntBR_C'+str(c)][:,:,0].mean()))>=.5:warnings.append('large BR interaction C'+str(c))
    for k in ['B','R']:
        u,v=test[k]['given_C']
        if u*v<0 or abs(u-v)>=.5:warnings.append('camera dependence '+k)
    verdict='unresolved'
    for k in ['B','R']:
        if test[k]['passes']:verdict=k
    return dict(statistical_leader=verdict,report_conditionally=bool(warnings),conditions=warnings,
                tests=test,scope='Host contrast only. Validate source ledger, raw, no-cache and R_other separately.')
def run(folder,core=False):
    idx=index(511)
    host={}
    tags=list(BITS)+['A','S','N']+([] if core else ['JClear'])
    for h in HOSTS:
        z={}
        for t in tags:
            d=read(folder/f'{h}_{t}256.json')
            z[t]=check_eval(d,h,t)
            if t in ['JB','JR','JBC','JRC']:
                for f in FRAMES:
                    for s in SEEDS:
                        st=d['frames'][f]['seeds'][str(s)]['stats']
                        n=st['partition511']
                        keys=['I_obj','I_cam','B','R_shell','R_other','C_blocked','C_shell','C_other']
                        require(all(isinstance(n[q],int) and n[q]>=0 for q in keys),'partition counts')
                        total=sum(n[q] for q in keys)
                        b,r,c=BITS[t]
                        num=b*n['B']+r*(n['R_shell']+n['R_other'])+c*sum(n[q] for q in keys[-3:])
                        require(total==st['n_active'] and num==st['source_rows']['N'] and
                                total-num==st['source_rows']['J'] and st['cache']['fingerprint_mismatch']==0,
                                ('routing',h,t,f,s))
        host[h]=effects(z)
    host['H']={k:v-host['gs'][k] for k,v in host['nerf'].items()}
    results={h:{k:{m:stats(v[:,:,i],idx) for i,m in enumerate(MET)} for k,v in fs.items()} for h,fs in host.items()}
    return dict(frames=FRAMES,seeds=SEEDS,summary=results,signal=decide(host,idx))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--eval-dir',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--core',action='store_true',help='no JClear records')
    a=ap.parse_args()
    res=run(a.eval_dir,a.core)
    dump(a.out,res)
    print(res['signal'])
