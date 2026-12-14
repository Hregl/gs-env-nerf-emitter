"""§5.7 official score contrasts. Use the same JSON fields as §5.6.
Use --eval-dir results/head_cross_57/eval and --repo path/to/repository.
"""
from pathlib import Path
import json
import argparse
import numpy as np
from audit57 import HOSTS, FRAMES, read, scores, summary, check
from cross57 import contrasts


def score(eval_dir,repo):
    m=read(Path(repo)/'results'/'head_attribution_56'/'mask56.json')['frames']
    visible=np.array([m[k]['Ygt20_px']>0 for k in FRAMES])
    output={'group_order':[0,90,180,270],'hosts':{}}
    for host in HOSTS:
        s={}
        for t in 'A K AA NA AN NN W O M'.split():
            record=read(Path(eval_dir)/(host+'_'+t+'.json'))
            s[t]=scores(record,host,t)
        d=contrasts(s)
        for t in 'K AA NA AN NN W'.split():
            d[t+'_minus_A']=s[t]-s['A']
        out={k:summary(v,visible) for k,v in d.items()}
        for k,val in d.items():
            out[k]['raw_group_db']=val[:,:,2].reshape(4,4,2).mean((1,2)).tolist()
            out[k]['raw_frame_db']=dict(zip(FRAMES,val[:,:,2].mean(1).tolist()))
        output['hosts'][host]=out
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--eval-dir',required=True,type=Path)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--out',default=Path('scores57.json'),type=Path)
    args=p.parse_args()
    a=score(args.eval_dir,args.repo)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for host,out in a['hosts'].items():
        for k in ['net','camera','uncovered','level','discard_A','position','direction',
                  'interaction','remaining_N','position_minus_direction']:
            print(host,k,round(out[k]['mean']['psnr'],5),np.round(out[k]['group_db'],4))
