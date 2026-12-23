"""Read-only CPU reconstruction of the revised 5.23 evidence at 81c3cf6."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Hotdog_5_23R'))
import audit523 as previous
import score523
from audit523 import need,sha,sig,save,read,old,prev,sc,TOKEN,SEEDS,equal
from protocol523 import NEW,rel
BASE='81c3cf6a0b014b52e149fadea067c82606f979f2'
OUT=Path('results/hotdog_material_524')
PH='c9cc88356fa0871916d4f2db9041f11b619ea444463a8a75cdfb20cb4e4caa25'
MAN='c8ed3e0b57e8b374beee16eb8f66ba738a3ff30661d0996fdb236e7eaf57bceb'
SCORES='94a472c8cc2d1e132b97a8f55acec16aef4d0e6442e14ecbe8da66baad29ab66'
def audit(repo):
    d=repo/previous.OUT
    p=read(d/'plan523.json',PH)
    m=read(d/'manifest523.json',MAN)
    need(len(m['files'])==18 and m['plan']==PH and m['files']['scores523.json']==SCORES,'archive')
    need(p['new']==NEW and p['seeds']==list(SEEDS) and p['n_renders']==1349,'design')
    for n,h in p['package'].items():
        b=(previous.HERE/n).read_bytes()
        need(h in (old.digest(b),old.digest(b.replace(b'\r\n',b'\n'))),('5.23R',n))
    z=score523.thin(repo)
    need(z['decision']['outcome']=='direction_beats_mean' and not z['decision']['tradeoff'],'outcome')
    v=read(d/'verify523.json')
    need(v['ok'] and v['images']==1349 and v['neural_calls']==0 and v['gs_calls']>0
        and v['routed_one_partition'][-1]==0 and v['plan']==PH and
        max(v['closure_max'],v['restore_and_history_max'])<1e-5,'old render checks')
    r=read(d/'rows523.json')
    rows=[[r['s'+str(s)][f] for f in NEW] for s in SEEDS]
    def fg(k,metric='psnr'):
        return np.asarray([[b['foreground'][k][metric] for b in a] for a in rows],float)
    base=fg('I')
    need(base.shape==(3,32,2),'axes')
    ix=np.random.default_rng(523).integers(0,8,(10000,4,8))+8*np.arange(4)[None,:,None]
    contrasts={}
    for k in ('M','D','noC','noO'):
        t=fg(k)-base
        x=t.mean((0,2))
        ci=np.percentile(x[ix].mean((1,2)),[2.5,97.5])
        equal(float(x.mean()),z['paired']['foreground'][k+'-I']['psnr']['delta'])
        equal(ci.tolist(),z['paired']['foreground'][k+'-I']['psnr']['ci'])
        contrasts[k]=dict(delta=float(x.mean()),ci=ci.tolist(),ties_1e6=int((np.abs(x)<=1e-6).sum()),
                          max_draw_abs=float(np.max(np.abs(t))))
    e=fg('I','raw_mse').mean((0,2))
    c=np.mean([[b['regions']['fg']['I'] for b in a] for a in rows],0)
    need(np.min(e-c)>-1e-12 and e.sum()>0,'raw two-draw decomposition')
    return dict(files=18,images=v['images'],fg_delta_vs_I=contrasts,
        mean_raw_mse=float(e.mean()),mean_cross=float(c.mean()),half_pair_mse=float((e-c).mean()),
        fluctuation_fraction=float((e-c).sum()/e.sum()),fg_group_psnr=base.reshape(3,4,8,2).mean((0,2,3)).tolist(),
        lowest_fg=[NEW[j] for j in np.argsort(base.mean((0,2)))[:5]],decision=z['decision'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    result=audit(ap.parse_args().repo.resolve())
    equal(result,read(HERE/'reference524.json'))
    print('Archive, 4 paired bootstrap contrasts and raw decomposition OK',result)
