"""Reconstruct 6.1R from small records. This code never reads image or checkpoint files."""
import itertools,json
from pathlib import Path
import numpy as np
from core62 import SEEDS,VAL,AT,TOKEN,need,hashb,read,encode
OLD=Path('results/hotdog_joint_61R')
MAN='c1c9d56c144a31d6a26b64b42768f53105fe5e5ba9e73252769630390f784d04'
PLAN='5ac9d235607bc30bc17b496e2cb749d292c59230ec3b7ee1f383ed8358fc4270'
# Validate exact originals, allowing only Git newline conversion.
def exact(f,k):
    b=f.read_bytes();lf=b.replace(b'\r\n',b'\n')
    need(k in (hashb(b),hashb(lf),hashb(lf.replace(b'\n',b'\r\n'))),('old bytes',f))
def history(repo):
    p=repo/OLD
    exact(p/'manifest61.json',MAN)
    m=read(p/'manifest61.json')
    need(m['plan']==PLAN and len(m['files'])==17 and m['files']['plan61.json']==PLAN,'old manifest')
    for k,h in m['files'].items():exact(p/k,h)
    return {s:read(p/'jobs'/('run_%d_F.json'%s))['record'] for s in SEEDS}
def cos(x,y):
    return float(np.sum(x*y)/np.linalg.norm(x)/np.linalg.norm(y))
def target(event):
    return 2*np.asarray(event['proposal'],float)-event['prior']
def review(repo):
    p=repo/OLD;history(repo)
    m=read(p/'manifest61.json')
    d=read(p/'scores61.json')
    need(d['decision']==m['decision'] and m['decision']['outcome']=='stop_this_joint_schedule','old verdict')
    jobs={s:{a:read(p/'jobs'/('run_%d_%s.json'%(s,a)))['record'] for a in 'CFR'} for s in SEEDS}
    for s,z in jobs.items():
        for a,j in z.items():
            need(j['n']==192 and j['plan']==PLAN and j['arm']==a and j['seed']==s and
                 not j['pilot'] and j['neural_calls']==0 and j['sampler']==TOKEN and sorted(j['records'])==VAL and
                 [e['u'] for e in j['events']]==list(AT),'job')
        need(z['R']['terminal']['theta']==z['C']['terminal']['theta'],'future target')
    owner=dict(C='C',F='F',X='F',Y='C',R='R')
    rng=np.random.default_rng(6101)
    indices=(rng.integers(0,8,(20000,4,8))+8*np.arange(4)[None,:,None]).reshape(-1,32)
    count=0;out={};oracle={}
    for phase,field in itertools.product(('den','raw'),('psnr','mae','bg','mse','linear')):
        key=phase+'_'+field
        vals={k:np.array([[[v[phase][field] for v in jobs[s][a]['records'][f]['rows'][k]] for f in VAL] for s in SEEDS]) for k,a in owner.items()}
        for k,x in vals.items():
            need(x.shape==(3,32,2) and abs(x.mean()-d['levels'][k][key])<1e-10,'score rows')
        for label in ('C-F','C-R','C-X','R-F','R-X','X-F','C-Y','Y-F','interaction'):
            if label=='interaction':
                x=vals['C']-vals['Y']-vals['X']+vals['F'];old=d['interaction'][key]
            else:
                x=vals[label[0]]-vals[label[2]];old=d['comparisons'][label][key]
            frame=x.mean((0,2));ci=np.quantile(frame[indices].mean(1),[.025,.975])
            np.testing.assert_allclose([x.mean(),*ci,*x.mean((1,2)),*x.mean((0,1)),*frame],
                 [old['delta'],*old['ci'],*old['seed'],*old['draw'],*[old['camera'][f] for f in VAL]],atol=1e-10,rtol=0)
            count+=1
            if key=='den_psnr':out[label]=[float(x.mean()),*ci.tolist()]
            if key=='den_psnr' and label=='R-F':
                cells=x.mean(2).reshape(3,4,8).mean(2)
                oracle=dict(cells=cells.tolist(),share=float(cells[2,3]/cells.sum()),
                    without_5183=float(cells[:2].mean()),without_270=float(cells[:,:3].mean()),
                    without_joint_cell=float((cells.sum()-cells[2,3])/11),
                    signs=int((cells>0).sum()))
            if key=='den_mae' and label=='R-F':oracle['mae_by_seed']=x.mean((1,2)).tolist()
    early={}
    for s,z in jobs.items():
        terminal=np.array(z['C']['terminal']['theta'])
        u={a:target(q['events'][0]) for a,q in z.items()}
        early[str(s)]=dict(cos=cos(u['C'],terminal),
            relative_l2=float(np.linalg.norm(u['C']-terminal)/np.linalg.norm(terminal)),
            prefix_cos={a+b:cos(u[a],u[b]) for a,b in itertools.combinations('CFR',2)},
            unique_MI_states=len(set(q['events'][0]['object_state'] for q in z.values())))
    return dict(pinned_manifest=MAN,plan=PLAN,files=17,rows=960,contrasts=count,oracle=oracle,early=early,den_psnr=out,
        status='Retrospective hypotheses only. No model, GT or new evaluations.')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,default=Path.cwd())
    print(encode(review(parser.parse_args().repo.resolve())).decode('utf8'))
