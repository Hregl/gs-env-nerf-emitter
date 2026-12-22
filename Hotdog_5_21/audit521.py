"""Verify the locked 5.20 thin export. No scene, GPU, arrays or images required."""
from pathlib import Path
import hashlib, json, argparse, math
import numpy as np
BASE='9cbb9b13af065894dd5a8885bcafcffbc72524a1'
PRE=Path('results/hotdog_start_520')
OUT=Path('results/hotdog_coupling_521')
OLD=Path('results/hotdog_transfer_516r')
MAN='042501681f868536583fc0469fdd1229c7555bc811f3b20302668b8d76f28804'
PH='9ba27bac6dc7eecaa134d0b0f70fd41cee22962705edeb651af1e9282a4ee489'
TOKEN='1664ee80fa0dab7475d38f58cb63d8f7ae7b1ba30110519e0714dc826d4cace5'
DEAD='f380ca8b98358a4870ad84dcf6cf8a0566bc53ffcafa0ebf0aaf0de97cbedbe1'
EPL='94aa447a0606eb8790b26f78e2d7c45adbb3789ecf55deda8ffed5fd39077ec1'
LL='5fd341c2aba89d9839b1b7f7266a194794f2d87dcc7644ae41855a042f2583c9'
SEEDS=(123,2027,3407)
TEST={f'{x:04d}' for x in range(9,190,10)}|{'0198'}
TRAIN=[f'{x:04d}' for x in range(200) if f'{x:04d}' not in TEST]
CAL='0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196'.split()
def frames():
    out=[]
    for g in range(4):
        x=[f for f in TRAIN if f not in CAL and int(f)//50==g]
        out.extend(x[(2*i+1)*len(x)//8] for i in range(4))
    return out
FRAMES=frames()
def need(ok,why):
    if not ok:raise ValueError(str(why))
def digest(b):return hashlib.sha256(b).hexdigest()
def sig(a):return digest(np.ascontiguousarray(a).tobytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p,h=None):
    b=Path(p).read_bytes()
    if h:need(h in (digest(b),digest(b.replace(b'\r\n',b'\n'))),('hash',p))
    return json.loads(b.decode('utf-8-sig'))
def save(p,d):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    b=(json.dumps(d,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
    if p.exists():need(p.read_bytes()==b,('no overwrite',p))
    else:
        with p.open('xb') as f:f.write(b)
def audit(repo):
    d=repo/PRE
    m=read(d/'manifest520.json',MAN)
    need(m['plan']==PH and m['assets_after'] and len(m['files'])==22,'manifest')
    a={k:read(d/k,v) for k,v in m['files'].items()}
    p=a['plan520.json'];q=a['scores520.json'];caps=p['thresholds']
    need(m['jobs']==q['jobs']==18 and q['plan']==PH and q['first_step_supported'] and
         not q['full_training_allowed'] and len(caps)==11,'design')
    n=0;mx={};clip={};calls=0;build=[]
    for s in ['5181','5182','5183']:
        jobs={lab:a[f'jobs/s{s}/{lab}.json']['result'] for lab in p['labels']}
        z=q['by_seed'][s]
        need(len(jobs)==6 and not z['nonmatching'] and z['verdict']=='first_step_supported','seed')
        for k,v in jobs.items():
            t=v['trace'];w=k[0]=='W'
            need(v['label']==k and v['seed']==int(s) and v['step']==2000 and v['plan']==PH,'job')
            need(t['torch_count']==([1,1] if w else [0,0]) and t['pipeline_loads']==([1999] if w else [])
                 and t['checkpoint_loader']==[w] and t['loaded']==(1999 if w else None),'loading')
            need(not t['denied'] and not t['unclassified_loads'] and not v['guard']['blocked'],'guard')
            need(v['gs_counts']==[300,114] and v['effective']==[TOKEN] and len(t['setup_calls'])==10
                 and t['active_field']==t['last_field'] and (t['active_field']['sha']==DEAD)==(k=='X0')
                 and t['active_field']['count']==12208656,'field')
            for b in [t['setup_calls'],v['calls'],v['calls_during_build']]:calls+=sum(b.values())
            for key in ['batch','initial','init','mi_state','lr','t','voxel','opt_keys','ray_hash','light']:
                need(v[key]==jobs['W0'][key],(key,s,k))
            build.append(v['build_seconds'])
        need(jobs['X0']['trace']['init_field']==jobs['C0']['trace']['init_field']!=jobs['W0']['trace']['init_field'],'weights')
        for x,y in p['pairs']:
            row=z['pair'][x+'_'+y]
            need(row['common_band'] and row['count']==7104 and row['passed'] and not row['failures'],'pair')
            for k,limit in caps.items():
                v=row['deltas'][k];metric='rel_l1' if k in ('rgb','mask') else 'rel_l2'
                need(v['metric']==metric and v['ok'] and 0<=v[metric]<=limit==v['limit'],'limit')
                mx[k]=max(mx.get(k,0),v[metric]);n+=1
        u=a['audit520.json']['seed'][s]
        need(u['arrays']['checked'],'arrays')
        arms=u['arrays']['arms']
        for k in 'FG':
            v=arms[k]
            need(v['entries']==6*7104 and v['clip_reproduced'] and v['clip_max_abs']<=1e-7,'clip')
        ratios={k:arms['G']['trace'][k]/v for k,v in arms['F']['trace'].items()}
        need(all(abs(u['ratios'][k]-r)<1e-8 for k,r in ratios.items()),'trace')
        clip[s]=dict(entries_per_arm=42624,ratios=ratios)
    need(n==132 and calls==0,'counts')
    ep=read(repo/OLD/'endpoints516.json',EPL);l=read(repo/OLD/'lights516.json',LL)
    need(l['n_local']==57 and l['n_shell']==4551 and ep['lights_sha256']==LL,'lights')
    for s in SEEDS:
        t=ep['seeds'][str(s)]
        need(t['paired_steps_verified'] and all(t['updates'][k]==320 and t['locks'][k]['direction']==l['direction']
             and t['locks'][k]['light']==l[k] for k in ('J','SU')),'old pair')
    return dict(manifest_files=22,jobs=18,pairs=12,limits=n,maxima=mx,build_total_s=math.fsum(build),clip=clip,
        monitored_calls=calls,full_training_allowed=False,frames=FRAMES,
        scope='Locked JSON + arithmetic. No local GPU array replay or new image scoring in this audit.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    print(json.dumps(audit(p.parse_args().repo.resolve()),indent=2))

