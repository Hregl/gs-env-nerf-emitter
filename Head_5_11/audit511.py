"""CPU audit of 1fe115f using only the committed JSON. Python 3.9+, NumPy."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

BASE = '1fe115f232d3c9d8420ac484a17fcdcc5c9a5a2b'
FRAMES = '0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191'.split()
PROBE = '0004 0041 0054 0078 0104 0116 0128 0166'.split()
SEEDS = [1,1001]
HOSTS = ['gs','nerf']
TAGS = 'A O N D S J M ME MC JE JC JEC Q'.split()
MET = 'psnr fg_srgb_psnr fg_srgb_psnr_raw fg_srgb_mae ssim lpips'.split()
ROOT = Path('results/head_coverage_510')
def require(ok, msg):
    if not ok: raise ValueError(msg)

def read(p):
    def pairs(rows):
        r = dict(rows)
        require(len(r)==len(rows),str(p)+' duplicate key')
        return r
    return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=pairs)

def dump(p,data):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(data,allow_nan=False,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def index(seed):
    return (np.random.default_rng(seed).integers(0,4,(10000,4,4))+4*np.arange(4)[None,:,None]).reshape(-1,16)

def stats(x,idx):
    require(x.shape==(16,2) and np.isfinite(x).all(),'scores shape')
    y=x.mean(1)
    return dict(mean=float(y.mean()),ci=np.percentile(y[idx].mean(1),[2.5,97.5]).tolist(),
                groups=y.reshape(4,4).mean(1).tolist(),seeds=x.mean(0).tolist(),median=float(np.median(y)),
                positive=int((y>0).sum()),values=y.tolist(),loo_mean_range=[float(v(y.sum()-y)/15) for v in (np.min,np.max)])

def check_eval(d,h,t):
    for k,v in dict(host=h,light=t+'256',mode='eval',spp=256,spp_per_batch=64,
            seeds=SEEDS,filter='box',eval_use_mask=True,power_of_two=False,primal_spp_mult=1,
            seed_sequences={str(s):list(range(s,s+4)) for s in SEEDS},denoise='optix_plain_no_gbuffer').items():
        require(d.get(k)==v,(h,t,k))
    require(set(d['frames'])==set(FRAMES),'frame mismatch')
    a=[]
    for i,f in enumerate(FRAMES):
        b=d['frames'][f]
        require(b['group']==90*(i//4) and b['file']==f and set(b['seeds'])=={'1','1001'},(h,t,f))
        row=[]
        for s in SEEDS:
            u=b['seeds'][str(s)]
            st=u.get('stats') or {}
            require('error' not in u and u['wall_s']>0 and not any(st.get(k) for k in
                ('mismatch','desync','strategy_mismatch')),(h,t,f,s))
            if t in ['S','D','J','Q','JClear']:
                require(u.get('nerf_queries')==0,(h,t,'NeRF in pure GS'))
            row.append([u[m] for m in MET])
        a.append(row)
    a=np.array(a,float)
    require(a.shape==(16,2,len(MET)) and np.isfinite(a).all(),(h,t,'missing metric'))
    return a

def measures(z):
    r={}
    for base,p,q,pq,k in [('J','JE','JC','JEC','j'),('M','ME','MC','N','m')]:
        a,b,c,d=[z[t] for t in (base,p,q,pq)]
        e0,e1,c0,c1=b-a,d-c,c-a,d-b
        e=(e0+e1)/2
        cam=(c0+c1)/2
        for name,v in dict(E0=e0,E1=e1,C0=c0,C1=c1,E=e,C=cam,Int=e1-e0,EmC=e-cam).items():r[k+name]=v
        r['dom'+k.upper()]=e-cam
    for k,i,j in [('inCam','M','O'),('outside','N','M'),('net','N','O'),('netJ','N','J'),('insideLast','N','JEC')]:
        r[k]=z[i]-z[j]
    r['dE']=r['jE']-r['mE']
    r['dC']=r['jC']-r['mC']
    for k in 'J-A J-D J-S Q-A Q-S Q-J Q-D Q-N JC-A JC-J JC-N JE-J'.split():
        a,b=k.split('-');r[k]=z[a]-z[b]
    np.testing.assert_allclose(r['jE']+r['jC']+r['insideLast'],r['netJ'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(r['mE']+r['mC']+r['inCam'],r['net'],rtol=0,atol=1e-10)
    return r

def probe(d):
    require((d['spp'],d['seed'])==(64,1) and set(d['frames'])==set(PROBE),'probes')
    rows={}
    for f in PROBE:
        groups=d['frames'][f]['subclasses']
        keys=[k for k in groups if k.startswith('out_')]
        def agg(suffix):
            sub=[groups[k] for k in keys if k.endswith('|'+suffix)]
            require(len(sub)==2,'subclasses')
            return {'count':sum(v['n'] for v in sub),
                    'keep_false_near':sum(v['keep_false_near_rows'] for v in sub),
                    'has_shell':sum(v['shell_hit'] for v in sub),
                    'absY':sum(v.get('T_x_NminusJ',{}).get('Y_abs',0) for v in sub),
                    'delta_SSE_class_alone': [v.get('img_T_x_NminusJ',{}).get('sse_delta_rgb',0) for v in sub]}
        a,b,c=map(agg,('near_hit','shell_only_hit','no_valid_hit'))
        require(c['count']==0,'untracked no-hit')
        rows[f]=dict(near=a,shell=b,near_fraction=a['absY']/(a['absY']+b['absY']))
    def total(tag,field,omit=None): return sum(v[tag][field] for f,v in rows.items() if f!=omit)
    def frac(f=None):
        n=total('near','absY',f)
        return n/(n+total('shell','absY',f))
    n=total('near','count')
    return dict(frames=rows,population='all outside active samples, camera + object',near_n=n,
         keep_false_near_n=total('near','keep_false_near'),near_with_shell_n=total('near','has_shell'),
         near_absY=total('near','absY'),shell_absY=total('shell','absY'),
         pooled=frac(),equal_frame=float(np.mean([v['near_fraction'] for v in rows.values()])),
         near_0116_share=rows['0116']['near']['absY']/total('near','absY'),
         leave_one_out={f:frac(f) for f in PROBE})

def compare_hash(raw,want):
    digest=lambda x:hashlib.sha256(x).hexdigest()
    if digest(raw)==want:return 'byte'
    lf=raw.replace(b'\r\n',b'\n')
    require(want in [digest(lf),digest(lf.replace(b'\n',b'\r\n'))],'manifest integrity')
    return 'newline_normalized'

def run(repo):
    p=Path(repo)/ROOT
    mf=read(p/'manifest510.json');d=read(p/'decisions510.json')
    lock=read(p/'lights510.lock.json')
    boot=index(510)
    out=dict(commit=BASE,frames=FRAMES,records=0,hashes={},mean={},probe={},contrasts={},
             lock_written_utc=lock['written_utc'],q_gates=read(p/'q_fit510.json')['gates'])
    factors={}
    for h in HOSTS:
        z={}
        for t in TAGS:
            f=p/'eval'/f'{h}_{t}256.json'
            out['hashes'][f.name]=compare_hash(f.read_bytes(),mf['eval']['records'][f.name]['sha256'])
            r=read(f)
            z[t]=check_eval(r,h,t)
            if t in ['M','ME','MC','JE','JC','JEC']:
                for b in r['frames'].values():
                    for u in b['seeds'].values():
                        st=u['stats'];reg=st['regions']
                        nr=[reg[k] for k in ('in_obj','in_cam','out_obj_E','out_cam_C')]
                        bits={'M':'1100','ME':'1110','MC':'1101','JE':'0010','JC':'0001','JEC':'0011'}[t]
                        require(st['source_rows']['N']==sum(v*int(bit) for v,bit in zip(nr,bits)) and
                                sum(nr)==sum(st['source_rows'].values())==st['n_active'] and
                                st['cache']['fingerprint_mismatch']==0,(h,t,'source ledger'))
                        if t.startswith('J'):require(st['dir_key_expected']==lock['J']['coeff_key'],'J key')
            out['records']+=32
        out['mean'][h]={t:dict(zip(MET,a.mean((0,1)).tolist())) for t,a in z.items()}
        out['probe'][h]=probe(read(p/f'closure510_{h}.json'))
        factors[h]=measures(z)
    factors['H']={k:v-factors['gs'][k] for k,v in factors['nerf'].items()}
    for h,r in factors.items():
        out['contrasts'][h]={k:{m:stats(v[:,:,i],boot) for i,m in enumerate(MET)} for k,v in r.items()}
    ref=d['host_diff_psnr']
    for k,q in ref.items():
        v=out['contrasts']['H'][k]['psnr']
        for field,target in [('values','values'),('mean','mean'),('ci','ci_boot'),('groups','groups'),('seeds','bySeed')]:
            np.testing.assert_allclose(v[field],q[target],atol=1e-10,rtol=0)
    out['checked_host_contrasts']=len(ref)
    for k in ('j','m'):
        f=lambda m:out['contrasts']['H'][k+m]['psnr']['mean']
        out[k+'_order_reversal']={a:f(a+'0')*f(a+'1')<0 for a in ['E','C']}
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--out',type=Path)
    ap.add_argument('--reference',type=Path)
    a=ap.parse_args()
    r=run(a.repo)
    if a.reference:
        def compare(x,y):
            if isinstance(x,dict):
                require(x.keys()==y.keys(),'keys')
                for k in x:
                    if k!='hashes':compare(x[k],y[k])
            elif isinstance(x,(float,list)) and not isinstance(x,str):
                if isinstance(x,list) and any(isinstance(u,str) for u in x):require(x==y,'strings')
                else:np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-12)
            else:require(x==y,'value')
        compare(r,read(a.reference))
    if a.out:dump(a.out,r)
    print('OK:',r['records'],'records,',r['checked_host_contrasts'],'host contrasts')
    for h in HOSTS:
        s=r['probe'][h]
        print(h,'pooled/equal-frame/0116-share/omit-0116',s['pooled'],s['equal_frame'],s['near_0116_share'],s['leave_one_out']['0116'])
