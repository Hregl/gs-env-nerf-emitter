"""Recompute §5.11 using only the archived JSON. No imports from the experiment repo."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

BASE = 'd0b613b10cc915acc1083b746b9c93cb4ff49f4a'
FRAMES='0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191'.split()
TRAIN='0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196'.split()
HOSTS=['gs','nerf']
TAGS='A S N J JB JR JE JC JBC JRC JEC JClear'.split()
SEEDS=[1,1001]
MET='psnr fg_srgb_psnr fg_srgb_psnr_raw fg_srgb_mae ssim lpips'.split()
OLD=Path('results/head_partition_511')
def need(g,msg):
    if not g: raise ValueError(msg)
def read(p):
    def pairs(v):
        a=dict(v)
        need(len(a)==len(v),('duplicate key',str(p)))
        return a
    return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=pairs)
def dump(p,v):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def same(x,y,key='ref'):
    if isinstance(x,dict):
        need(isinstance(y,dict) and x.keys()==y.keys(),key)
        for k in x: same(x[k],y[k],key+'.'+k)
    elif isinstance(x,list):
        need(isinstance(y,list) and len(x)==len(y),key)
        for i,(a,b) in enumerate(zip(x,y)): same(a,b,key+'.'+str(i))
    elif type(x) is float:
        need(np.isfinite(x) and np.isclose(x,y,rtol=1e-11,atol=1e-11),(key,x,y))
    else: need(x==y,(key,x,y))
def index(seed):
    return (np.random.default_rng(seed).integers(0,4,(10000,4,4))+4*np.arange(4)[None,:,None]).reshape(-1,16)
def stats(x,idx):
    need(x.shape==(16,2) and np.isfinite(x).all(),'unpaired')
    y=x.mean(1)
    return dict(mean=float(y.mean()),ci=np.percentile(y[idx].mean(1),[2.5,97.5]).tolist(),
                groups=y.reshape(4,4).mean(1).tolist(),seeds=x.mean(0).tolist(),median=float(np.median(y)),
                positive=int((y>0).sum()),values=y.tolist(),loo_mean_range=[float(v(y.sum()-y)/15) for v in (np.min,np.max)])
def validate(d,h,t,pure=False):
    for k,v in dict(host=h,light=t+'256',mode='eval',spp=256,spp_per_batch=64,
                    seeds=SEEDS,filter='box',eval_use_mask=True,power_of_two=False,primal_spp_mult=1,
                    seed_sequences={str(s):list(range(s,s+4)) for s in SEEDS},denoise='optix_plain_no_gbuffer').items():
        need(d.get(k)==v,(h,t,k))
    need(set(d['frames'])==set(FRAMES),'frame list')
    a=[]
    for i,f in enumerate(FRAMES):
        b=d['frames'][f]
        need(b['group']==90*(i//4) and b['file']==f and set(b['seeds'])=={'1','1001'},(h,t,f))
        row=[]
        for s in SEEDS:
            u=b['seeds'][str(s)]
            st=u.get('stats') or {}
            need('error' not in u and u['wall_s']>0 and not any(st.get(k) for k in
                ('mismatch','desync','strategy_mismatch')),(h,t,f,s))
            if pure: need(u.get('nerf_queries')==0,(h,t,'NeRF queries'))
            row.append([u[m] for m in MET])
        a.append(row)
    a=np.array(a,float)
    need(a.shape==(16,2,len(MET)) and np.isfinite(a).all(),(h,t,'metric'))
    return a
def contrasts(z):
    b=(z['JB']-z['J']+z['JE']-z['JR']+z['JBC']-z['JC']+z['JEC']-z['JRC'])/4
    r=(z['JR']-z['J']+z['JE']-z['JB']+z['JRC']-z['JC']+z['JEC']-z['JBC'])/4
    e=(z['JE']-z['J']+z['JEC']-z['JC'])/2
    c=(z['JC']-z['J']+z['JEC']-z['JE'])/2
    inter=(z['JE']-z['JB']-z['JR']+z['J']+z['JEC']-z['JBC']-z['JRC']+z['JC'])/2
    np.testing.assert_allclose(b+r,e,atol=1e-11,rtol=0)
    np.testing.assert_allclose(e+c,z['JEC']-z['J'],atol=1e-11,rtol=0)
    return {'B':b,'R':r,'E':e,'C':c,'IntBR':inter,'JC-J':z['JC']-z['J'],
            'JClear-J':z['JClear']-z['J'],'N-J':z['N']-z['J']}
def camera(d):
    out={}
    for key in ('n','absY','sumsq_Y'):
        a=np.zeros((16,3))
        for i,f in enumerate(FRAMES):
            for seed in SEEDS:
                st=d['frames'][f]['seeds'][str(seed)]['stats']
                t=st['partition511']
                for j,k in enumerate(('C_blocked','C_shell','C_other')):
                    row=st['path_stats']['rows'].get(k,{})
                    need(t[k]==row.get('n',0),('C count',f,seed,k))
                    if t[k]: a[i,j]+=row[key]
        need((a.sum(1)>0).all() and (a>=0).all(),key)
        share=a[:,0]/a.sum(1)
        out[key]=dict(totals=a.sum(0).tolist(),blocked_pooled=float(a[:,0].sum()/a.sum()),
                      blocked_equal=float(share.mean()),blocked_per_frame=share.tolist(),
                      frame_share=(a.sum(1)/a.sum()).tolist())
    return out
def audit(repo):
    root=Path(repo)/OLD
    man=read(root/'manifest511.json')
    need(man['final_all_ok'] and len(man['eval']['records'])==24,'manifest')
    prior=read(root/'scores511.json')['summary']
    reg=read(root/'analysis511.json')['region_l20']['hosts']
    out=dict(commit=BASE,frames=FRAMES,sha256_lf={},n_records=0,contrast={},camera={},metrics={},region_archive={})
    eff={}
    idx=index(511)
    for h in HOSTS:
        z={}
        for t in TAGS:
            p=root/'eval'/f'{h}_{t}256.json'
            b=p.read_bytes().replace(b'\r\n',b'\n')
            sha=hashlib.sha256(b).hexdigest()
            need(man['eval']['records'][p.name]['sha256'] in (sha,hashlib.sha256(b.replace(b'\n',b'\r\n')).hexdigest()),p)
            out['sha256_lf'][p.name]=sha
            d=read(p)
            z[t]=validate(d,h,t,t in ['JClear','J','S'])
            out['n_records']+=32
            if t=='JBC': out['camera'][h]=camera(d)
        eff[h]=contrasts(z)
        y=eff[h]['JC-J'][:,:,0].mean(1)
        ix=np.argsort(-y)[:3]
        out['metrics'][h]=dict(top3=np.array(FRAMES)[ix].tolist(),top3_over_net=float(y[ix].sum()/y.sum()),
           top3_over_positive=float(y[ix].sum()/y[y>0].sum()),others_mean=float(np.delete(y,ix).mean()),
           means={k:v.mean((0,1)).tolist() for k,v in z.items()},order=MET)
        nonempty=np.isin(FRAMES,list(reg[h]['l20']['J']['core']['per_frame']))
        blocked=np.array(out['camera'][h]['n']['blocked_per_frame'])>0
        for name,m in [('L20_present',nonempty),('any_C_blocked',blocked)]:
            out['metrics'][h][name]=dict(frames=np.array(FRAMES)[m].tolist(),
                yes=float(y[m].mean()),no=float(y[~m].mean()),net_fraction=float(y[m].sum()/y.sum()))
        u=reg[h]['region_errors']
        out['region_archive'][h]={}
        for g,ref in u['J'].items():
            v=u['JC'][g]
            need(v['n_calls']==ref['n_calls']==32 and v['n_pixels']==ref['n_pixels']>0,g)
            out['region_archive'][h][g]={'pixels':ref['n_pixels'],'relative_change':{
                k:v[k]/ref[k]-1 for k in ['raw_mse','den_mse','raw_mae','den_mae']}}
    eff['H']={k:v-eff['gs'][k] for k,v in eff['nerf'].items()}
    for h,e in eff.items():
        out['contrast'][h]={}
        for k,v in e.items():
            q={m:stats(v[:,:,j],idx) for j,m in enumerate(MET)}
            same(q,prior[h][k],h+'.'+k)
            out['contrast'][h][k]=q
    x,y=[eff[h]['JC-J'][:,:,0].mean(1) for h in HOSTS]
    out['both_positive']=int(((x>0)&(y>0)).sum())
    out['median_frame_min']=float(np.median(np.minimum(x,y)))
    out['R_over_E_host']=float(eff['H']['R'][:,:,0].mean()/eff['H']['E'][:,:,0].mean())
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--reference',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    x=audit(a.repo)
    if a.reference:
        need(a.reference.resolve()!=a.out.resolve(),'cannot overwrite reference')
        same(x,read(a.reference))
    dump(a.out,x)
    print('OK',x['n_records'],'records, 144 metric contrasts, common positive',x['both_positive'])
