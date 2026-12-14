"""Recompute §5.8 from public eval JSONs. No scene data or GPU required."""
import argparse
import json
from pathlib import Path
import numpy as np

BASE = '44b97bb1d3f7fc036e64683345df04da7d635ec6'
LIGHT = '83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163'
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
CALIB = "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
HOSTS = ('gs','nerf')
TAGS = 'A256 O256 A1024 O1024 A4096 N256'.split()
MET = 'psnr fg_srgb_psnr fg_srgb_psnr_raw fg_srgb_mae ssim lpips wall_s'.split()
SEEDS = [1,1001]
def require(ok, where):
    if not ok:
        raise ValueError(str(where))

def read(file):
    def pairs(kv):
        d = dict(kv)
        require(len(d)==len(kv),('duplicate key',file))
        return d
    return json.loads(Path(file).read_text(encoding='utf-8-sig'),object_pairs_hook=pairs)

def write(file,d):
    Path(file).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def same(a,b):
    if isinstance(a,dict):
        require(a.keys()==b.keys(),'dictionary keys')
        for k,v in a.items():
            same(v,b[k])
    elif isinstance(a,list):
        require(len(a)==len(b),'list length')
        for x,y in zip(a,b):
            same(x,y)
    elif isinstance(a,(int,float)):
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=False)
    else:
        require(a==b,(a,b))

def scores(directory,h,t,spp=256):
    p=Path(directory)/(h+'_'+t+'.json')
    d=read(p)
    for key,exp in dict(host=h,light=t,spp=spp,spp_per_batch=64,mode='eval',
                        seeds=SEEDS,filter='box',eval_use_mask=True,primal_spp_mult=1,
                        power_of_two=False,denoise='optix_plain_no_gbuffer',
                        seed_sequences={str(s):list(range(s,s+spp//64)) for s in SEEDS}).items():
        require(d[key]==exp,(p,key,d[key]))
    require(set(d['frames'])==set(FRAMES),('frame set',p))
    a=[]
    for i,f in enumerate(FRAMES):
        x=d['frames'][f]
        require(x['file']==f and x['group']==90*(i//4) and set(x['seeds'])=={'1','1001'},(p,f))
        row=[]
        for s in SEEDS:
            item=x['seeds'][str(s)]
            st=item.get('stats') or {}
            require('error' not in item and not st.get('desync') and not st.get('mismatch'),(p,f,s))
            row.append([item[k] for k in MET])
        a.append(row)
    a=np.array(a,float)
    require(np.isfinite(a).all() and np.all(a[:,:,-1]>0),p)
    return a

def summary(q,seed=59):
    # The same resample on all modes and hosts. Frame is the independent unit.
    p=q[:,:,0].mean(1)
    idx=(np.random.default_rng(seed).integers(0,4,(10000,4,4))+np.arange(4)[None,:,None]*4).reshape(-1,16)
    return dict(mean=dict(zip(MET,q.mean((0,1)).tolist())),median_db=float(np.median(p)),
                wins=int((p>0).sum()),ci_db=np.percentile(p[idx].mean(1),[2.5,97.5]).tolist(),
                seed_db=q[:,:,0].mean(0).tolist(),group_db=p.reshape(4,4).mean(1).tolist(),
                frame_db=dict(zip(FRAMES,p.tolist())))

def audit(repo):
    root=Path(repo)/'results/head_sampling_58'
    ref=read(root/'scores58.json')
    modes=read(root/'summary58.json')['modes']
    out=dict(commit=BASE,eval_records=0,hosts={})
    extra={}
    for h in HOSTS:
        z={}
        raw={}
        for t in TAGS:
            d=read(root/'eval'/(h+'_'+t+'.json'))
            require(d['light_sha256']==LIGHT and d['mix']=={'O':'mix57','N':'full','A':'gs'}[t[0]],(h,t))
            z[t]=scores(root/'eval',h,t,int(t[1:]))
            out['eval_records']+=int(np.prod(z[t].shape[:2]))
            same(dict(zip(MET,z[t].mean((0,1)).tolist())),ref[h]['absolute_mean'][t])
            rows=modes[h][t]['frames']
            M,C,V=np.array([[rows[f][k] for k in ('M','C','V')] for f in FRAMES]).T
            np.testing.assert_allclose(M,C+V,atol=1e-12)
            raw[t]=float(np.mean(-10*np.log10(M)))
        pairs='O256-A256 O1024-A1024 A1024-A256 O1024-O256 A4096-A1024 A4096-A256 A256-N256 A1024-N256 A4096-N256'.split()
        dif={k:z[k.split('-')[0]]-z[k.split('-')[1]] for k in pairs}
        dif['gap_shrink']=dif['O256-A256']-dif['O1024-A1024']
        v={k:summary(q,58) for k,q in dif.items()}
        for k,m in v.items():
            for name in m:
                same(m[name],ref[h][k][name])
        extra[h]=z['N256']-z['O256']
        v['N256-O256']=summary(extra[h])
        main=read(root/'native'/('replay58_'+h+'.json'))
        probe=read(root/('probes58_'+h+'.json'))
        n,b=probe['origins'],probe['nband']
        ids=np.arange(n)
        old_idx=np.repeat(ids,3*b)
        true_idx=np.tile(np.repeat(ids,b),3)
        diag={}
        for f,x in main['frames'].items():
            a,o=x['A_native'],x['O_native']
            for k in ('n_active','n_wavefront','obj','cam','inside_obj','A0'):
                require(a[k]==o[k],(h,f,k))
            # lit = (~A0) & (~T0). These are counts, not energy shares.
            def zeroA_liveT(w):
                return w['n_active']-w['T0']-w['lit']
            p=probe['frames'][f]
            require(p['n_probe']==len(true_idx),'probe count')
            diag[f]=dict(inside_object=a['inside_obj'],T0_A=a['T0'],T0_O=o['T0'],
                zero_A_live_recorded_T_A=zeroA_liveT(a),zero_A_live_recorded_T_O=zeroA_liveT(o),
                fraction_of_inside_object=zeroA_liveT(o)/a['inside_obj'],
                delta_T0_equals_count=(a['T0']-o['T0']==zeroA_liveT(o)),
                old_okline=p['conditions']['old']['coverage'],
                N_both_rel=x['probes']['both']['N'],N_rotation_only=x['probes']['rotation']['N'])
        fp=[read(root/'fp58'/('fp_'+h+'_'+k+'.json'))['hashes'] for k in ['A256','N256']]
        seq=lambda q:[(e['call'],e['n'],e['p_sha16'],e['wi_sha16'],e['T_sha16']) for e in q]
        out['hosts'][h]=dict(scores=v,raw_linear_mean_frame_psnr=raw,
            time_N256_over_A256=z['N256'][:,:,-1].sum()/z['A256'][:,:,-1].sum(),
            time_N256_over_A4096=z['N256'][:,:,-1].sum()/z['A4096'][:,:,-1].sum(),
            warmup_A_N_fingerprints_equal=(len(fp[0])==4 and seq(fp[0])==seq(fp[1])),
            probe_ids=dict(same=int((old_idx==true_idx).sum()),total=len(true_idx)),
            replay=diag)
    out['host_difference_N_minus_O']=summary(extra['nerf']-extra['gs'])
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--repo',required=True)
    a.add_argument('--out')
    a.add_argument('--check')
    args=a.parse_args()
    report=audit(args.repo)
    if args.check:
        same(report,read(args.check))
        print('reference check OK')
    if args.out:
        write(args.out,report)
    print('records',report['eval_records'])
    for h,v in report['hosts'].items():
        print(h,'N-O',v['scores']['N256-O256'],'N/A time',v['time_N256_over_A256'])
        print(v['probe_ids'],[(k,u['T0_A'],u['T0_O'],u['zero_A_live_recorded_T_O']) for k,u in v['replay'].items()])
