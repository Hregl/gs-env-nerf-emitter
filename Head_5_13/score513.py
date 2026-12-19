"""Paired internal scores. A rendering seed is never counted as an independent training replicate."""
import argparse,json
from pathlib import Path
import numpy as np
FRAMES='0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191'.split()
ARMS=['N','A','J','SF','SU']
MET=['psnr','ssim','lpips','fg_srgb_mae','fg_srgb_psnr','fg_srgb_psnr_raw']
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(file):
    def unique(rows):
        need(len(rows)==len(dict(rows)),('duplicate',str(file)))
        return dict(rows)
    return json.loads(file.read_text(encoding='utf-8-sig'),object_pairs_hook=unique)
def load_scores(r,arm,historical=False):
    protocol=dict(mode='eval',spp=256,spp_per_batch=64,seeds=[1,1001],filter='box',eval_use_mask=True,
                  power_of_two=False,primal_spp_mult=1,denoise='optix_plain_no_gbuffer',
                  seed_sequences={'1':[1,2,3,4],'1001':[1001,1002,1003,1004]})
    for k,v in protocol.items():need(r.get(k)==v,(arm,k))
    need(set(r['frames'])==set(FRAMES),'frame set')
    x=[]
    for i,f in enumerate(FRAMES):
        b=r['frames'][f]
        need(b['file']==f and b['group']==90*(i//4) and set(b['seeds'])=={'1','1001'},f)
        one=[]
        for s in ['1','1001']:
            z=b['seeds'][s]
            need('error' not in z and z['wall_s']>0,(f,s))
            if historical and arm in ['A','N','Nold']:
                need((r['host'],r['mix'])==(('gs','gs') if arm=='A' else ('nerf','full')),'historical host')
            elif arm in ['A','J','SF','SU']:need(z.get('nerf_queries')==0,(arm,'NeRF radiance'))
            elif arm in ['N','Nold']:need(z.get('nerf_queries',0)>0,(arm,'missing native queries'))
            one.append([z[k] for k in MET])
        x.append(one)
    x=np.array(x,float)
    need(x.shape==(16,2,len(MET)) and np.isfinite(x).all(),'nonfinite')
    return x

def contrast(a,b,idx):
    result={}
    for i,k in enumerate(MET):
        q=(a-b)[:,:,i]
        y=q.mean(1)
        result[k]=dict(mean=float(y.mean()),median=float(np.median(y)),
            ci=np.percentile(y[idx].mean(1),[2.5,97.5]).tolist(),groups=y.reshape(4,4).mean(1).tolist(),
            render_seeds=q.mean(0).tolist(),per_frame=dict(zip(FRAMES,y.tolist())),positive=int((y>0).sum()))
    return result
def run(folder,historical=False):
    z={};hashes=set();root=None
    for t in ARMS+['Nold']:
        if historical:
            name=('nerf_N' if t in ['N','Nold'] else 'gs_'+t)+'256.json'
        else:name=t+'256.json'
        r=read(folder/name)
        need(r['light']==('N' if t=='Nold' else t)+'256',name)
        if not historical:
            v=r['run513']
            need(v['arm']==t and v['step']==2319 and v['reloaded'] is True,(name,'endpoint binding'))
            key=v['checkpoint_sha256']
            need(len(key)==64 and key not in hashes,(name,'checkpoint reuse'))
            hashes.add(key)
            if t!='Nold':
                need(v['n_mi_updates']==320 and v['train_seed']==42,(name,'schedule'))
                if root is None:root=v['u0_sha256']
                need(len(root)==64 and v['u0_sha256']==root,(name,'unpaired initialization'))
        z[t]=load_scores(r,t,historical)
    pairs=[(t,'N') for t in ARMS[1:]]+[(t,'Nold') for t in (['SF','SU'] if historical else ['SF','SU','N'])]+[('J','A'),('SF','J'),('SU','J'),('SF','SU')]
    idx=(np.random.default_rng(513).integers(0,4,(10000,4,4))+4*np.arange(4)[None,:,None]).reshape(-1,16)
    return dict(scope='historical frozen §5.12 only' if historical else '§5.13 internal u320, one training seed',
        means={t:dict(zip(MET,x.mean((0,1)).tolist())) for t,x in z.items()},
        paired={t+'-'+u:contrast(z[t],z[u],idx) for t,u in pairs},primary=None if historical else 'SF-N')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--eval-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--historical512',action='store_true')
    a=p.parse_args()
    res=run(a.eval_dir,a.historical512)
    if a.historical512:
        for k,v in [('SF-N',-2.6464709639549255),('SU-N',-3.221062481403351)]:
            need(abs(res['paired'][k]['psnr']['mean']-v)<1e-5,k)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(res['scope'])
    for k in ['SF-N','SU-N']:
        t=res['paired'][k]['psnr']
        print(k,t['mean'],t['ci'],t['positive'])
