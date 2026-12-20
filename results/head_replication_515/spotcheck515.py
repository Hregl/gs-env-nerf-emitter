"""Independent spot check: saved novel EXR vs official metric code, fixed view 0009 seed0;
and saved relight frame 0000 files vs official ComputePSNR result JSON (no re-render)."""
import argparse, gc, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('D:/projPaperNew').resolve()
RUN=ROOT/'results/head_replication_515'
OUT=ROOT/'third_party/nerf-emitter-main/outputs/synthetic/head_replication_515'
ENVS=['lythwood','ballroom','cathedral_prerotate']
SYSTEMS=['Nold','123_SU','123_J','2027_SU','2027_J','3407_SU','3407_J']

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def exr_rgb(path):
    import cv2
    a=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if a is None: raise RuntimeError(('bad exr',path))
    a=np.asarray(a,dtype=np.float32)
    return np.ascontiguousarray(a[...,2::-1])

def relight_checks(group,arm):
    d=RUN/group; res={}
    for e in ENVS:
        rows=load(d/'export'/e/f'{arm}.json')['rows']
        off=load(d/'relight'/'official'/e/f'{arm}.json')['results']
        cred=load(d/'relight'/'credentials'/f'credentials_{e}_{arm}.json')
        offpath=d/'relight'/'official'/e/f'{arm}.json'
        rmean={k:float(np.mean([r[k] for r in rows])) for k in ('psnr','ssim','lpips','mape')}
        diffs={k:float(rmean[k]-off[k]) for k in rmean}
        row=next(r for r in rows if r['frame']=='0000')
        rp=Path(row['raw_rgb_npy'])
        arr=np.load(rp)
        res[e]={
          'official_path':str(offpath),'official_sha_matches_credential':sha(offpath)==cred['process']['official_result_sha256'],
          'row_mean':rmean,'official_mean':{k:float(off[k]) for k in rmean},
          'row_minus_official':diffs,'max_abs_diff':max(abs(x) for x in diffs.values()),
          'saved_frame_0000_npy':str(rp),'saved_npy_exists':rp.is_file(),
          'saved_npy_sha256':sha(rp) if rp.is_file() else None,
          'saved_npy_shape':list(arr.shape),'saved_npy_finite':bool(np.isfinite(arr).all()),
        }
    return res

def check(sy):
    import torch
    import head_common514 as c
    import head_guard514 as G
    lock=load(RUN/'endpoints515.json')
    if sy=='Nold':
        group='Nold'; arm='Nold'; seed=0
    else:
        seed,arm=sy.split('_'); seed=int(seed); group='s'+str(seed)
    c.RESULTS=RUN/group; c.OUT_ROOT=OUT/group; c.TRAIN513_LOGS=c.RESULTS/'logs'
    if sy!='Nold': c.load_reference=lambda: lock['seeds'][str(seed)]
    wdir=RUN/'verify'/'credentials'/group
    wdir.mkdir(parents=True,exist_ok=True)
    G.install('novel')
    ctx=c.load_arm(arm,'novel',witness_dir=wdir,require_guard=False)
    pipeline=ctx['pipeline']; dm=ctx['dm']; device=pipeline.device
    export=load(RUN/group/'export'/'novel'/f'{arm}.json')
    row={(r['frame'],int(r['seed'])):r for r in export['rows']}[('0009',0)]
    i=c.TEST.index('0009')
    _,batch=dm.fixed_indices_eval_dataloader.get_data_from_image_idx(i)
    if int(batch['image_idx'])!=int(i): raise RuntimeError(('index',sy))
    obs=batch['image'].detach().cpu().numpy().astype(np.float32)
    m=batch['mask'].detach().cpu().numpy()
    if m.ndim==3: m=m[...,0]
    mask=m>0.5
    den_path=Path(row['den_exr']); raw_path=Path(row['raw_exr'])
    if sha(den_path)!=row['den_exr_sha256']: raise RuntimeError(('den sha',sy))
    if sha(raw_path)!=row['raw_exr_sha256']: raise RuntimeError(('raw sha',sy))
    den=exr_rgb(den_path); raw=exr_rgb(raw_path)
    b2=c.clone_batch(batch); o_den={'rgb':torch.as_tensor(den,dtype=torch.float32,device=device)}
    met_den,_=pipeline.model.get_image_metrics_and_images(o_den,b2)
    b3=c.clone_batch(batch); o_raw={'rgb':torch.as_tensor(raw,dtype=torch.float32,device=device)}
    met_raw,_=pipeline.model.get_image_metrics_and_images(o_raw,b3)
    fgd=c.fg_metrics(den,obs[...,:3],mask); fgr=c.fg_metrics(raw,obs[...,:3],mask)
    got={'psnr':float(met_den['psnr']),'ssim':float(met_den['ssim']),'lpips':float(met_den['lpips']),
         'fg_srgb_mae':float(fgd['fg_srgb_mae']),'raw_psnr':float(met_raw['psnr']),
         'raw_ssim':float(met_raw['ssim']),'raw_lpips':float(met_raw['lpips']),
         'raw_fg_srgb_mae':float(fgr['fg_srgb_mae'])}
    diffs={k:float(got[k]-float(row[k])) for k in got if k in row}
    tol_ok=all(abs(d)<= (1e-5 if k in ('fg_srgb_mae','raw_fg_srgb_mae') else 1e-4) for k,d in diffs.items())
    rel=relight_checks(group,arm)
    rel_ok=all(v['saved_npy_exists'] and v['saved_npy_finite'] and v['official_sha_matches_credential'] and v['max_abs_diff']<=1e-4 for v in rel.values())
    out={'system':sy,'fixed_novel_view':'0009','seed':0,'den_exr_sha_matches':True,
         'raw_exr_sha_matches':True,'export':{k:float(row[k]) for k in got if k in row},
         'recomputed':got,'diff':diffs,'novel_tolerance_ok':tol_ok,
         'relight_fixed_frame_0000':rel,'relight_official_ok':rel_ok,
         'all_ok':bool(tol_ok and rel_ok)}
    (RUN/'verify'/f'spot_{sy}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(sy,'all_ok',out['all_ok'],'max_novel_diff',max(abs(x) for x in diffs.values()),
          'relight_max_official_diff',max(v['max_abs_diff'] for v in rel.values()),flush=True)
    del ctx,pipeline,dm; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if not out['all_ok']: raise SystemExit(1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--system',required=True); ap.add_argument('--all',action='store_true')
    a=ap.parse_args()
    if a.all:
        script=str(Path(__file__).resolve())
        for sy in SYSTEMS:
            cmd=[sys.executable,script,'--system',sy]
            log=RUN/'verify'/f'spot_{sy}.log'; log.parent.mkdir(parents=True,exist_ok=True)
            with open(log,'w',encoding='utf-8') as lf:
                rc=subprocess.call(cmd,cwd=str(ROOT),stdout=lf,stderr=subprocess.STDOUT)
            if rc!=0: raise SystemExit(('spot failed',sy,rc,str(log)))
        res={sy:load(RUN/'verify'/f'spot_{sy}.json') for sy in SYSTEMS}
        summary={'systems':SYSTEMS,'all_ok':all(x['all_ok'] for x in res.values()),
                 'novel_fixed_view':'0009','novel_seed':0,'relight_fixed_frame':'0000',
                 'max_novel_abs_diff':max(max(abs(v) for v in x['diff'].values()) for x in res.values()),
                 'max_relight_official_abs_diff':max(v['max_abs_diff'] for x in res.values() for v in x['relight_fixed_frame_0000'].values())}
        (RUN/'verify'/'spotcheck515.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(summary,indent=2))
        return
    check(a.system)
if __name__=='__main__': main()
