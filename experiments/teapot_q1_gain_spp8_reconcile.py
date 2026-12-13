"""Compare the §2.88 low-spp gain estimate with Q1 definitions.

For the same initial near shell and five training views, rerender at spp=8
(the §2.88 setting) and compute pooled RGB LS, per-pixel mean-RGB LS, and
Rec.709-luma LS using both the CV2 images and the datamanager batches.  This
reconciles the old 0.2518 scalar with the Q1 effective-64-spp result.
"""
import json
import os

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT = r"D:/projPaperNew/results/teapot_q1_gain_sweep/spp8_reconcile.json"
SPP = 8


def gains(P, G, m):
    p = P[m].astype(np.float64); g = G[m].astype(np.float64)
    pg, gg = p.mean(1), g.mean(1)
    lp = p @ np.array([0.2126, 0.7152, 0.0722])
    lg = g @ np.array([0.2126, 0.7152, 0.0722])
    return {"rgb_pooled": float((p*g).sum()/(p*p).sum()),
            "mean_rgb_scalar": float((pg*gg).sum()/(pg*pg).sum()),
            "luma_rec709": float((lp*lg).sum()/(lp*lp).sum()),
            "mean_intensity_ratio": float(g.mean()/p.mean()),
            "n_pixels": int(m.sum())}


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis='none'; cfg.pipeline.env_map_path=None; cfg.pipeline.gs_env_checkpoint=None; cfg.pipeline.datamanager.dataparser.load_mask=True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode='test')
    env=pipeline.sdf_scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    ck=torch.load(SHELL,map_location='cpu',weights_only=False)
    gs=GaussianEnv(*(ck[k].double().to('cuda') for k in ('centers','scales','quats','opacities','sh')))
    idx=AngularIndex(gs,(0.,0.,0.),float(ck['meta']['radius']),0.6,support='sigma3')
    k=min(idx.k_bin,max(64,idx.k_req))
    env.set_gs(gs,QueryConfig(max_depth=2,support='sigma3',chunk_size=8192,
                              fast_topk=True,candidate_k=k),float(pipeline.scene_scale),idx)
    cams=pipeline.datamanager.mi_train_dataset.cameras
    files=sorted(f for f in os.listdir(os.path.join(DATA,'images')) if f.endswith('.exr'))
    records=[]
    pooled_num = {"rgb": 0.0, "mean_rgb": 0.0, "luma": 0.0}
    pooled_den = {"rgb": 0.0, "mean_rgb": 0.0, "luma": 0.0}
    for v in range(5):
        sensor=pipeline.get_mi_sensor(cams,v)
        P=np.asarray(render_aggregate(pipeline.sdf_scene,sensor=sensor,spp=SPP,
                                      spp_per_batch=SPP,seed=0))[...,:3].astype(np.float64)
        batch=pipeline.datamanager.cached_train[v]
        Gdm=batch['image'].cpu().numpy().astype(np.float64)
        Mdm=batch['mask'][...,0].cpu().numpy()>0.5
        Gcv=cv2.imread(os.path.join(DATA,'images',files[v]),cv2.IMREAD_UNCHANGED)[...,:3][...,::-1].astype(np.float64)
        Mcv=cv2.imread(os.path.join(DATA,'masks',files[v].replace('.exr','.png')),cv2.IMREAD_UNCHANGED)[...,0]>128
        row={'view':v,'dm':gains(P,Gdm,Mdm),'cv':gains(P,Gcv,Mcv)}
        records.append(row)
        pm=P[Mcv].astype(np.float64); gm=Gcv[Mcv].astype(np.float64)
        ym=pm.mean(1); yg=gm.mean(1)
        lp=pm @ np.array([0.2126,0.7152,0.0722]); lg=gm @ np.array([0.2126,0.7152,0.0722])
        for key,x,y in (("rgb",pm,gm),("mean_rgb",ym,yg),("luma",lp,lg)):
            pooled_num[key] += float((x*y).sum()); pooled_den[key] += float((x*x).sum())
        np.savez_compressed(f'D:/projPaperNew/results/teapot_q1_gain_sweep/spp8_v{v}.npz', P=P, GT=Gcv, mask=Mcv)
        print(v,'dm',row['dm'],'cv',row['cv'])
    pooled={f'pooled_{key}': pooled_num[key]/max(pooled_den[key],1e-12) for key in pooled_num}
    for src in ('dm','cv'):
        for kind in ('rgb_pooled','mean_rgb_scalar','luma_rec709'):
            vals=[r[src][kind] for r in records]
            pooled[f'{src}_{kind}_mean_per_view']=float(np.mean(vals))
    json.dump({'spp':SPP,'seed':0,'index_k':k,'views':records,'summary':pooled},open(OUT,'w'),indent=2)
    print('summary',pooled,'wrote',OUT)


if __name__=='__main__': main()
