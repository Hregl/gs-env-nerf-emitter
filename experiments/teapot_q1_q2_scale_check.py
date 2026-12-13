"""Verify Q2 is an exact global scale of Q1 at spp8, on one test frame."""
import os
import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
INIT_SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
GAIN_SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k_gain.pt"
Q1_FLOAT = r"D:/projPaperNew/results/teapot_q1_gain_sweep/spp8_test00_pred.npy"
VIEW_POS = 0
SPP = 8


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis="none"; cfg.pipeline.env_map_path=None; cfg.pipeline.gs_env_checkpoint=None
    _,p,_,_=eval_setup(None,_config=cfg,test_mode="test")
    env=p.sdf_scene.environment(); env.set_guiding_weight(mi.Float(1.0)); s=float(p.scene_scale)
    cam=p.datamanager.eval_dataset.cameras
    sensor=p.get_mi_sensor(cam,VIEW_POS)
    init=torch.load(INIT_SHELL,map_location='cpu',weights_only=False)
    gain=torch.load(GAIN_SHELL,map_location='cpu',weights_only=False)
    dev='cuda'
    gs=GaussianEnv(*(gain[k].double().to(dev) for k in ('centers','scales','quats','opacities','sh')))
    idx=AngularIndex(gs,(0.,0.,0.),float(gain['meta']['radius']),0.6,support='sigma3')
    qcfg=QueryConfig(max_depth=2,support='sigma3',chunk_size=8192,fast_topk=True,
                     candidate_k=min(idx.k_bin,max(64,idx.k_req)))
    env.set_gs(gs,qcfg,s,idx)
    actual=np.asarray(render_aggregate(p.sdf_scene,sensor=sensor,spp=SPP,spp_per_batch=SPP,seed=0))[...,:3].astype(np.float32)
    q1=np.load(Q1_FLOAT).astype(np.float32)
    ratio=np.divide(actual,q1,out=np.zeros_like(actual),where=q1>1e-6)
    print('Q2 vs Q1 input on 0180: max abs diff actual - 0.2518*Q1',float(np.abs(actual-0.2518*q1).max()))
    print('ratio actual/Q1 mean %.6f median %.6f'%(float(ratio[q1>1e-6].mean()),float(np.median(ratio[q1>1e-6]))))
    print('gain checkpoint meta',gain.get('meta'))

if __name__=='__main__': main()
