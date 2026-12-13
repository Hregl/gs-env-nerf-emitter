"""§5.2.9B native render: Q2 vs fast vs NeRF on one frozen-object frame."""
import argparse, json, os, sys, time
import numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1")
REPO=r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS=REPO+"/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CFG_NERF=REPO+"/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT=r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT=r"D:/projPaperNew/results/fast_query_52/render"
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['q2','fast','nerf','nerf_gs'],required=True)
    ap.add_argument('--stem',default='0017'); ap.add_argument('--seed',type=int,default=1); ap.add_argument('--spp',type=int,default=64)
    args=ap.parse_args(); os.makedirs(OUT,exist_ok=True)
    import mitsuba as mi; mi.set_variant('cuda_ad_rgb')
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0,r"D:/projPaperNew/tools")
    if args.mode=='fast':
        import head_gs_bounded_fast_eval  # noqa
        os.environ['GS_FAST_QUERY']='1'
        cfgp=CFG_GS
    elif args.mode=='q2':
        import head_gs_bounded_q2_eval  # noqa
        os.environ['GS_FAST_QUERY']='0'
        cfgp=CFG_GS
    elif args.mode=='nerf_gs':
        import head_gs_bounded_q2_eval  # noqa: GS light entry (unused) but keeps imports consistent
        os.environ['GS_FAST_QUERY']='0'
        cfgp=CFG_GS
    else:
        cfgp=CFG_NERF
    cfg=yaml.load(open(cfgp,encoding='utf-8'),Loader=yaml.Loader)
    cfg.vis='none'; cfg.load_dir=Path(cfgp).parent/'nerfstudio_models'
    cfg.pipeline.gs_env_checkpoint=Path(LIGHT) if args.mode!='nerf' else None
    cfg.pipeline.model.eval_use_mask=True
    cfg.pipeline.datamanager.dataparser.load_mask=True
    _,pipeline,_,step=eval_setup(None,_config=cfg,test_mode='test')
    scene=pipeline.sdf_scene; dm=pipeline.datamanager; rot=pipeline.rotater; env=scene.environment()
    if args.mode=='nerf_gs':
        import torch as _t
        from emitters.nerf import NeRFEmitter  # noqa: F401
        NERF_ARM=REPO+'/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt'
        ck=_t.load(NERF_ARM,map_location='cpu',weights_only=False)['pipeline']
        sd={k[len('_model.'):]:v for k,v in ck.items() if k.startswith('_model.')}
        pipeline.model.load_state_dict(sd,strict=True)
        p=pipeline.params
        for k in ('vmf.position','vmf.std','vmf.weight'):
            if k in ck and k in p:
                cur=p[k]; t=ck[k].float()
                try: p[k]=mi.TensorXf(t.numpy()) if isinstance(cur,mi.TensorXf) else mi.Float(t.numpy())
                except Exception: pass
        p.update()
        # swap the emitter to the NeRF field: drop the GS light
        env.gs_env=None
    files=[os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j=[k for k in range(len(files)) if files[k][:-4]==args.stem][0]
    batch=dm.cached_train[j]; obs=batch['image'].float().numpy(); H,W=obs.shape[:2]
    p=Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
    import cv2
    m=cv2.imread(str(p.parent.parent/'masks'/(p.stem+'.png')),cv2.IMREAD_GRAYSCALE)
    if m.shape[:2]!=(H,W): m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA)
    mask=m>127
    def srgb(x):
        x=np.clip(x,0,1); return np.clip(np.where(x<=0.0031308,12.92*x,1.055*np.power(x,1/2.4)-0.055),0,1)
    sensor=dm.mi_train_sensor_generator(j); idx=int(batch.get('image_idx',j))
    rot.apply_sdf_scene(scene,idx); rot.apply_mi_sensor(sensor,idx)
    if hasattr(env,'set_guiding_weight'): env.set_guiding_weight(mi.Float(np.ones(1,np.float32))) if False else None
    # warmup at low spp (rebuild sensor? use same spp small not possible; do one full warmup then timed)
    ts=[]
    img=None
    for it in range(2):
        torch.cuda.synchronize(); t0=time.perf_counter()
        img=render_aggregate(scene,sensor=sensor,spp=args.spp,spp_per_batch=64,power_of_two=False,seed=args.seed,params=pipeline.params)
        torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
    prgb=np.asarray(img,dtype=np.float32)[...,:3]
    d=srgb(prgb)[mask]-srgb(obs[...,:3])[mask]
    psnr=float(10*np.log10(1/max(float(np.mean(d*d)),1e-12)))
    rep={'mode':args.mode,'stem':args.stem,'seed':args.seed,'spp':args.spp,'step':int(step),
         'wall_s':ts,'wall_s_second':ts[1],'fg_psnr':psnr}
    np.savez_compressed(os.path.join(OUT,f'{args.mode}_{args.stem}_{args.seed}.npz'),rgb=prgb,obs=obs,mask=mask)
    json.dump(rep,open(os.path.join(OUT,f'{args.mode}_{args.stem}_{args.seed}.json'),'w'),indent=1)
    print(json.dumps(rep,indent=1)); print('DONE')
if __name__=='__main__': main()
