"""§4.15: can the training images alone choose the light/base scale s?

Parameterisation: capture light x s, linear base colour / s (the product is
unchanged); everything else frozen at the original u320 checkpoint A.  The 180
training views are split into two halves stratified by rotation group (2 views
per group per half).  A fixed per-frame foreground sRGB PSNR (32 spp, seed 0)
is maximised over s on one half and validated on the other; the halves are then
swapped.  NeRF, relight and the 20-frame test split are not used.

Outputs: results/teapot_scale_estimate/summary.json
"""
import os, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2, numpy as np, yaml, torch
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_scale_estimate"
KEY = "principled-bsdf.base_color.volume.data"
C0 = 0.28209479177387814
HALVES = {"H1": [0, 10, 45, 55, 90, 100, 135, 145],
          "H2": [30, 40, 75, 85, 120, 130, 165, 175]}
S = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
SPP = 32
def srgb(x):
    lim=0.0031308
    return np.clip(np.where(x>lim,1.055*np.maximum(x,0)**(1/2.4)-0.055,12.92*x),0,1)
def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    cfg=yaml.load(open(CFG,encoding="utf-8"),Loader=yaml.Loader); cfg.vis="none"
    cfg.load_dir=Path(os.path.dirname(CFG))/"nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask=False; cfg.pipeline.model.eval_use_mask=False
    _, pipeline, _, _ = eval_setup(None,_config=cfg,test_mode="test")
    scene=pipeline.sdf_scene; env=scene.environment(); dm=pipeline.datamanager; rot=pipeline.rotater
    sc=float(pipeline.scene_scale)
    ck=torch.load(LIGHT,map_location="cpu",weights_only=False)
    sh0=ck["sh"].double(); e0=torch.clamp(0.5+C0*sh0,min=0.0)
    def light_for(s):
        sh=((e0*s)-0.5)/C0
        g=GaussianEnv(ck["centers"].double().to("cuda"),ck["scales"].double().to("cuda"),
                      ck["quats"].double().to("cuda"),ck["opacities"].double().to("cuda"),sh.to("cuda"))
        return g
    g1=light_for(1.0)
    ix=AngularIndex(g1,(0.0,0.0,0.0),1.5,0.6,support="sigma3")
    qcfg=QueryConfig(max_depth=2,support="sigma3",chunk_size=8192,fast_topk=True,
                     candidate_k=min(ix.k_bin,max(64,ix.k_req)))
    base0=np.asarray(mi.TensorXf(pipeline.params[KEY])).astype(np.float32)
    train=[os.path.basename(str(x)) for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    def frame_psnr(j):
        sensor=dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene,j); rot.apply_mi_sensor(sensor,j)
        img=np.asarray(render_aggregate(scene,sensor=sensor,spp=SPP,spp_per_batch=256,seed=0)[...,:3]).astype(np.float32)
        gt=cv2.imread(os.path.join(DATA,"images",train[j]),cv2.IMREAD_UNCHANGED)[...,:3][...,::-1].astype(np.float32)
        m=cv2.imread(os.path.join(DATA,"masks",train[j].replace(".exr",".png")),cv2.IMREAD_UNCHANGED)[...,0]>128
        a=srgb(img); b=srgb(gt)
        se=((a[m]-b[m])**2).mean()
        return 10*np.log10(1/max(se,1e-12))
    res={}
    for s in S:
        env.set_gs(light_for(s),qcfg,sc,ix)
        pipeline.params[KEY]=mi.TensorXf(np.clip(base0/s,1e-5,1.0)); pipeline.params.update()
        row={}
        for h,frames in HALVES.items():
            row[h]=float(np.mean([frame_psnr(j) for j in frames]))
        res[str(s)]=row
        print(s,row,flush=True)
    env.set_gs(g1,qcfg,sc,ix)
    pipeline.params[KEY]=mi.TensorXf(base0); pipeline.params.update()
    def pick(half):
        return max(S,key=lambda s: res[str(s)][half])
    s1,s2=pick("H1"),pick("H2")
    # validate each selection on the other half
    rep={"s_grid":S,"scores":res,"selected_H1":s1,"selected_H2":s2,
         "cross":{f"{s1}_on_H2":res[str(s1)]["H2"],f"{s2}_on_H1":res[str(s2)]["H1"],
                  f"{s1}_on_H1":res[str(s1)]["H1"],f"{s2}_on_H2":res[str(s2)]["H2"]}}
    for h in ("H1","H2"):
        v=[res[str(s)][h] for s in S]
        rep[f"range_{h}"]=float(max(v)-min(v))
    print(json.dumps(rep,indent=1))
    json.dump(rep,open(os.path.join(OUT,"summary.json"),"w"),indent=2)
    print("wrote",OUT)
if __name__=="__main__": main()
