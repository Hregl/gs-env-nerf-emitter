"""§4.13: model vs observed pose difference at matched points.

Renders the eight 90/180 frames (64 spp, no denoise), and for the matched
ordinary points of regions 2 and 5 compares, in the same per-pixel linear
luminance units, the model change P90-P180 with the observed change
Y90-Y180.  Also reports the per-pair excess and its sign.

Outputs: results/teapot_light_split/pose_observed.json
"""
import os, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2, numpy as np, yaml
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_light_split"
FRAMES = [45, 55, 65, 75, 90, 100, 110, 120]
SPP = 64
def lum(x): return x[...,0]*.2126+x[...,1]*.7152+x[...,2]*.0722
def exr(p):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); return im[...,:3][...,::-1].astype(np.float32)
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg=yaml.load(open(CFG,encoding="utf-8"),Loader=yaml.Loader); cfg.vis="none"
    cfg.load_dir=Path(os.path.dirname(CFG))/"nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask=False; cfg.pipeline.model.eval_use_mask=False
    _, pipeline, _, _ = eval_setup(None,_config=cfg,test_mode="test")
    scene=pipeline.sdf_scene; dm=pipeline.datamanager; rot=pipeline.rotater
    train=[os.path.basename(str(x)) for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    pred={}
    for j in FRAMES:
        sensor=dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene,j); rot.apply_mi_sensor(sensor,j)
        img=render_aggregate(scene,sensor=sensor,spp=SPP,spp_per_batch=256,seed=0)
        pred[j]=np.asarray(img[...,:3]).astype(np.float32)
        print('rendered',j,flush=True)
    d=np.load(r"D:/projPaperNew/results/teapot_matched/pairs.npz")
    cent=np.load(r"D:/projPaperNew/results/teapot_bc_regions/region_points.npz")["centroids"]
    reg=((d['p90'][:,None,:]-cent[None,:,:])**2).sum(-1).argmin(1)
    reg180=((d['p180'][:,None,:]-cent[None,:,:])**2).sum(-1).argmin(1)
    ordn=(~d['hi90'])&(~d['hi180'])&(reg==reg180)
    Y={}
    def yv(j,y,x):
        j=int(j)
        if j not in Y: Y[j]=lum(exr(os.path.join(DATA,'images',train[j])))
        return float(Y[j][int(y),int(x)])
    out={}
    for r in (2,5):
        sel=np.nonzero(ordn&(reg==r))[0]
        if len(sel)>1000: sel=np.random.default_rng(0).choice(sel,1000,replace=False)
        P90=np.array([float(lum(pred[int(j)])[int(y),int(x)]) for j,y,x in zip(d['j90'][sel],d['y90'][sel],d['x90'][sel])])
        P180=np.array([float(lum(pred[int(j)])[int(y),int(x)]) for j,y,x in zip(d['j180'][sel],d['y180'][sel],d['x180'][sel])])
        Y90=np.array([yv(j,y,x) for j,y,x in zip(d['j90'][sel],d['y90'][sel],d['x90'][sel])])
        Y180=np.array([yv(j,y,x) for j,y,x in zip(d['j180'][sel],d['y180'][sel],d['x180'][sel])])
        excess=(P90-P180)-(Y90-Y180)
        out[str(r)]={'n':len(sel),'P90':float(P90.mean()),'P180':float(P180.mean()),
                     'Y90':float(Y90.mean()),'Y180':float(Y180.mean()),
                     'dP':float(P90.mean()-P180.mean()),'dY':float(Y90.mean()-Y180.mean()),
                     'excess_dP_minus_dY':float(excess.mean()),
                     'frac_excess_positive':float((excess>0).mean()),
                     'frac_P90_gt_P180':float((P90>P180).mean())}
        print(r,json.dumps(out[str(r)],indent=1),flush=True)
    json.dump(out,open(os.path.join(OUT,'pose_observed.json'),'w'),indent=2)
    print('wrote',OUT)
if __name__=="__main__": main()
