"""§4.13 corrected: split the rendered pose change by near lamp / far shell.

Renders the eight 90/180 frames three times at 64 spp: full light, near-only
emission and far-only emission (same geometry, index, ordering and
transmittance; only the other group's SH is zeroed).  At the matched ordinary
points of regions 2 and 5, reports the per-pixel luminance split and the
90->180 change carried by each part, plus the model-vs-observed excess.

Outputs: results/teapot_light_split/pose_split_render.json
"""
import os, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2, numpy as np, yaml, torch
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
NEAR = r"D:/projPaperNew/results/teapot_light_near_rows.npy"
OUT = r"D:/projPaperNew/results/teapot_light_split"
FRAMES = [45, 55, 65, 75, 90, 100, 110, 120]
SPP = 64
C0 = 0.28209479177387814
def lum(x): return x[...,0]*.2126+x[...,1]*.7152+x[...,2]*.0722
def exr(p):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); return im[...,:3][...,::-1].astype(np.float32)
def main():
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
    s=float(pipeline.scene_scale)
    ck=torch.load(LIGHT,map_location="cpu",weights_only=False)
    near=np.load(NEAR); mask=np.zeros(ck['sh'].shape[0],bool); mask[near]=True; mask=torch.from_numpy(mask)
    def build(zero_rows):
        sh=ck['sh'].double().clone(); sh[zero_rows]=-0.5/C0
        g=GaussianEnv(ck['centers'].double().to('cuda'),ck['scales'].double().to('cuda'),
                      ck['quats'].double().to('cuda'),ck['opacities'].double().to('cuda'),sh.to('cuda'))
        return g
    g_full=build(torch.zeros_like(mask)); g_near=build(~mask); g_far=build(mask)
    ix=AngularIndex(g_full,(0.0,0.0,0.0),1.5,0.6,support='sigma3')
    qcfg=QueryConfig(max_depth=2,support='sigma3',chunk_size=8192,fast_topk=True,
                     candidate_k=min(ix.k_bin,max(64,ix.k_req)))
    train=[os.path.basename(str(x)) for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    out_imgs={}
    for tag,g in (('full',g_full),('near',g_near),('far',g_far)):
        env.set_gs(g,qcfg,s,ix)
        out_imgs[tag]={}
        for j in FRAMES:
            sensor=dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene,j); rot.apply_mi_sensor(sensor,j)
            img=render_aggregate(scene,sensor=sensor,spp=SPP,spp_per_batch=256,seed=0)
            out_imgs[tag][j]=np.asarray(img[...,:3]).astype(np.float32)
        print('rendered',tag,flush=True)
    env.set_gs(g_full,qcfg,s,ix)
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
    rep={}
    for r in (2,5):
        sel=np.nonzero(ordn&(reg==r))[0]
        if len(sel)>1000: sel=np.random.default_rng(0).choice(sel,1000,replace=False)
        def pv(tag,j,y,x): return float(lum(out_imgs[tag][int(j)])[int(y),int(x)])
        r90={tag:np.array([pv(tag,j,y,x) for j,y,x in zip(d['j90'][sel],d['y90'][sel],d['x90'][sel])]) for tag in ('full','near','far')}
        r180={tag:np.array([pv(tag,j,y,x) for j,y,x in zip(d['j180'][sel],d['y180'][sel],d['x180'][sel])]) for tag in ('full','near','far')}
        Y90=np.array([yv(j,y,x) for j,y,x in zip(d['j90'][sel],d['y90'][sel],d['x90'][sel])])
        Y180=np.array([yv(j,y,x) for j,y,x in zip(d['j180'][sel],d['y180'][sel],d['x180'][sel])])
        def m(a): return float(a.mean())
        ch_full=m(r90['full'])-m(r180['full']); ch_near=m(r90['near'])-m(r180['near']); ch_far=m(r90['far'])-m(r180['far'])
        rep[str(r)]={'n':len(sel),
            'P90':m(r90['full']),'P180':m(r180['full']),
            'P90_near':m(r90['near']),'P180_near':m(r180['near']),
            'P90_far':m(r90['far']),'P180_far':m(r180['far']),
            'Y90':m(Y90),'Y180':m(Y180),
            'dP':ch_full,'dY':m(Y90)-m(Y180),'excess':ch_full-(m(Y90)-m(Y180)),
            'change_near':ch_near,'change_far':ch_far,
            'near_share':ch_near/ch_full if ch_full else None,
            'far_share':ch_far/ch_full if ch_full else None,
            'closure_90':(m(r90['near'])+m(r90['far']))/max(m(r90['full']),1e-12),
            'closure_180':(m(r180['near'])+m(r180['far']))/max(m(r180['full']),1e-12)}
        print(r,json.dumps(rep[str(r)],indent=1),flush=True)
    json.dump(rep,open(os.path.join(OUT,'pose_split_render.json'),'w'),indent=2)
    print('wrote',OUT)
if __name__=="__main__": main()
