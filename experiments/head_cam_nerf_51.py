"""Evaluate the NeRF capture light on the §5.1 camera ROI rays (diagnostic)."""
import os, sys
import numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
NERF_ARM = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_support_51"
W = np.array([0.2126,0.7152,0.0722])
def main():
    import mitsuba as mi; mi.set_variant('cuda_ad_rgb')
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, r"D:/projPaperNew/tools"); import head_gs_bounded_q2_eval  # noqa
    from emitters.nerf import NeRFEmitter
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis='none'; cfg.load_dir=Path(CFG).parent/'nerfstudio_models'
    cfg.pipeline.gs_env_checkpoint=Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode='test')
    scene=pipeline.sdf_scene; env=scene.environment(); rot=pipeline.rotater; dm=pipeline.datamanager
    ck=torch.load(NERF_ARM,map_location='cpu',weights_only=False)['pipeline']
    sd={k[len('_model.'):]:v for k,v in ck.items() if k.startswith('_model.')}
    pipeline.model.load_state_dict(sd, strict=True)
    p=pipeline.params
    for k in ('vmf.position','vmf.std','vmf.weight'):
        if k in ck and k in p:
            cur=p[k]; t=ck[k].float()
            try: p[k]=mi.TensorXf(t.numpy()) if isinstance(cur,mi.TensorXf) else mi.Float(t.numpy())
            except Exception: pass
    p.update()
    z=np.load(os.path.join(OUT,'rays_cam_gs.npz'))
    O=np.stack([z['ox'],z['oy'],z['oz']],1); D=np.stack([z['dx'],z['dy'],z['dz']],1)
    fr=z['frame'].astype(int); s=env.gs_scale
    out=np.zeros(len(O))
    for f in np.unique(fr):
        sel=np.nonzero(fr==f)[0]
        batch=dm.cached_train[int(f)]; iidx=int(batch.get('image_idx',f))
        rot.apply_sdf_scene(scene,iidx)
        Ogl=O[sel]; Dgl=D[sel]
        px=(Ogl[:,1]/s+1)/2; py=(Ogl[:,2]/s+1)/2; pz=(Ogl[:,0]/s+1)/2
        Pw=env.world_transform().transform_affine(mi.Point3f(px.astype(np.float32),py.astype(np.float32),pz.astype(np.float32)))
        Dw=env.world_transform().transform_affine(mi.Vector3f(Dgl[:,1].astype(np.float32),Dgl[:,2].astype(np.float32),Dgl[:,0].astype(np.float32)))
        si=mi.SurfaceInteraction3f(); si.p=Pw; si.wi=-Dw
        env.set_guiding_weight(mi.Float(np.ones(len(sel),np.float32)))
        nr=np.asarray(NeRFEmitter.eval(env,si,True),dtype=np.float64).reshape(-1,3)
        out[sel]=nr@W
    np.savez_compressed(os.path.join(OUT,'nerf_cam.npz'), nerf=out.astype(np.float32))
    print('saved nerf_cam mean', float(out.mean()))
    print('DONE')
if __name__=='__main__': main()
