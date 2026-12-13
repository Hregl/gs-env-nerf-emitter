"""Verify the Dr.Jit op fast path against the Q2 entry on a fixed wavefront."""
import json, os, sys, time
import numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1")
REPO=r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG=REPO+"/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHT=r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT=r"D:/projPaperNew/results/fast_query_52"
def main():
    import mitsuba as mi; mi.set_variant('cuda_ad_rgb')
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0,r"D:/projPaperNew/tools")
    import head_gs_bounded_fast_eval  # noqa: fast + Q2 fallback
    cfg=yaml.load(open(CFG,encoding='utf-8'),Loader=yaml.Loader)
    cfg.vis='none'; cfg.load_dir=Path(CFG).parent/'nerfstudio_models'
    cfg.pipeline.gs_env_checkpoint=Path(LIGHT)
    _,pipeline,_,step=eval_setup(None,_config=cfg,test_mode='test')
    scene=pipeline.sdf_scene; env=scene.environment(); s=env.gs_scale
    # rays: 200k from the object set (GL canonical frame)
    z=np.load(r"D:/projPaperNew/results/head_support_51/rays_obj_gs.npz")
    idx=np.random.default_rng(0).choice(len(z['frame']),200000,replace=False)
    O=np.stack([z['ox'][idx],z['oy'][idx],z['oz'][idx]],1); D=np.stack([z['dx'][idx],z['dy'][idx],z['dz'][idx]],1)
    px=(O[:,1]/s+1)/2; py=(O[:,2]/s+1)/2; pz=(O[:,0]/s+1)/2
    Pw=env.world_transform().transform_affine(mi.Point3f(px.astype(np.float32),py.astype(np.float32),pz.astype(np.float32)))
    Dw=env.world_transform().transform_affine(mi.Vector3f(D[:,1].astype(np.float32),D[:,2].astype(np.float32),D[:,0].astype(np.float32)))
    si=mi.SurfaceInteraction3f(); si.p=Pw; si.wi=-Dw
    env.set_guiding_weight(mi.Float(np.ones(len(idx),np.float32)))
    def run(flag):
        os.environ['GS_FAST_QUERY']=str(flag)
        for _ in range(2): env.eval(si)
        torch.cuda.synchronize()
        ts=[]
        for _ in range(5):
            e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
            torch.cuda.synchronize(); e0.record()
            L=env.eval(si)
            e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        return np.asarray(L,dtype=np.float64).reshape(-1,3), float(np.median(ts)), ts
    L0,t0,_=run(0)
    L1,t1,_=run(1)
    d=np.abs(L0-L1)
    rep={'n':len(idx),'q2_ms':t0,'fast_ms':t1,'speedup':t0/max(t1,1e-9),
         'max_abs':float(d.max()),'mae':float(d.mean()),
         'rel_l1':float(d.sum()/max(np.abs(L0).sum(),1e-12)),
         'nonzero_q2':float((L0.max(1)>0).mean()),'nonzero_fast':float((L1.max(1)>0).mean())}
    json.dump(rep,open(os.path.join(OUT,'opcheck.json'),'w'),indent=1)
    print(json.dumps(rep,indent=1)); print('DONE')
if __name__=='__main__': main()
