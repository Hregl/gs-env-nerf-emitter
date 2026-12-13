"""§5.2.9A query-level comparison: GS entry vs the NeRF emitter on the same rays."""
import json, os, sys, time
import numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
NERF_ARM = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/fast_query_52"


def ev():
    return torch.cuda.Event(True)


def timed(fn, warm=3, iters=7):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = ev(), ev()
        torch.cuda.synchronize()
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return {"median": float(np.median(ts)), "p10": float(np.percentile(ts, 10)),
            "p90": float(np.percentile(ts, 90))}


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_fast_eval  # noqa: fast entry + boundary
    import head_gs_bounded_q2_eval as q2mod
    from emitters.nerf import NeRFEmitter
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment()
    ck = torch.load(NERF_ARM, map_location="cpu", weights_only=False)["pipeline"]
    sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
    pipeline.model.load_state_dict(sd, strict=True)
    p = pipeline.params
    for k in ("vmf.position", "vmf.std", "vmf.weight"):
        if k in ck and k in p:
            cur = p[k]; t = ck[k].float()
            try:
                p[k] = mi.TensorXf(t.numpy()) if isinstance(cur, mi.TensorXf) else mi.Float(t.numpy())
            except Exception:
                pass
    p.update()
    z = np.load(r"D:/projPaperNew/results/head_support_51/rays_obj_gs.npz")
    idx = np.random.default_rng(0).choice(len(z["frame"]), 200000, replace=False)
    O = np.stack([z["ox"][idx], z["oy"][idx], z["oz"][idx]], 1)
    D = np.stack([z["dx"][idx], z["dy"][idx], z["dz"][idx]], 1)
    s = env.gs_scale
    px = (O[:, 1] / s + 1) / 2; py = (O[:, 2] / s + 1) / 2; pz = (O[:, 0] / s + 1) / 2
    Pw = env.world_transform().transform_affine(mi.Point3f(px.astype(np.float32), py.astype(np.float32), pz.astype(np.float32)))
    Dw = env.world_transform().transform_affine(mi.Vector3f(D[:, 1].astype(np.float32), D[:, 2].astype(np.float32), D[:, 0].astype(np.float32)))
    si = mi.SurfaceInteraction3f(); si.p = Pw; si.wi = -Dw
    env.set_guiding_weight(mi.Float(np.ones(len(idx), np.float32)))
    rep = {"n": int(len(idx))}
    for flag, name in ((0, "gs_q2"), (1, "gs_fast")):
        os.environ["GS_FAST_QUERY"] = str(flag)
        rep[name] = timed(lambda: env.eval(si))
    # NeRF emitter only (the guiding weight is part of the emitter state)
    def nerf_eval():
        return NeRFEmitter.eval(env, si, True)
    rep["nerf"] = timed(nerf_eval)
    rep["us_per_ray"] = {k: rep[k]["median"] * 1e3 / len(idx) for k in ("gs_q2", "gs_fast", "nerf")}
    json.dump(rep, open(os.path.join(OUT, "nerf_query.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)); print("DONE")


if __name__ == "__main__":
    main()
