"""§4.79 equivalence + timing of the bmm query form on the captured rays."""
import os, time
import numpy as np, torch, yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_prof77"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env.query import query_indexed
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()
    rays = torch.load(r"D:/projPaperNew/results/real_rays_diag.pt", map_location="cpu")
    import mitsuba as mi
    o = mi.TensorXf(rays["o"].numpy().astype(np.float32).T)   # (3,N)
    d = mi.TensorXf(rays["d"].numpy().astype(np.float32).T)
    from emitters.gs_env_op import gs_env_op
    print("rays", tuple(rays["o"].shape), flush=True)

    def run(mode):
        os.environ["GS_QUERY_BMM"] = "0"
        os.environ["GS_ROT_CACHE"] = "0"
        os.environ["GS_QUAT_ROT"] = "0"
        if mode == "rot":
            os.environ["GS_ROT_CACHE"] = "1"
        elif mode == "quat":
            os.environ["GS_QUAT_ROT"] = "1"
        with torch.no_grad():
            for _ in range(2):
                L = gs_env_op(o, d, env.gs_env, env.gs_cfg, env.gs_index)
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                torch.cuda.synchronize(); t0 = time.time()
                L = gs_env_op(o, d, env.gs_env, env.gs_cfg, env.gs_index)
                torch.cuda.synchronize(); ts.append(time.time() - t0)
        return float(np.median(ts)), np.array(L, dtype=np.float64).reshape(-1)

    res = {}
    for mode in ("base", "rot", "quat"):
        t, L = run(mode)
        res[mode] = (t, L)
        print("%s %.3f s" % (mode, t), flush=True)
    tb, L0 = res["base"]
    scale = float(np.mean(np.abs(L0)))
    for mode in ("rot", "quat"):
        t1, L1 = res[mode]
        diff = np.abs(L0 - L1)
        print("%s: ratio %.3f  max |dL| %.3e  mean |dL| %.3e  rel mean %.3e" % (
            mode, t1 / tb, float(diff.max()), float(diff.mean()),
            float(diff.mean()) / max(scale, 1e-12)), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
