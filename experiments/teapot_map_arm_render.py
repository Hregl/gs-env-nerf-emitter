"""Image-level zero-training replacement: native GT envmap vs same-map GS.

Fixed NeRF-baseline geometry / material / camera (view 19).  Two arms read the
same per-pose HDR map:

  map - the dataset's env.exr evaluated with the authors' own lookup
        (MyEnvironmentMapEmitter.eval: u = atan2(v.x,-v.z)/2pi, v = acos(v.y)/pi
        with v = world2cam(-si.wi)), patched in for the render, so the per-view
        environment rotation set by the rotater is respected;
  gs  - the shell built from that same EXR (results/teapot_env_gs.pt), queried
        through the pipeline's own emitter branch.

Both use the same sampling proposal (the vMF lobes), spp and seed.  Reports
foreground MAE / PSNR against the observed image and the map-vs-GS image
error, plus the teacher arm for context.

Usage: python experiments/teapot_map_arm_render.py [view] [spp]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
EXR = DATA + "/env.exr"
GS_EXR = r"D:/projPaperNew/results/teapot_env_gs.pt"
OUT = r"D:/projPaperNew/results/teapot_map_arm"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19
SPP = int(sys.argv[2]) if len(sys.argv) > 2 else 32
SEED = 0


def H(x):
    import drjit as dr
    return np.array(dr.migrate(dr.detach(x), dr.AllocType.Host))


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)

    env_img = cv2.imread(EXR, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    env_img[:, 0] = env_img[:, -1] = 0.5 * (env_img[:, 0] + env_img[:, -1])
    res_y, res_x = env_img.shape[:2]
    print("map", env_img.shape, "mean", env_img.mean(0).round(3), "max", env_img.max(0).round(1))

    def map_lookup(emitter, si, active=True):
        v = emitter.world_transform().inverse().transform_affine(-si.wi)
        u = np.asarray(dr.atan2(v.x, -v.z)) * (0.5 / np.pi)
        vv = np.asarray(dr.safe_acos(v.y)) * (1.0 / np.pi)
        u = (u - 0.5 / (res_x - 1)) % 1.0
        uv = np.stack([u, vv], 1) * np.array([res_x - 1, res_y - 1])
        pos = np.minimum(uv.astype(np.int64), np.array([res_x - 2, res_y - 2]))
        w1 = uv - pos
        w0 = 1.0 - w1
        p0 = env_img[pos[:, 1], pos[:, 0]]
        p1 = env_img[pos[:, 1], pos[:, 0] + 1]
        p2 = env_img[pos[:, 1] + 1, pos[:, 0]]
        p3 = env_img[pos[:, 1] + 1, pos[:, 0] + 1]
        out = (w0[:, 0:1] * w0[:, 1:2] * p0 + w1[:, 0:1] * w0[:, 1:2] * p1
               + w0[:, 0:1] * w1[:, 1:2] * p2 + w1[:, 0:1] * w1[:, 1:2] * p3)
        return mi.Color3f(out[:, 0].astype(np.float32), out[:, 1].astype(np.float32),
                          out[:, 2].astype(np.float32))

    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters.vMF import VonMisesFisherEmitter

    def render(scene, sensor, spp):
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=spp,
                                           spp_per_batch=spp, seed=SEED))[..., :3].astype(np.float64)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    env.set_guiding_weight(mi.Float(1.0))
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    print("env to_world at render:", np.round(np.array(env.world_transform().matrix)[0], 3).tolist())

    obs = cv2.imread(os.path.join(DATA, "images", f"{VIEW:04d}.exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", f"{VIEW:04d}.png"),
                   cv2.IMREAD_UNCHANGED)[..., 0] > 128

    def psnr(a, b, mask):
        mse = float(((a[mask] - b[mask]) ** 2).mean())
        mx = max(float(obs[mask].max()), 1e-6)
        return float(10 * np.log10(mx ** 2 / max(mse, 1e-12)))

    orig_eval = VonMisesFisherEmitter.eval
    imgs = {}

    # map arm
    VonMisesFisherEmitter.eval = lambda self, si, active=True: map_lookup(self, si, active)
    imgs["map"] = render(scene, sensor, SPP)
    VonMisesFisherEmitter.eval = orig_eval
    print("map arm rendered")

    # teacher arm (context)
    env.gs_env = None
    imgs["teacher"] = render(scene, sensor, SPP)
    print("teacher arm rendered")

    # gs arm: the shell built from the same EXR
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    ck = torch.load(GS_EXR, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(ck[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    qcfg = QueryConfig(max_depth=3, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=128)
    idx = AngularIndex(shell, (0.0, 0.0, 0.0), 10.0, 0.6, support="sigma3")
    env.set_gs(shell, qcfg, s, idx)
    imgs["gs"] = render(scene, sensor, SPP)
    env.gs_env = None
    print("gs arm rendered")

    for k, im in imgs.items():
        np.save(os.path.join(OUT, f"v{VIEW}_{k}.npy"), im)

    rep = {"view": VIEW, "spp": SPP, "seed": SEED, "arms": {}}
    for k, im in imgs.items():
        rep["arms"][k] = {"fg_mae": float(np.abs(im[m] - obs[m]).mean()),
                          "fg_psnr_linear": psnr(im, obs, m),
                          "fg_mean": float(im[m].mean())}
    rep["map_vs_gs"] = {"fg_mae": float(np.abs(imgs["map"][m] - imgs["gs"][m]).mean()),
                        "fg_rel_mae": float(np.abs(imgs["map"][m] - imgs["gs"][m]).mean()
                                            / max(np.abs(imgs["map"][m]).mean(), 1e-12)),
                        "corr": float(np.corrcoef(imgs["map"][m].mean(1),
                                                  imgs["gs"][m].mean(1))[0, 1])}
    rep["teacher_vs_map"] = {"fg_mae": float(np.abs(imgs["teacher"][m] - imgs["map"][m]).mean()),
                             "corr": float(np.corrcoef(imgs["teacher"][m].mean(1),
                                                       imgs["map"][m].mean(1))[0, 1])}
    rep["obs_fg_mean"] = float(obs[m].mean())
    for k, v in rep.items():
        print(k, json.dumps(v))
    json.dump(rep, open(os.path.join(OUT, f"v{VIEW}_spp{SPP}.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, f"v{VIEW}_spp{SPP}.json"))


if __name__ == "__main__":
    main()
