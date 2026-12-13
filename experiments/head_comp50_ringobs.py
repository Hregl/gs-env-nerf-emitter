"""§5.0.2 H3 against the observation: is the absorbing halo real?

Camera pixels whose ray crosses the lamp plane just OUTSIDE the locked
ellipse (1 < m < 1.15) and are not occluded by the SDF.  Compares the
observed luminance with the GS model under the boundary rule on/off.
"""
import json
import os
import sys

import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"
sys.path.insert(0, r"D:/projPaperNew")
from gs_env.nearfield_50 import W_LUM, composite, load_light

COARSE = 4
M_OUT = 1.15


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from emitters import gs_env_op  # noqa: F401  (register the op)
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment()
    dm = pipeline.datamanager; rot = pipeline.rotater; sdf = pipeline.sdf_object
    light = load_light(LIGHT)
    ell = light["ellipse"]
    rows = []
    for j in range(len(dm.cached_train)):
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        ys = np.arange(0, H, COARSE); xs = np.arange(0, W, COARSE)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                   mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        o = np.asarray(ray.o).reshape(-1, 3).astype(np.float64)
        d = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        inv = env.world_transform().inverse()
        pc = inv.transform_affine(mi.Point3f(o[:, 0].astype(np.float32), o[:, 1].astype(np.float32),
                                             o[:, 2].astype(np.float32)))
        dc = inv.transform_affine(mi.Vector3f(d[:, 0].astype(np.float32), d[:, 1].astype(np.float32),
                                              d[:, 2].astype(np.float32)))
        s = env.gs_scale
        P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                      (np.asarray(pc.y) * 2 - 1) * s], 1).astype(np.float64)
        D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1).astype(np.float64)
        D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
        du = D @ ell["u"]
        t = ((ell["cen"][None] - P) @ ell["u"]) / np.where(np.abs(du) > 1e-9, du, 1e-9)
        Xh = P + t[:, None] * D
        dx = Xh - ell["cen"][None]
        X = (dx @ ell["f1"]) / ell["a"]; Y = (dx @ ell["f2"]) / ell["b"]
        m2 = X * X + Y * Y
        keep = (du > 1e-6) & (t > 0) & (m2 > 1.0) & (m2 < M_OUT * M_OUT)
        if not keep.any():
            continue
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        th = np.asarray(pi.t).reshape(-1).astype(np.float64)
        occ = np.isfinite(th) & (th > 0) & (th < t / (2.0 * env.gs_scale))
        keep = keep & ~occ
        if not keep.any():
            continue
        ol = obs[..., :3].astype(np.float64) @ W_LUM
        pix = (yy.ravel()[keep], xx.ravel()[keep])
        rows.append(np.stack([np.full(int(keep.sum()), j), P[keep, 0], P[keep, 1], P[keep, 2],
                              D[keep, 0], D[keep, 1], D[keep, 2], np.sqrt(m2[keep]),
                              ol[pix]], 1))
    A = np.concatenate(rows, 0)
    print("ring rays", len(A), flush=True)
    O = A[:, 1:4]; D = A[:, 4:7]; obs = A[:, 8]
    rep = {"n": int(len(A)), "obs_mean": float(obs.mean())}
    for K in (2, 13):
        Lb = composite(O, D, light, K=K, boundary=True) @ W_LUM
        Ln = composite(O, D, light, K=K, boundary=False) @ W_LUM
        rep[f"K{K}"] = {
            "model_boundary_mean": float(Lb.mean()),
            "model_no_boundary_mean": float(Ln.mean()),
            "obs_mean": float(obs.mean()),
            "mae_boundary": float(np.abs(Lb - obs).mean()),
            "mae_no_boundary": float(np.abs(Ln - obs).mean()),
            "obs_bright_frac": float((obs > 50).mean()),
            "model_boundary_bright_frac": float((Lb > 50).mean()),
            "model_no_boundary_bright_frac": float((Ln > 50).mean()),
        }
        print(f"K{K}", json.dumps(rep[f"K{K}"]), flush=True)
    json.dump(rep, open(os.path.join(OUT, "ringobs.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
