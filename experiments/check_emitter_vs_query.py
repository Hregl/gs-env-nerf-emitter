"""Compare the Mitsuba GS emitter's eval with the Python reference query at a
probe surface point, in the same scene and the same directions (§2.42 follow-up).

Loads the fixed init with the final GS light as the scene emitter, recomputes
the cam 172 (8,9) surface point, takes the 256 probe directions (az/el) and
evaluates:
  * the Mitsuba emitter: emitter.eval(SurfaceInteraction(p, wi=-dir))
  * the Python reference query: gs_env.query(shell) + query(lamp) in the
    emitter's canonical frame.
Prints the per-direction ratio (G channel) and the weighted totals.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import torch

ROOT = r"D:/projPaperNew/results"
CFG = r"D:/projPaperNew/configs/config_pair_init_exact_gs_s0.yml"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def perm(v):
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig, query

    config, pipeline, ckpt, step = eval_setup(Path(CFG), test_mode="test")
    sdf = pipeline.sdf_object
    s = pipeline.scene_scale
    emitter = pipeline.sdf_scene.emitters()[0]
    cameras = pipeline.datamanager.train_dataset.cameras
    names = [Path(x).name for x in
             pipeline.datamanager.train_dataset._dataparser_outputs.image_filenames]

    d = torch.load(os.path.join(ROOT, "head_env_final_near.pt"),
                   map_location="cpu", weights_only=False)
    n_far = int(d["meta"]["n_far"])
    SH_C0 = 0.28209479177387814

    def zeroed(sl):
        sh = d["sh"].clone()
        sh[sl] = 0.0
        sh[sl, 0, :] = -0.5 / SH_C0
        return GaussianEnv(d["centers"], d["scales"], d["quats"], d["opacities"], sh)

    env_shell, env_lamp = zeroed(slice(n_far, None)), zeroed(slice(0, n_far))
    qcfg = QueryConfig(max_depth=16, support="icosphere")

    # cam 172 (8,9), pixel centre
    cam_idx = names.index("0172.exr")
    sensor = pipeline.get_mi_sensor(cameras, cam_idx, filter_type="box")
    pos = mi.Point2f((8 + 0.5) / 16, (9 + 0.5) / 16)
    ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos,
                               mi.Point2f(0.5, 0.5), mi.Bool(True))
    pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
    si0 = sdf.compute_surface_interaction(ray, pi.t)
    p = np.asarray(si0.p).reshape(3).astype(np.float64)
    n = np.asarray(si0.n).reshape(3).astype(np.float64)
    n /= max(np.linalg.norm(n), 1e-12)
    if float(n @ np.asarray(ray.d).reshape(3)) > 0:
        n = -n

    # probe directions: reconstruct unit vectors from the stored az/el
    pr = json.load(open(os.path.join(ROOT, "dark_side_probes.json")))
    probe = [x for x in pr["probes"] if x["camera"] == 172 and (x["u"], x["v"]) == (8, 9)][0]
    raw = probe["seeds"][0]["raw"]
    az = np.radians(np.asarray(raw["az"]))
    el = np.radians(np.asarray(raw["el"]))
    wdir = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)

    wt = emitter.world_transform()
    inv = wt.inverse()
    pc = np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3)
    p_gl = perm((pc * 2 - 1) * s).astype(np.float32)
    wc = np.asarray(inv.transform_affine(
        mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)
    dcan = perm(wc).astype(np.float32)
    o_gl = np.repeat(p_gl[None], len(wdir), 0)

    Lq_s = query(env_shell, torch.tensor(o_gl, dtype=torch.float64, device=DEV),
                 torch.tensor(dcan, dtype=torch.float64, device=DEV), cfg=qcfg).cpu().numpy()
    Lq_l = query(env_lamp, torch.tensor(o_gl, dtype=torch.float64, device=DEV),
                 torch.tensor(dcan, dtype=torch.float64, device=DEV), cfg=qcfg).cpu().numpy()
    Lq = Lq_s + Lq_l

    sie = mi.SurfaceInteraction3f()
    sie.p = mi.Point3f(*[np.full(len(wdir), p[i]) for i in range(3)])
    sie.wi = mi.Vector3f(*[-wdir[:, i] for i in range(3)])
    Lo = np.asarray(emitter.eval(sie)).reshape(-1, 3).astype(np.float64)

    lamp_mask = Lq_l.mean(-1) > 0.5 * Lq.mean(-1)
    out = {"pipeline_p": p.tolist(), "n": n.tolist(), "n_dirs": int(len(wdir)),
           "mean_query_g": float(Lq[:, 1].mean()),
           "mean_emitter_g": float(Lo[:, 1].mean()),
           "ratio_emitter_over_query_g": float(Lo[:, 1].mean() / max(Lq[:, 1].mean(), 1e-12)),
           "lamp_dominated_dirs": int(lamp_mask.sum()),
           "lamp_dirs_ratio_g": float(Lo[lamp_mask, 1].mean() /
                                      max(Lq[lamp_mask, 1].mean(), 1e-12)) if lamp_mask.any() else None,
           "query_shell_mean_g": float(Lq_s[:, 1].mean()),
           "query_lamp_mean_g": float(Lq_l[:, 1].mean()),
           "emitter_minus_query_max_abs_g": float(np.abs(Lo[:, 1] - Lq[:, 1]).max())}
    json.dump(out, open(os.path.join(ROOT, "emitter_vs_query_check.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
