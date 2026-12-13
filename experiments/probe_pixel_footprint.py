"""Pixel-footprint recheck for three probes (§2.42 follow-up).

The 16x16 diagnostic render averages the whole pixel footprint, while the
centre-ray probe uses one surface point.  This script samples a sub-grid of 64
positions inside each selected 16x16 pixel, intersects the SDF at every hit,
and estimates the direct-diffuse irradiance with the same cosine-hemisphere
sampler used in §2.42 (same visibility, weights, lights).  The per-direction
contributions of all sub-positions are binned by world direction; the bins sum
to the footprint estimate by construction, which is then compared with the
actual 16x16 rendered pixel.

Outputs results/probe_footprint_check.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import torch  # noqa: E402

ROOT = r"D:/projPaperNew/results"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CFG_PATH = r"D:/projPaperNew/configs/config_pair_init_exact_s0.yml"
SUB = 8           # 8 x 8 sub-positions per 16x16 pixel
N_SPP = 64
SEEDS = (0, 1)
BIN_DEG = 45.0
PIXELS = ((102, 4, 14), (167, 5, 13), (172, 8, 9))


def _perm_zxy(v):
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig, query

    config, pipeline, ckpt, step = eval_setup(Path(CFG_PATH), test_mode="test")
    sdf_shape = pipeline.sdf_object
    s = pipeline.scene_scale
    nerf_env = pipeline.sdf_scene.environment()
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

    env_shell = zeroed(slice(n_far, None))
    env_lamp = zeroed(slice(0, n_far))
    qcfg = QueryConfig(max_depth=16, support="icosphere")

    # rendered 16x16 predictions (same fixed-init run as §2.41)
    rd = os.path.join(ROOT, "grad_diag_fixed_orig", "step0")
    pred = {f[:-len("_pred.npy")]: np.load(os.path.join(rd, f))
            for f in os.listdir(rd) if f.endswith("_pred.npy")}

    rows = []
    for cam_no, pu, pv in PIXELS:
        cam_idx = names.index(f"{cam_no:04d}.exr")
        sensor = pipeline.get_mi_sensor(cameras, cam_idx, filter_type="box")
        W = H = 16
        inv = nerf_env.world_transform().inverse()

        hits = []
        for i in range(SUB):
            for j in range(SUB):
                du = (i + 0.5) / SUB
                dv = (j + 0.5) / SUB
                pos = mi.Point2f((pu + du) / W, (pv + dv) / H)
                ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos,
                                           mi.Point2f(0.5, 0.5), mi.Bool(True))
                pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
                if not np.all(np.isfinite(np.asarray(pi.t).reshape(-1))):
                    continue
                si = sdf_shape.compute_surface_interaction(ray, pi.t)
                p = np.asarray(si.p).reshape(3).astype(np.float64)
                n = np.asarray(si.n).reshape(3).astype(np.float64)
                n /= max(np.linalg.norm(n), 1e-12)
                if float(n @ np.asarray(ray.d).reshape(3)) > 0:
                    n = -n
                pc = np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3)
                p_gl = _perm_zxy((pc * 2 - 1) * s).astype(np.float32)
                hits.append((p, n, p_gl))

        per_seed = []
        for seed in SEEDS:
            total = {nm: np.zeros(3) for nm in ("shell", "lamp", "nerf")}
            bins = {}
            for (p, n, p_gl) in hits:
                rng = np.random.default_rng(seed)
                u1 = rng.random(N_SPP); u2 = rng.random(N_SPP)
                r = np.sqrt(u1); a = 2 * np.pi * u2
                loc = np.stack([r * np.cos(a), r * np.sin(a),
                                np.sqrt(1 - u1)], -1)
                up = np.array([0., 0., 1.]) if abs(n[2]) < 0.999 else np.array([1., 0., 0.])
                t1 = np.cross(up, n); t1 /= np.linalg.norm(t1)
                t2 = np.cross(n, t1)
                wdir = (loc[:, 0:1] * t1 + loc[:, 1:2] * t2
                        + loc[:, 2:3] * n).astype(np.float64)
                cos = loc[:, 2]
                so = p + 0.01 * n
                sray = mi.Ray3f(mi.Point3f(*so),
                                mi.Vector3f(*[wdir[:, i] for i in range(3)]))
                vis = (~np.isfinite(np.asarray(
                    sdf_shape.ray_intersect_preliminary(sray).t))).astype(np.float64)
                wc = np.asarray(inv.transform_affine(
                    mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)
                dcan = _perm_zxy(wc).astype(np.float32)
                o_gl = np.repeat(p_gl[None], N_SPP, 0)
                L_shell = query(env_shell, torch.tensor(o_gl, dtype=torch.float64, device=DEV),
                                torch.tensor(dcan, dtype=torch.float64, device=DEV),
                                cfg=qcfg).cpu().numpy()
                L_lamp = query(env_lamp, torch.tensor(o_gl, dtype=torch.float64, device=DEV),
                               torch.tensor(dcan, dtype=torch.float64, device=DEV),
                               cfg=qcfg).cpu().numpy()
                sie = mi.SurfaceInteraction3f()
                sie.p = mi.Point3f(*[np.full(N_SPP, p[i]) for i in range(3)])
                sie.wi = mi.Vector3f(*[-wdir[:, i] for i in range(3)])
                nerf_env.set_guiding_weight(mi.Float(np.ones(N_SPP, np.float32)))
                with torch.no_grad():
                    L_nerf = np.asarray(nerf_env.eval(sie)).reshape(-1, 3).astype(np.float64)
                # cosine-weighted sampling already carries the cos/pi pdf:
                wgt = vis
                C = {"shell": L_shell * wgt[:, None],
                     "lamp": L_lamp * wgt[:, None],
                     "nerf": L_nerf * wgt[:, None]}
                az = np.degrees(np.arctan2(wdir[:, 1], wdir[:, 0])) % 360.0
                el = np.degrees(np.arcsin(np.clip(wdir[:, 2], -1, 1)))
                ia = (az // BIN_DEG).astype(int)
                ie = ((el + 90.0) // BIN_DEG).astype(int)
                for k in range(N_SPP):
                    b = bins.setdefault((int(ia[k]), int(ie[k])),
                                        {"n": 0, "shell": np.zeros(3),
                                         "lamp": np.zeros(3), "nerf": np.zeros(3)})
                    b["n"] += 1
                    for nm in ("shell", "lamp", "nerf"):
                        b[nm] += C[nm][k]
                for nm in ("shell", "lamp", "nerf"):
                    total[nm] += C[nm].sum(0)
            nhit = max(len(hits), 1)
            mean = {nm: total[nm] / (nhit * N_SPP) for nm in total}
            top = sorted(bins.items(), key=lambda kv: -(
                (kv[1]["shell"] + kv[1]["lamp"] - kv[1]["nerf"])[1:3].sum()))
            top = [{"az": (k[0] + 0.5) * BIN_DEG,
                    "el": (k[1] + 0.5) * BIN_DEG - 90.0,
                    "n": v["n"],
                    "shell_gb": [float(x) for x in v["shell"][1:3]],
                    "lamp_gb": [float(x) for x in v["lamp"][1:3]],
                    "d_gs_nerf_gb": [float(x) for x in
                                     (v["shell"] + v["lamp"] - v["nerf"])[1:3]]}
                   for k, v in top[:3]]
            # bin sums must equal the footprint total
            bsum = {nm: sum(v[nm] for v in bins.values()) for nm in total}
            per_seed.append({
                "seed": seed, "hits": len(hits),
                "mean_E_gb": [float(x) for x in mean["shell"][1:3] + mean["lamp"][1:3]],
                "mean_shell_gb": [float(x) for x in mean["shell"][1:3]],
                "mean_lamp_gb": [float(x) for x in mean["lamp"][1:3]],
                "mean_nerf_gb": [float(x) for x in mean["nerf"][1:3]],
                "bin_sum_minus_total_max": float(max(
                    np.abs(bsum[nm] - total[nm]).max() for nm in total)),
                "top_bins": top})
        key = [k for k in pred if k.endswith(f"_{cam_no}")][0]
        rp = pred[key][pv, pu]
        rows.append({"camera": cam_no, "u": pu, "v": pv, "n_hits": len(hits),
                     "rendered_pred_gb": [float(rp[1]), float(rp[2])],
                     "seeds": per_seed})

    out = {"sub": SUB, "n_spp": N_SPP, "seeds": list(SEEDS), "bin_deg": BIN_DEG,
           "note": "footprint = 8x8 sub-positions inside the 16x16 pixel; the "
                   "rendered value is the box-filtered pixel; bins are built "
                   "from the same sub-positions and directions",
           "pixels": rows}
    with open(os.path.join(ROOT, "probe_footprint_check.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    for r in rows:
        s0 = r["seeds"][0]
        print(f"cam {r['camera']} ({r['u']},{r['v']}): hits {r['n_hits']}/64 "
              f"rendered G {r['rendered_pred_gb'][0]:.4f} "
              f"footprint 0.5E G {0.5*s0['mean_E_gb'][0]:.4f} "
              f"ratio {0.5*s0['mean_E_gb'][0]/max(r['rendered_pred_gb'][0],1e-12):.2f} "
              f"bin-residual {s0['bin_sum_minus_total_max']:.2e}")
    print("wrote", os.path.join(ROOT, "probe_footprint_check.json"))


if __name__ == "__main__":
    main()
