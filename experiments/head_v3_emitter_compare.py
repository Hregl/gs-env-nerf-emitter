"""Step 1 (no retrain): compare the v3 emitter against the GS environment.

Fixes v3's SDF and diffuse albedo, uses the same shading points, cosine
directions and shadow-ray visibility, and varies only the environment query:

  v3          L_NeRF(x, w)   the emitter the v3 renderer actually uses
                             (VonMisesFisherEmitter.eval -> nerf_emitter_op)
  gs_center   L_GS(0, w)     GS shell queried from the object centre
  gs_surface  L_GS(x, w)     GS shell queried from the shading point
  map         env.exr        GT environment map (far field, reference)

Evaluation is on the GT foreground mask (mask > 128), including GT-foreground
pixels where the primary ray misses the SDF (prediction 0), at the same pixel
grid and with the same tonemapping x/(1+x).

Run from the nerf-emitter repo root with the nerfemitter env:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1 \
      D:/anaconda/envs/nerfemitter/python.exe \
      D:/projPaperNew/experiments/head_v3_emitter_compare.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")

import mitsuba as mi
mi.set_variant("cuda_ad_rgb")

import cv2
import numpy as np
import torch
from pathlib import Path

from nerfstudio.utils.eval_utils import eval_setup
from gs_env import GaussianEnv, QueryConfig, query
import experiments.head_shading as HS

REPO = Path("D:/projPaperNew/third_party/nerf-emitter-main")
CFG = Path(os.environ.get("CFG", str(REPO / "outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/config.yml")))
DATA = Path("D:/projPaperNew/data/head/data/instant-ngp/head_in_staircase_v2_rotated")
GS_CKPT = os.environ.get("GS_CKPT", "D:/projPaperNew/results/head_env_assigned.pt")
OUT = os.environ.get("OUT", "D:/projPaperNew/results/head_v3_emitter_compare.json")
FRAME_SUBSET = os.environ.get("FRAMES")
DTYPE = torch.float64
GS_DEVICE = os.environ.get("GS_DEVICE", "cpu")
CFGQ = QueryConfig(max_depth=16, support="sigma3")
RES = int(os.environ.get("RES", 48))   # samples per side on the image grid
NS = int(os.environ.get("NS", 8))      # cosine hemisphere samples
OFFSET = 0.01
M_MI2GL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)


def main():
    t0 = time.time()
    config, pipeline, ckpt, step = eval_setup(CFG, test_mode="test")
    scene = pipeline.sdf_scene
    sdf_shape = pipeline.sdf_object
    env = scene.environment()
    cameras = pipeline.datamanager.eval_dataset.cameras
    ev_out = pipeline.datamanager.eval_dataset._dataparser_outputs
    rot_meta = ev_out.metadata
    rotations = rot_meta.get("rotations")
    ev_images = [Path(x) for x in ev_out.image_filenames]
    ev_masks = ([Path(x) for x in ev_out.mask_filenames]
                if ev_out.mask_filenames is not None else None)
    print(f"step {step}  cameras {len(cameras)}  rotations {rotations}")

    ck_full = torch.load(ckpt, map_location="cpu")
    alb_vol = ck_full["pipeline"]["diffuse-bsdf.reflectance.volume.data"].numpy()
    print("albedo volume", alb_vol.shape, flush=True)

    gs_ck = torch.load(GS_CKPT, weights_only=False)
    gs = GaussianEnv(*(t.to(GS_DEVICE) for t in (gs_ck["centers"], gs_ck["scales"],
                     gs_ck["quats"], gs_ck["opacities"], gs_ck["sh"])))
    gs192_ck = torch.load("D:/projPaperNew/results/head_env_192.pt", weights_only=False)
    gs192 = GaussianEnv(*(t.to(GS_DEVICE) for t in (gs192_ck["centers"], gs192_ck["scales"],
                        gs192_ck["quats"], gs192_ck["opacities"], gs192_ck["sh"])))
    envmap = cv2.imread(str(DATA / "env.exr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
    fit2d = np.load("D:/projPaperNew/results/head_fitted_env2d.npz")["map"].astype(np.float64)

    # official map resampled to the same 96x48 bin grid (resolution control)
    def build_map96(m, n_el, n_az):
        dirs = []
        for e in range(n_el):
            el = (e + 0.5) * np.pi / n_el - np.pi / 2
            for a in range(n_az):
                az = (a + 0.5) * 2 * np.pi / n_az
                dirs.append([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        vals = HS.sample_envmap(m, np.asarray(dirs, np.float64))
        return vals.reshape(n_el, n_az, 3)

    map96 = build_map96(envmap, fit2d.shape[0], fit2d.shape[1])
    extra = {}
    for key, fname in (("fit_s8", "fit2d_96x48_s8"), ("fit_s4", "fit2d_96x48_s4"),
                       ("fit192_s8", "fit2d_192x96_s8"), ("fit192_s4", "fit2d_192x96_s4"),
                       ("off96a", "official_area_96x48"), ("off192a", "official_area_192x96")):
        extra[key] = np.load(f"D:/projPaperNew/results/{fname}.npz")["map"].astype(np.float64)

    def sample_fit2d(m, dirs):
        n_el, n_az, _ = m.shape
        az = np.arctan2(dirs[:, 1], dirs[:, 0]) % (2 * np.pi)
        el = np.arcsin(np.clip(dirs[:, 2], -1, 1))
        u = az / (2 * np.pi) * n_az - 0.5
        v = (el + np.pi / 2) / np.pi * n_el - 0.5
        u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int)
        fu = (u - u0)[:, None]; fv = (v - v0)[:, None]
        u0 %= n_az; u1 = (u0 + 1) % n_az
        v0 = np.clip(v0, 0, n_el - 1); v1 = np.clip(v0 + 1, 0, n_el - 1)
        return (m[v0, u0] * (1 - fu) * (1 - fv) + m[v0, u1] * fu * (1 - fv)
                + m[v1, u0] * (1 - fu) * fv + m[v1, u1] * fu * fv)

    w_img, h_img = 512, 512
    # sample positions (film coordinates, top-left origin)
    xs = (np.arange(RES, dtype=np.float32) + 0.5) / RES
    ys = (np.arange(RES, dtype=np.float32) + 0.5) / RES
    gx, gy = np.meshgrid(xs, ys)
    pos = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float32)
    pix_u = np.clip((pos[:, 0] * w_img).astype(int), 0, w_img - 1)
    pix_v = np.clip((pos[:, 1] * h_img).astype(int), 0, h_img - 1)

    NAMES = ("v3", "v3_center", "v3_offset", "gs_center", "gs_surface", "map", "map96", "fit2d",
             "fit_s8", "fit_s4", "fit192_s8", "fit192_s4", "off96a", "off192a",
             "gs192_center", "gs192_surface")
    rows = []
    XS = {n: [] for n in NAMES}
    YS = []
    frame_indices = (range(len(cameras)) if not FRAME_SUBSET
                     else [int(x) for x in FRAME_SUBSET.split(",")])
    for idx in frame_indices:
        # sensor with the correct per-frame rotation (patched _rot_index)
        sensor = pipeline.get_mi_sensor(cameras, idx, filter_type="box")
        pos_s = mi.Point2f(pos[:, 0], pos[:, 1])
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s,
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t_hit = np.asarray(pi.t)
        valid_np = np.isfinite(t_hit)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        n = si.n
        p = si.p
        # albedo from the trained reflectance volume (MI grid [0,1]^3)
        from scipy import ndimage
        qa = np.asarray(p).reshape(-1, 3)[valid_np] * 256.0 - 0.5
        qa = np.clip(qa, 0, 255)
        alb = np.stack([ndimage.map_coordinates(alb_vol[..., c], qa.T, order=1, mode="nearest")
                        for c in range(3)], -1)

        # cosine hemisphere around n
        rng = np.random.default_rng(0)
        u1 = rng.random((int(valid_np.sum()), NS)).astype(np.float32)
        u2 = rng.random((int(valid_np.sum()), NS)).astype(np.float32)
        r = np.sqrt(u1); a = 2 * np.pi * u2
        loc = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - u1)], -1)
        nn = np.asarray(n).reshape(-1, 3)[valid_np]
        up = np.where(np.abs(nn[:, 2:3]) < 0.999, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
        t = np.cross(up, nn); t /= np.linalg.norm(t, axis=-1, keepdims=True)
        b = np.cross(nn, t)
        wi = (loc[..., 0:1] * t[:, None] + loc[..., 1:2] * b[:, None]
              + loc[..., 2:3] * nn[:, None]).reshape(-1, 3).astype(np.float32)

        # shadow rays
        pp = np.repeat(np.asarray(p).reshape(-1, 3)[valid_np], NS, axis=0)
        so = pp + OFFSET * np.repeat(nn, NS, axis=0)
        sray = mi.Ray3f(mi.Point3f(*[so[:, i] for i in range(3)]),
                        mi.Vector3f(*[wi[:, i] for i in range(3)]))
        occl = np.isfinite(np.asarray(sdf_shape.ray_intersect_preliminary(sray).t))
        vis = (~occl).reshape(-1, NS).astype(np.float32)

        # (a) v3 NeRF emitter, at the same points/directions
        nq = len(wi)
        env.set_guiding_weight(mi.Float(np.ones(nq, np.float32)))
        sie = mi.SurfaceInteraction3f()
        sie.p = mi.Point3f(*[pp[:, i] for i in range(3)])
        sie.wi = mi.Vector3f(*[-wi[:, i] for i in range(3)])
        with torch.no_grad():
            L_v3 = np.asarray(env.eval(sie)).reshape(-1, 3).astype(np.float64)
        # same directions, but the NeRF ray origin moved to the object centre
        pc = np.full((nq, 3), 0.5, np.float32)
        sie_c = mi.SurfaceInteraction3f()
        sie_c.p = mi.Point3f(pc[:, 0], pc[:, 1], pc[:, 2])
        sie_c.wi = mi.Vector3f(*[-wi[:, i] for i in range(3)])
        with torch.no_grad():
            L_v3c = np.asarray(env.eval(sie_c)).reshape(-1, 3).astype(np.float64)
        # supplementary control: origin outside the object along d (0.25 MI),
        # unoccluded but at a fixed distance from the centre
        po = 0.5 + 0.25 * wi
        sie_o = mi.SurfaceInteraction3f()
        sie_o.p = mi.Point3f(po[:, 0], po[:, 1], po[:, 2])
        sie_o.wi = mi.Vector3f(*[-wi[:, i] for i in range(3)])
        with torch.no_grad():
            L_v3o = np.asarray(env.eval(sie_o)).reshape(-1, 3).astype(np.float64)

        # (b,c) GS environment in GL coordinates
        p_gl = (np.asarray(p).reshape(-1, 3)[valid_np] * 2 - 1) * pipeline.scene_scale
        d_gl = wi @ M_MI2GL.T
        p_gl_rep = np.repeat(p_gl, NS, axis=0)
        with torch.no_grad():
            dd = torch.tensor(d_gl, dtype=DTYPE, device=GS_DEVICE)
            pp = torch.tensor(p_gl_rep, dtype=DTYPE, device=GS_DEVICE)
            L_c = query(gs, torch.zeros((nq, 3), dtype=DTYPE, device=GS_DEVICE), dd,
                        cfg=CFGQ).cpu().numpy()
            L_s = query(gs, pp, dd, cfg=CFGQ).cpu().numpy()
            L_c192 = query(gs192, torch.zeros((nq, 3), dtype=DTYPE, device=GS_DEVICE), dd,
                           cfg=CFGQ).cpu().numpy()
            L_s192 = query(gs192, pp, dd, cfg=CFGQ).cpu().numpy()
        # (d) GT map reference
        L_m = HS.sample_envmap(envmap, d_gl.astype(np.float64)).reshape(-1, 3)
        # (e) 2D map fitted from the same training background pixels as the shell
        L_f = sample_fit2d(fit2d, d_gl.astype(np.float64)).reshape(-1, 3)
        L_m96 = sample_fit2d(map96, d_gl.astype(np.float64)).reshape(-1, 3)
        L_extra = {k: sample_fit2d(v, d_gl.astype(np.float64)).reshape(-1, 3)
                   for k, v in extra.items()}

        alb_np = np.asarray(alb).reshape(-1, 3).astype(np.float64)
        if idx == 0:
            print("dbg alb", np.round(alb_np.mean(0), 4), "L_v3", np.round(L_v3.mean(0), 4),
                  "L_c", np.round(L_c.mean(0), 4), "vis", float(vis.mean()),
                  "occl", float(occl.mean()), "n", nq, flush=True)
        E = {}
        emitters = (("v3", L_v3), ("v3_center", L_v3c), ("v3_offset", L_v3o),
                    ("gs_center", L_c), ("gs_surface", L_s), ("map", L_m),
                    ("map96", L_m96), ("fit2d", L_f),
                    ("gs192_center", L_c192), ("gs192_surface", L_s192))
        emitters = emitters + tuple((k, v) for k, v in L_extra.items())
        for name, L in emitters:
            E[name] = (L.reshape(-1, NS, 3) * vis[..., None]).mean(1) * alb_np

        # observed image and GT mask
        img = cv2.imread(str(ev_images[idx]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        mask_path = ev_masks[idx] if ev_masks is not None else (DATA / "masks" / (ev_images[idx].stem + ".png"))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)[..., 0] > 128
        obs = img[pix_v, pix_u]
        fg = mask[pix_v, pix_u]

        # prediction on the full grid (missed rays -> 0), then evaluate on GT fg
        pred = {}
        for name in E:
            arr = np.zeros((len(pos), 3))
            arr[valid_np] = E[name]
            pred[name] = arr
        out_row = {"frame": idx, "fg_pixels": int(fg.sum()), "hit": int(valid_np.sum())}
        for name in E:
            x = pred[name][fg]; y = obs[fg]
            tx = x / (1 + x); ty = y / (1 + y)
            mse = float(((tx - ty) ** 2).mean())
            # per-channel global scale fit (what a jointly optimised albedo
            # would absorb), then the same tonemapped PSNR
            sc = (x * y).sum(0) / np.maximum((x * x).sum(0), 1e-9)
            xs = x * sc
            txs = xs / (1 + xs)
            mse_s = float(((txs - ty) ** 2).mean())
            XS[name].append(x.copy()); 
            out_row[name] = {"psnr": 10 * math.log10(1 / max(mse, 1e-12)),
                             "psnr_scaled": 10 * math.log10(1 / max(mse_s, 1e-12)),
                             "scale": [float(v) for v in sc],
                             "pred_over_obs": float(x.mean() / max(y.mean(), 1e-9))}
        YS.append(y.copy())
        rows.append(out_row)
        print(idx, json.dumps(out_row), flush=True)

    # One global per-channel scale across all frames (what a single jointly
    # optimised albedo could absorb), then per-frame PSNR with that scale.
    Yall = np.concatenate(YS, 0)
    glob = {}
    for name in NAMES:
        Xall = np.concatenate(XS[name], 0)
        sc = (Xall * Yall).sum(0) / np.maximum((Xall * Xall).sum(0), 1e-9)
        ps = []
        for x, y in zip(XS[name], YS):
            xs = x * sc
            txs = xs / (1 + xs); ty = y / (1 + y)
            ps.append(10 * math.log10(1 / max(float(((txs - ty) ** 2).mean()), 1e-12)))
        glob[name] = {"global_scale": [float(v) for v in sc],
                      "psnr_global_scaled": float(np.mean(ps)),
                      "psnr_global_scaled_median": float(np.median(ps)),
                      "pred_over_obs": float(Xall.mean() / max(Yall.mean(), 1e-9))}

    agg = {}
    for name in NAMES:
        agg[name] = {"psnr": float(np.mean([r[name]["psnr"] for r in rows])),
                     "psnr_median": float(np.median([r[name]["psnr"] for r in rows])),
                     "psnr_scaled": float(np.mean([r[name]["psnr_scaled"] for r in rows])),
                     "psnr_scaled_median": float(np.median([r[name]["psnr_scaled"] for r in rows])),
                     "pred_over_obs": float(np.mean([r[name]["pred_over_obs"] for r in rows]))}
    for name in NAMES:
        agg[name].update(glob[name])
    out = {"res": RES, "ns": NS, "frames": rows, "aggregate": agg,
           "time_s": time.time() - t0}
    print(json.dumps(agg, indent=2))
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
