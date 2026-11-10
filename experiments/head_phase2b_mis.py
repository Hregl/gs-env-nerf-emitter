"""MIS shading for Phase 2 B: common bright-source proposal + cosine (BSDF)
proposal, and the plain far shell rebuilt from the same 163 training views.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 MODE=mis python experiments/head_phase2b_mis.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")

import head_phase2b_lamp as P2
import head_depth_phase1 as H
import experiments.head_env as HE

DATA = P2.DATA
W = P2.W
F = P2.F
EVAL_FRAMES = P2.EVAL_FRAMES
BIN_DEG = P2.BIN_DEG
DEVICE = P2.DEVICE
V3_CFG = P2.V3_CFG
_perm_zxy = P2._perm_zxy
to_gs = P2.to_gs
OUT = r"D:/projPaperNew/results/head_phase2b_mis.json"


def build_plain_shell(Ms, n_az=192, n_el=96, stride=8):
    """The same 192x96 camera-ray shell construction, from the 163 training
    views instead of the 16 used by head_env_192."""
    meta = HE.load_meta()
    frames = meta["frames"]
    ds, rs = [], []
    for i in range(len(Ms)):
        if i in set(EVAL_FRAMES):
            continue
        o, d, r = HE.load_view(meta, frames[i], stride)
        if len(d) == 0:
            continue
        ds.append(d); rs.append(r)
    d = np.concatenate(ds); rad = np.concatenate(rs)
    env, meta0 = HE.shell_init(d, rad, n_az=n_az, n_el=n_el)
    return {k: getattr(env, k) for k in
            ("centers", "scales", "quats", "opacities", "sh")}, meta0


def shade_mis(envs, core, u_true, cfg, RES=48, n_cos=8, n_src=16, seed=0,
              frame_subset=None):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from scipy import ndimage
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import query
    import experiments.head_shading as HS

    config, pipeline, ckpt, step = eval_setup(Path(os.environ.get("EVAL_CFG", V3_CFG)), test_mode="test")
    sdf_shape = pipeline.sdf_object
    cameras = pipeline.datamanager.eval_dataset.cameras
    ev_out = pipeline.datamanager.eval_dataset._dataparser_outputs
    rot_meta = ev_out.metadata.get("rotations")
    ev_images = [Path(x) for x in ev_out.image_filenames]
    if ev_out.mask_filenames is not None:
        ev_masks = [Path(x) for x in ev_out.mask_filenames]
    else:
        ev_masks = [Path(DATA) / "masks" / (p.stem + ".png") for p in ev_images]
    ck_full = torch.load(ckpt, map_location="cpu", weights_only=False)
    alb_vol = ck_full["pipeline"]["diffuse-bsdf.reflectance.volume.data"].numpy()
    s = pipeline.scene_scale
    envmap = cv2.imread(os.path.join(DATA, "env.exr"),
                        cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    nerf_env = pipeline.sdf_scene.environment()

    gss = {name: to_gs(e) for name, e in envs.items()}

    bins_u = np.stack([b["u"] for b in core["bins"]])
    bins_L = np.array([b["rgb"].mean() for b in core["bins"]])
    bins_om = np.array([b["omega"] for b in core["bins"]])
    w = bins_L * bins_om
    sumLom = float(w.sum())
    p_bin = w / sumLom
    br = math.radians(BIN_DEG)
    up = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(up, u_true); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_true, e1)
    bin_L = {}
    for b in core["bins"]:
        tx = (b["u"] @ e1) / max(b["u"] @ u_true, 1e-6)
        ty = (b["u"] @ e2) / max(b["u"] @ u_true, 1e-6)
        bin_L[(int(np.floor(tx / br)), int(np.floor(ty / br)))] = b["rgb"].mean()

    xs = (np.arange(RES, dtype=np.float32) + 0.5) / RES
    gx, gy = np.meshgrid(xs, xs)
    pos = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float32)
    pix_u = np.clip((pos[:, 0] * W).astype(int), 0, W - 1)
    pix_v = np.clip((pos[:, 1] * W).astype(int), 0, W - 1)
    frames = list(range(len(cameras))) if frame_subset is None else frame_subset
    rows = []
    for idx in frames:
        sensor = pipeline.get_mi_sensor(cameras, idx, filter_type="box")
        pos_s = mi.Point2f(pos[:, 0], pos[:, 1])
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s,
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        valid = np.isfinite(np.asarray(pi.t))
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        n = np.asarray(si.n).reshape(-1, 3)
        p = np.asarray(si.p).reshape(-1, 3)
        qa = np.clip(p[valid] * 256.0 - 0.5, 0, 255)
        alb = np.stack([ndimage.map_coordinates(alb_vol[..., c], qa.T, order=1,
                                                mode="nearest") for c in range(3)], -1)
        nn = n[valid]; nv = int(valid.sum())
        # the emitter's per-frame canonical transform (the training entry
        # applies it internally; the GS/map queries must use the same frame)
        inv = nerf_env.world_transform().inverse()
        fwd = nerf_env.world_transform()
        upv = np.where(np.abs(nn[:, 2:3]) < 0.999, np.array([0., 0., 1.]),
                       np.array([1., 0., 0.]))
        tv = np.cross(upv, nn); tv /= np.linalg.norm(tv, axis=-1, keepdims=True)
        bv = np.cross(nn, tv)
        rng = np.random.default_rng(seed)
        u1 = rng.random((nv, n_cos)).astype(np.float32)
        u2 = rng.random((nv, n_cos)).astype(np.float32)
        r = np.sqrt(u1); a = 2 * np.pi * u2
        loc = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - u1)], -1)
        wi_c = (loc[..., 0:1] * tv[:, None] + loc[..., 1:2] * bv[:, None]
                + loc[..., 2:3] * nn[:, None]).reshape(-1, 3).astype(np.float32)
        cos_c = loc[..., 2].reshape(-1).astype(np.float32)
        # canonical-frame cosine directions (for the GS/map query and the
        # source-proposal density lookup)
        wc_can = np.asarray(inv.transform_affine(
            mi.Vector3f(*[wi_c[:, i] for i in range(3)]))).reshape(-1, 3)
        d_can_c = _perm_zxy(wc_can).astype(np.float32)
        # source samples: canonical directions, mapped to the object frame
        # for the shadow rays / NeRF eval
        bidx = rng.choice(len(bins_u), size=(nv, n_src), p=p_bin)
        aa = rng.uniform(-br / 2, br / 2, (nv, n_src))
        bb = rng.uniform(-br / 2, br / 2, (nv, n_src))
        us = (bins_u[bidx] + aa[..., None] * e1[None, None]
              + bb[..., None] * e2[None, None])
        us /= np.linalg.norm(us, axis=-1, keepdims=True)
        us_flat = us.reshape(-1, 3)
        d_can_s = _perm_zxy(us_flat).astype(np.float32)
        wi_s = np.asarray(fwd.transform_affine(
            mi.Vector3f(*[us_flat[:, i] for i in range(3)]))).reshape(-1, 3).astype(np.float32)
        p_s = (bins_L[bidx] / sumLom).reshape(-1).astype(np.float32)
        cos_s = (wi_s.reshape(nv, n_src, 3) * nn[:, None]).sum(-1).reshape(-1).astype(np.float32)
        tx = ((wc_can.reshape(nv, n_cos, 3) @ e1) /
              np.maximum(wc_can.reshape(nv, n_cos, 3) @ u_true, 1e-6))
        ty = ((wc_can.reshape(nv, n_cos, 3) @ e2) /
              np.maximum(wc_can.reshape(nv, n_cos, 3) @ u_true, 1e-6))
        ia = np.floor(tx / br).astype(int); ib = np.floor(ty / br).astype(int)
        p_s_at_c = np.zeros((nv, n_cos), np.float32)
        for kk in range(nv):
            for jj in range(n_cos):
                p_s_at_c[kk, jj] = bin_L.get((int(ia[kk, jj]), int(ib[kk, jj])),
                                             0.0) / sumLom
        p_s_at_c = p_s_at_c.reshape(-1)
        p_c_at_c = np.maximum(cos_c, 0) / np.pi
        p_c_at_s = np.maximum(cos_s, 0) / np.pi
        w_c = p_c_at_c / np.maximum(p_c_at_c + p_s_at_c, 1e-12)
        w_s = p_s / np.maximum(p_s + p_c_at_s, 1e-12)

        def shadow(dirs, nrep):
            pp = np.repeat(p[valid], nrep, axis=0)
            so = pp + 0.01 * np.repeat(nn, nrep, axis=0)
            sray = mi.Ray3f(mi.Point3f(*[so[:, i] for i in range(3)]),
                            mi.Vector3f(*[dirs[:, i] for i in range(3)]))
            occl = np.isfinite(np.asarray(
                sdf_shape.ray_intersect_preliminary(sray).t))
            return (~occl).reshape(-1).astype(np.float32)

        vis_c = shadow(wi_c, n_cos)
        vis_s = shadow(wi_s, n_src)
        pc_all = np.asarray(inv.transform_affine(
            mi.Point3f(*[p[valid][:, i] for i in range(3)]))).reshape(-1, 3)
        p_gl_v = _perm_zxy((pc_all * 2 - 1) * s).astype(np.float32)
        p_gl_c = np.repeat(p_gl_v, n_cos, axis=0)
        p_gl_s = np.repeat(p_gl_v, n_src, axis=0)
        alb_np = alb.reshape(-1, 3).astype(np.float64)
        img = cv2.imread(str(ev_images[idx]), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        mask = cv2.imread(str(ev_masks[idx]), cv2.IMREAD_UNCHANGED)[..., 0] > 128
        obs = img[pix_v, pix_u]; fg = mask[pix_v, pix_u]
        row = {"frame": int(idx),
               "rotation": int(rot_meta[idx]) if rot_meta is not None else -1,
               "fg_pixels": int(fg.sum()), "hit": nv}

        def env_L(name, origin, dirs_can, dirs_obj, nrep, o_gl):
            if name in gss:
                o = np.zeros_like(dirs_can) if origin == "center" else o_gl
                return query(gss[name],
                             torch.tensor(o, dtype=torch.float64, device=DEVICE),
                             torch.tensor(dirs_can, dtype=torch.float64, device=DEVICE),
                             cfg=cfg).cpu().numpy()
            if name == "map":
                return HS.sample_envmap(envmap, dirs_can.astype(np.float64)).reshape(-1, 3)
            if name == "nerf":
                if origin == "center":
                    pp = np.tile(np.array([0.5, 0.5, 0.5]), (nv * nrep, 1))
                else:
                    pp = np.repeat(p[valid], nrep, axis=0)
                sie = mi.SurfaceInteraction3f()
                sie.p = mi.Point3f(*[pp[:, i] for i in range(3)])
                sie.wi = mi.Vector3f(*[-dirs_obj[:, i] for i in range(3)])
                nerf_env.set_guiding_weight(mi.Float(np.ones(len(pp), np.float32)))
                with torch.no_grad():
                    return np.asarray(nerf_env.eval(sie)).reshape(-1, 3).astype(np.float64)
            raise KeyError(name)

        for name in list(gss) + ["map", "nerf"]:
            origins = ("center", "surface") if name in gss else ("surface",)
            for origin in origins:
                Lc = env_L(name, origin, d_can_c, wi_c, n_cos, p_gl_c) * vis_c[:, None]
                Ls = env_L(name, origin, d_can_s, wi_s, n_src, p_gl_s) * vis_s[:, None]
                I_c = (Lc * w_c[:, None]).reshape(nv, n_cos, 3).mean(1)
                I_s = (Ls * (w_s * np.maximum(cos_s, 0) /
                             np.maximum(p_s, 1e-12))[:, None]).reshape(nv, n_src, 3).mean(1)
                E = (I_c + I_s) * alb_np
                pred = np.zeros((len(pos), 3)); pred[valid] = E
                x = pred[fg]; y = obs[fg]
                tx2 = x / (1 + x); ty2 = y / (1 + y)
                mse = float(((tx2 - ty2) ** 2).mean())
                lin = np.abs(E - obs[valid]).mean(-1)
                cos_light = _perm_zxy(nn) @ u_true
                reg = {}
                for rname, m in (("bright", cos_light > 0.1),
                                 ("dark", cos_light < -0.1),
                                 ("shoulder", p_gl_v[:, 2] < -0.05)):
                    reg[rname] = {"n": int(m.sum()),
                                  "lin_abs": float(lin[m].mean()) if m.any() else None}
                row[f"{name}_{origin}"] = {
                    "psnr": 10 * math.log10(1 / max(mse, 1e-12)),
                    "pred_over_obs": float(x.mean() / max(y.mean(), 1e-9)),
                    "regions": reg}
        rows.append(row)
        print("frame", idx, "rot", row["rotation"], flush=True)

    agg = {}
    for name in list(gss) + ["map", "nerf"]:
        for origin in (("center", "surface") if name in gss else ("surface",)):
            key = f"{name}_{origin}"
            ps = [r[key]["psnr"] for r in rows]
            agg[key] = {"psnr": float(np.mean(ps)),
                        "psnr_median": float(np.median(ps)),
                        "per_frame": [float(x) for x in ps]}
            for rname in ("bright", "dark", "shoulder"):
                vals = [r[key]["regions"][rname]["lin_abs"] for r in rows
                        if r[key]["regions"][rname]["lin_abs"] is not None]
                agg[key][f"{rname}_lin_abs"] = float(np.mean(vals)) if vals else None
    by_rot = {}
    for r in rows:
        by_rot.setdefault(r["rotation"], []).append(r)
    for key in agg:
        agg[key]["by_rotation"] = {rot: float(np.mean([r[key]["psnr"] for r in rs]))
                                   for rot, rs in by_rot.items()}
        agg[key]["pred_over_obs"] = float(np.mean([r[key]["pred_over_obs"] for r in rows]))
    return {"rows": rows, "agg": agg}


def main():
    from gs_env import QueryConfig
    cfg = QueryConfig(max_depth=16, support="sigma3")
    Ms, rots = H.load_frames()
    fit = P2.train_fit(Ms, rots)
    P = np.array(fit["P"])
    r_gl = fit["radius"] * P2.SCENE_SCALE
    u_true = P / np.linalg.norm(P)
    core = P2.build_core(Ms, rots, P)
    shell = P2.load_shell()
    bg, n_src, prior, L = P2.background_shell(shell, u_true, max_deg=25.0)
    far_c = P2.core_env(core["bins"], P2.SHELL_R_GL, core["bin_deg"])
    near_c = P2.core_env(core["bins"], r_gl, core["bin_deg"])

    def mk(cc):
        return {"centers": torch.tensor(cc[0]), "scales": torch.tensor(cc[1]),
                "quats": torch.tensor(cc[2]), "opacities": torch.tensor(cc[3]),
                "sh": torch.tensor(cc[4])}

    far = P2.merge(bg, mk(far_c))
    near = P2.merge(bg, mk(near_c))
    old163, meta0 = build_plain_shell(Ms)
    envs = {"old16": shell, "old163": old163, "far": far, "near": near}
    print(f"core {core['n_bins']} bins flux {core['total_flux']:.3f}; "
          f"old163 bins {len(old163['centers'])}", flush=True)
    fs = os.environ.get("FRAMES")
    fsub = [int(x) for x in fs.split(",")] if fs else None
    res = shade_mis(envs, core, u_true, cfg,
                    RES=int(os.environ.get("RES", 48)),
                    n_cos=int(os.environ.get("NCOS", 8)),
                    n_src=int(os.environ.get("NSRC", 16)),
                    seed=int(os.environ.get("SEED", 0)), frame_subset=fsub)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    for k, v in res["agg"].items():
        print(f"{k}: psnr {v['psnr']:.2f} by_rot "
              f"{({r: round(x,2) for r,x in v['by_rotation'].items()})}", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
