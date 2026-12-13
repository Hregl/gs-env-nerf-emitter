"""Incident-direction probes for the dark-side over-bright pixels (§2.42).

Pixel selection uses the same masks as §2.41 (cam 102/167: global dark mask,
cam 172: camera-local dark mask as the lamp-affected control).  Because the
step-0 diagnostic renders are 16x16, a pixel covers a large solid angle; each
candidate pixel is hit-tested on a sub-pixel grid and only hitting candidates
are kept.

At the selected surface point a fixed set of cosine-weighted incident
directions is used for all three lights (GS shell, GS near lamp, frozen NeRF)
with the same visibility (shadow rays against the SDF) and the same diffuse
weight cos/pi.  Contributions are binned by world direction; GS-minus-NeRF per
bin is the quantity of interest.  N=64 by default, two seeds; PROBE_N /
PROBE_SEEDS override.

Outputs results/dark_side_probes.json.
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
N_SPP = int(os.environ.get("PROBE_N", "64"))
SEEDS = tuple(int(x) for x in os.environ.get("PROBE_SEEDS", "0,1").split(","))
BIN_DEG = 45.0
# (camera image number, mask kind, number of probes)
PROBES = ((102, "global", 3), (167, "global", 3), (172, "local", 2))
SUBGRID = [(0.5, 0.5), (0.5, 0.25), (0.5, 0.75), (0.25, 0.5), (0.75, 0.5),
           (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75),
           (0.5, 0.1), (0.5, 0.9), (0.1, 0.5), (0.9, 0.5),
           (0.1, 0.1), (0.1, 0.9), (0.9, 0.1), (0.9, 0.9)]


def _perm_zxy(v):
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def load_cams(tag, step=0):
    d = os.path.join(ROOT, f"grad_diag_fixed_{tag}", f"step{step}")
    out = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith("_pred.npy")):
        b = f[:-len("_pred.npy")]
        out[b] = (np.load(os.path.join(d, b + "_pred.npy"))[..., :3],
                  np.load(os.path.join(d, b + "_obs.npy"))[..., :3],
                  np.load(os.path.join(d, b + "_mask.npy")) > 0.5)
    return out


def try_hit(sensor, sdf_shape, u, v, W, H):
    import mitsuba as mi
    for du, dv in SUBGRID:
        pos = mi.Point2f((u + du) / W, (v + dv) / H)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos,
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        if np.all(np.isfinite(np.asarray(pi.t).reshape(-1))):
            return ray, pi, du, dv
    return None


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

    o = load_cams("orig")
    so = load_cams("shellonly")
    lum_all = np.concatenate([v[1][v[2]].mean(1) for v in o.values()])
    gthr = float(np.median(lum_all))

    probes = []
    for cam_no, kind, k in PROBES:
        key = [kk for kk in o if kk.endswith(f"_{cam_no}")][0]
        po, ob, m = o[key]
        ps = so[key][0]
        W, H = po.shape[1], po.shape[0]
        lum = ob.mean(-1)
        thr = gthr if kind == "global" else float(np.median(lum[m]))
        dark = m & (lum <= thr)
        dg = po[..., 1] - ob[..., 1]
        shg = ps[..., 1] - ob[..., 1]
        sel = (dark & (dg > 0) & ((shg > 0) if kind == "global" else
                                  (shg < 0.25 * dg)))
        ys, xs = np.nonzero(sel)
        order = np.argsort(-dg[ys, xs])
        cam_idx = names.index(f"{cam_no:04d}.exr")
        sensor = pipeline.get_mi_sensor(cameras, cam_idx, filter_type="box")
        got = 0
        for j in order:
            if got >= k:
                break
            hit = try_hit(sensor, sdf_shape, float(xs[j]), float(ys[j]), W, H)
            if hit is None:
                continue
            probes.append({"camera": int(cam_no), "key": key,
                           "u": int(xs[j]), "v": int(ys[j]), "W": W, "H": H,
                           "mask": kind, "dark_threshold": thr,
                           "obs_g": float(ob[ys[j], xs[j], 1]),
                           "orig_g": float(po[ys[j], xs[j], 1]),
                           "shell_g": float(ps[ys[j], xs[j], 1]),
                           "sub": [hit[2], hit[3]]})
            got += 1
        print(f"cam {cam_no}: {got}/{k} probes hit (selection {len(order)})")

    rows = []
    for pr in probes:
        cam_idx = names.index(f"{pr['camera']:04d}.exr")
        sensor = pipeline.get_mi_sensor(cameras, cam_idx, filter_type="box")
        ray, pi, du, dv = try_hit(sensor, sdf_shape, pr["u"], pr["v"],
                                  pr["W"], pr["H"])
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        p = np.asarray(si.p).reshape(3).astype(np.float64)
        n = np.asarray(si.n).reshape(3).astype(np.float64)
        n /= max(np.linalg.norm(n), 1e-12)
        d_cam = np.asarray(ray.d).reshape(3).astype(np.float64)
        if float(n @ d_cam) > 0.0:      # outward normal must face the camera
            n = -n
        inv = nerf_env.world_transform().inverse()
        # the GS query lives in the emitter's object frame: the surface point
        # must undergo the same per-frame inverse transform as the directions
        pc = np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3)
        p_gl = _perm_zxy((pc * 2 - 1) * s).astype(np.float32)

        up = np.array([0., 0., 1.]) if abs(n[2]) < 0.999 else np.array([1., 0., 0.])
        t1 = np.cross(up, n); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)

        per_seed = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            u1 = rng.random(N_SPP); u2 = rng.random(N_SPP)
            r = np.sqrt(u1); a = 2 * np.pi * u2
            loc = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - u1)], -1)
            wdir = (loc[:, 0:1] * t1 + loc[:, 1:2] * t2
                    + loc[:, 2:3] * n).astype(np.float64)
            cos = loc[:, 2]
            so_ = p + 0.01 * n
            sray = mi.Ray3f(mi.Point3f(*so_),
                            mi.Vector3f(*[wdir[:, i] for i in range(3)]))
            vis = (~np.isfinite(np.asarray(
                sdf_shape.ray_intersect_preliminary(sray).t))).astype(np.float64)
            wc = np.asarray(inv.transform_affine(
                mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)
            dcan = _perm_zxy(wc).astype(np.float32)
            o_gl = np.repeat(p_gl[None], N_SPP, 0)
            L_shell = query(env_shell, torch.tensor(o_gl, dtype=torch.float64, device=DEV),
                            torch.tensor(dcan, dtype=torch.float64, device=DEV), cfg=qcfg).cpu().numpy()
            L_lamp = query(env_lamp, torch.tensor(o_gl, dtype=torch.float64, device=DEV),
                           torch.tensor(dcan, dtype=torch.float64, device=DEV), cfg=qcfg).cpu().numpy()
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
            bins = {}
            for j in range(N_SPP):
                b = bins.setdefault((int(ia[j]), int(ie[j])),
                                    {"n": 0, "shell": np.zeros(3),
                                     "lamp": np.zeros(3), "nerf": np.zeros(3)})
                b["n"] += 1
                for nm in ("shell", "lamp", "nerf"):
                    b[nm] += C[nm][j]
            top = sorted(bins.items(), key=lambda kv: -(
                (kv[1]["shell"] + kv[1]["lamp"] - kv[1]["nerf"])[1:3].sum()))
            top = [{"bin": list(k),
                    "az_center": (k[0] + 0.5) * BIN_DEG,
                    "el_center": (k[1] + 0.5) * BIN_DEG - 90.0,
                    "n": v["n"],
                    "shell_gb": [float(x) for x in v["shell"][1:3]],
                    "lamp_gb": [float(x) for x in v["lamp"][1:3]],
                    "gs_minus_nerf_gb": [float(x) for x in
                                         (v["shell"] + v["lamp"] - v["nerf"])[1:3]]}
                   for k, v in top[:3]]
            tot = {nm: C[nm][:, 1:3].sum(0) for nm in ("shell", "lamp", "nerf")}
            raw = {"az": az.tolist(), "el": el.tolist(),
                   "cos": cos.tolist(), "vis": vis.tolist(),
                   "shell_gb": C["shell"][:, 1:3].tolist(),
                   "lamp_gb": C["lamp"][:, 1:3].tolist(),
                   "nerf_gb": C["nerf"][:, 1:3].tolist()}
            per_seed.append({
                "seed": seed,
                "mean_irradiance_gb": [float(x) for x in
                                       (tot["shell"] + tot["lamp"]) / N_SPP],
                "mean_gs_minus_nerf_gb": [float(x) for x in
                                          ((tot["shell"] + tot["lamp"] - tot["nerf"]) / N_SPP)],
                "total_shell_gb": [float(x) for x in tot["shell"]],
                "total_lamp_gb": [float(x) for x in tot["lamp"]],
                "total_nerf_gb": [float(x) for x in tot["nerf"]],
                "top_bins": top,
                "raw": raw,
            })
        rows.append({**pr, "hit": True, "pipeline_p": [float(x) for x in p],
                     "normal": [float(x) for x in n], "seeds": per_seed})

    out = {"n_spp": N_SPP, "seeds": list(SEEDS), "bin_deg": BIN_DEG,
           "global_dark_threshold": gthr,
           "support": "icosphere",
           "mask_note": "cam 102/167 use the global dark mask (the 154-pixel "
                        "table); cam 172 uses its camera-local dark mask where "
                        "it is lamp-affected (0 px under the global mask)",
           "probes": rows}
    with open(os.path.join(ROOT, "dark_side_probes.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {len(rows)} probes")
    for r in rows:
        print("cam", r["camera"], (r["u"], r["v"]),
              "sub", [round(x, 2) for x in r["sub"]],
              "normal", [round(x, 2) for x in r["normal"]])


if __name__ == "__main__":
    main()
