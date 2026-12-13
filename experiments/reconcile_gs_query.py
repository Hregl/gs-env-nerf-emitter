"""§2.54: per-ray reconciliation of the Mitsuba GS emitter eval vs the Python
reference query.

At three fixed surface points (cam 172 (8,9), cam 102 (4,14), cam 167 (4,13))
a Fibonacci hemisphere of 256 world directions is used for both sides.  The
Mitsuba side evaluates the scene's GS emitter with si.p = p, si.wi = -d; the
Python side evaluates gs_env.query(shell) + query(lamp).  Several frame /
support variants are tested to see which one, if any, reproduces the emitter:

  baseline       p_gl = perm(inv(p)*2-1)*s ; d_can = perm(inv(d))
  no_inv_p       p_gl = perm(p*2-1)*s ;    d_can = perm(inv(d))
  no_inv_d       p_gl = perm(inv(p)*2-1)*s ; d_can = perm(d)
  no_perm        p_gl = inv(p)*2-1)*s ;    d_can = inv(d)
  support_sigma3 / max_depth 64 as extra query variants (baseline frame)
  wi_plus        si.wi = +d (emitter-side sign test)

Also times the emitter eval and the Python query per ray and reports the
actual training-path ray counts from the u48 run log.

Writes results/gs_query_reconcile.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import torch

ROOT = r"D:/projPaperNew/results"
CFG = r"D:/projPaperNew/configs/config_pair_init_exact_gs_s0.yml"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_DIRS = 256
POINTS = ((172, 8, 9), (102, 4, 14), (167, 4, 13))


def perm(v):
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def fib_hemisphere(n, seed=0):
    """Cosine-ish hemisphere in local z-up coordinates."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)          # 0..pi/2
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], -1)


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

    env_shell = zeroed(slice(n_far, None))
    env_lamp = zeroed(slice(0, n_far))
    qcfg = QueryConfig(max_depth=16, support="icosphere")
    qcfg_s3 = QueryConfig(max_depth=16, support="sigma3")
    qcfg_d64 = QueryConfig(max_depth=64, support="icosphere")

    def surface_point(cam, u, v):
        idx = names.index(f"{cam:04d}.exr")
        sensor = pipeline.get_mi_sensor(cameras, idx, filter_type="box")
        pos = mi.Point2f((u + 0.5) / 16.0, (v + 0.5) / 16.0)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos,
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        si = sdf.compute_surface_interaction(ray, pi.t)
        p = np.asarray(si.p).reshape(3).astype(np.float64)
        n = np.asarray(si.n).reshape(3).astype(np.float64)
        n /= max(np.linalg.norm(n), 1e-12)
        return p, n

    out = {"n_dirs": N_DIRS, "points": []}
    t_op_total = 0.0
    t_py_total = 0.0
    n_rays_total = 0
    for cam, u, v in POINTS:
        p, n = surface_point(cam, u, v)
        up = np.array([0., 0., 1.]) if abs(n[2]) < 0.999 else np.array([1., 0., 0.])
        t1 = np.cross(up, n); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        loc = fib_hemisphere(N_DIRS)
        wdir = (loc[:, 0:1] * t1 + loc[:, 1:2] * t2 + loc[:, 2:3] * n)

        inv = emitter.world_transform().inverse()

        def py_query(mode):
            if mode == "baseline" or mode == "support_s3" or mode == "maxd64":
                pc = np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3)
                p_gl = perm((pc * 2 - 1) * s).astype(np.float32)
                dc = np.asarray(inv.transform_affine(
                    mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)
                dcan = perm(dc).astype(np.float32)
                cfg = qcfg if mode == "baseline" else (qcfg_s3 if mode == "support_s3" else qcfg_d64)
            elif mode == "no_inv_p":
                p_gl = perm((p * 2 - 1) * s).astype(np.float32)
                dc = np.asarray(inv.transform_affine(
                    mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)
                dcan = perm(dc).astype(np.float32); cfg = qcfg
            elif mode == "no_inv_d":
                pc = np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3)
                p_gl = perm((pc * 2 - 1) * s).astype(np.float32)
                dcan = perm(wdir).astype(np.float32); cfg = qcfg
            elif mode == "no_perm":
                pc = np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3)
                p_gl = ((pc * 2 - 1) * s).astype(np.float32)
                dc = np.asarray(inv.transform_affine(
                    mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)
                dcan = dc.astype(np.float32); cfg = qcfg
            else:
                raise KeyError(mode)
            o = np.repeat(p_gl[None], N_DIRS, 0)
            q = (query(env_shell, torch.tensor(o, dtype=torch.float64, device=DEV),
                       torch.tensor(dcan, dtype=torch.float64, device=DEV), cfg=cfg)
                 + query(env_lamp, torch.tensor(o, dtype=torch.float64, device=DEV),
                         torch.tensor(dcan, dtype=torch.float64, device=DEV), cfg=cfg))
            return q.cpu().numpy()

        def op_eval(sign=1.0):
            sie = mi.SurfaceInteraction3f()
            sie.p = mi.Point3f(*[np.full(N_DIRS, p[i]) for i in range(3)])
            sie.wi = mi.Vector3f(*[-sign * wdir[:, i] for i in range(3)])
            return np.asarray(emitter.eval(sie)).reshape(-1, 3).astype(np.float64)

        t0 = time.time(); Lo = op_eval(); t_op = time.time() - t0
        t0 = time.time(); Lq = py_query("baseline"); t_py = time.time() - t0
        t_op_total += t_op; t_py_total += t_py; n_rays_total += N_DIRS

        def stats(A, B):
            g = slice(1, 2)
            a = A[:, 1]; b = B[:, 1]
            ratio = float(a.mean() / max(b.mean(), 1e-12))
            rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
            med = float(np.median(a / np.maximum(b, 1e-12)))
            return {"op_over_query_mean": ratio, "rel_l2": rel,
                    "median_ratio": med,
                    "corr": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None}

        row = {"camera": cam, "uv": [u, v], "p": p.tolist(), "n": n.tolist(),
               "op_time_s": t_op, "py_time_s": t_py,
               "baseline": stats(Lo, Lq)}
        for mode in ("no_inv_p", "no_inv_d", "no_perm", "support_s3", "maxd64"):
            row[mode] = stats(Lo, py_query(mode))
        Lo_plus = op_eval(sign=-1.0)
        row["wi_plus"] = stats(Lo_plus, Lq)
        # lamp/shell split on the baseline
        q_shell = query(env_shell, torch.tensor(np.repeat(perm((np.asarray(inv.transform_affine(mi.Point3f(*p))).reshape(3) * 2 - 1) * s)[None], N_DIRS, 0), dtype=torch.float64, device=DEV),
                        torch.tensor(perm(np.asarray(inv.transform_affine(mi.Vector3f(*[wdir[:, i] for i in range(3)]))).reshape(-1, 3)).astype(np.float32), dtype=torch.float64, device=DEV), cfg=qcfg).cpu().numpy()
        lamp_dom = q_shell[:, 1].mean() < 0.5 * Lq[:, 1].mean()
        row["lamp_dominated_frac"] = float(lamp_dom.mean())
        out["points"].append(row)

    out["timing"] = {"op_s_per_ray": t_op_total / n_rays_total,
                     "py_s_per_ray": t_py_total / n_rays_total,
                     "note": "op = one batched emitter.eval of N=256; py = one "
                             "batched query(shell)+query(lamp)"}
    out["training_logs"] = _training_ray_counts()
    json.dump(out, open(os.path.join(ROOT, "gs_query_reconcile.json"), "w"), indent=2)
    for r in out["points"]:
        print(f"cam {r['camera']} {r['uv']}: baseline ratio {r['baseline']['op_over_query_mean']:.2f} "
              f"rel {r['baseline']['rel_l2']:.2f} | best variants: "
              + ", ".join(f"{m} {r[m]['op_over_query_mean']:.2f}/{r[m]['rel_l2']:.2f}"
                          for m in ("no_inv_p", "no_inv_d", "no_perm", "support_s3", "maxd64", "wi_plus")))
    print("timing per ray: op %.2e s, py %.2e s" % (out["timing"]["op_s_per_ray"], out["timing"]["py_s_per_ray"]))


def _training_ray_counts():
    import re
    out = {}
    for p in ("tools/arm_k16_120.log", "tools/arm_l1lin_120_fast.log"):
        fp = os.path.join(r"D:/projPaperNew", p)
        if not os.path.exists(fp):
            continue
        tot = calls = 0
        for line in open(fp, encoding="utf-8", errors="ignore"):
            m = re.search(r"\[gsop\] call \d+ N=(\d+) total=(\d+)", line)
            if m:
                calls += 1
                tot = int(m.group(2))
        out[p] = {"gsop_calls": calls, "last_total_rays": tot}
    return out


if __name__ == "__main__":
    main()
