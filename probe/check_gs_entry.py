"""Integration check for the final GS light (background shell + near lamp).

1. Training entry (VonMisesFisherEmitter.eval -> gs_env_op) vs the direct
   query, on the same surface rays, for a rotation-0 and a rotation-90 frame.
2. Canonical-frame check: the emitter undoes the per-frame environment
   rotation; the direct query must use the same canonical point.
3. Indexed vs brute-force query, including the near-lamp contribution.
4. Position gradient: autograd vs finite differences.

Run from the nerf-emitter repo root:
    GS_MAX_DEPTH=16 python D:/projPaperNew/probe/check_gs_entry.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")

import numpy as np
import torch

import mitsuba as mi
mi.set_variant("cuda_ad_rgb")

from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
from gs_env import query, query_indexed, GaussianEnv, QueryConfig

CFG = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/config_gs_final_check.yml"
M_MI2GL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)
OUT = r"D:/projPaperNew/results/gs_entry_check.json"


def perm(v):
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], -1)


def main():
    config, pipeline, ckpt, step = eval_setup(Path(CFG), test_mode="test")
    env = pipeline.sdf_scene.environment()
    gs = env.gs_env
    cfgq = env.gs_cfg
    idx = env.gs_index
    sdf = pipeline.sdf_object
    cameras = pipeline.datamanager.eval_dataset.cameras
    s = pipeline.scene_scale
    print("step", step, "gs", len(gs), "index", None if idx is None else idx.k_bin,
          "cfg", cfgq.max_depth, cfgq.candidate_k, flush=True)

    res = {"step": int(step), "n_gs": len(gs), "k_bin": None if idx is None else int(idx.k_bin),
           "qcfg": {"max_depth": cfgq.max_depth, "candidate_k": cfgq.candidate_k},
           "frames": {}}
    RES = 12
    NS = 4
    xs = (np.arange(RES, dtype=np.float32) + 0.5) / RES
    gx, gy = np.meshgrid(xs, xs)
    pos = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float32)
    for fidx in (0, 6):
        sensor = pipeline.get_mi_sensor(cameras, fidx, filter_type="box")
        pos_s = mi.Point2f(pos[:, 0], pos[:, 1])
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s,
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        valid = np.isfinite(np.asarray(pi.t))
        si = sdf.compute_surface_interaction(ray, pi.t)
        n = np.asarray(si.n).reshape(-1, 3)[valid]
        p = np.asarray(si.p).reshape(-1, 3)[valid]
        rng = np.random.default_rng(0)
        u1 = rng.random((len(p), NS)); u2 = rng.random((len(p), NS))
        r = np.sqrt(u1); a = 2 * np.pi * u2
        loc = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - u1)], -1)
        up = np.where(np.abs(n[:, 2:3]) < 0.999, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
        t = np.cross(up, n); t /= np.linalg.norm(t, axis=-1, keepdims=True)
        b = np.cross(n, t)
        wi = (loc[..., 0:1] * t[:, None] + loc[..., 1:2] * b[:, None]
              + loc[..., 2:3] * n[:, None]).reshape(-1, 3).astype(np.float32)
        pp = np.repeat(p, NS, axis=0)
        nq = len(wi)
        # entry
        sie = mi.SurfaceInteraction3f()
        sie.p = mi.Point3f(*[pp[:, i] for i in range(3)])
        sie.wi = mi.Vector3f(*[-wi[:, i] for i in range(3)])
        env.set_guiding_weight(mi.Float(np.ones(nq, np.float32)))
        with torch.no_grad():
            L_entry = np.asarray(env.eval(sie)).reshape(-1, 3).astype(np.float64)
        # raw MI-frame query
        p_gl = perm((pp * 2 - 1) * s).astype(np.float64)
        d_gl = perm(wi).astype(np.float64)
        with torch.no_grad():
            L_raw = query(gs, torch.tensor(p_gl), torch.tensor(d_gl), cfg=cfgq).numpy()
        # canonical-frame query (the emitter's inv transform)
        inv = env.world_transform().inverse()
        pc = np.asarray(inv.transform_affine(mi.Point3f(*[pp[:, i] for i in range(3)]))).reshape(-1, 3)
        dc = np.asarray(inv.transform_affine(mi.Vector3f(*[wi[:, i] for i in range(3)]))).reshape(-1, 3)
        p_gl_c = perm((pc * 2 - 1) * s).astype(np.float64)
        d_gl_c = perm(dc).astype(np.float64)
        with torch.no_grad():
            L_can = query(gs, torch.tensor(p_gl_c), torch.tensor(d_gl_c), cfg=cfgq).numpy()
        # indexed vs brute force on the canonical points
        if idx is not None:
            with torch.no_grad():
                L_idx = query_indexed(gs, torch.tensor(p_gl_c), torch.tensor(d_gl_c),
                                      idx, cfg=cfgq).numpy()
        else:
            L_idx = L_can
        # near-lamp-only query (the last n_near Gaussians)
        n_near = 0
        try:
            ck = torch.load(r"D:/projPaperNew/results/head_env_final_near.pt", weights_only=False)
            n_near = int(ck.get("meta", {}).get("n_near", 0) or 0)
        except Exception:
            pass
        L_near = None
        if n_near > 0:
            near_gs = GaussianEnv(*(ck[k][-n_near:].to(gs.centers.device) for k in
                                    ("centers", "scales", "quats", "opacities", "sh")))
            with torch.no_grad():
                L_near = query(near_gs, torch.tensor(p_gl_c), torch.tensor(d_gl_c), cfg=cfgq).numpy()

        def rel(a, b):
            return float(np.abs(a - b).mean() / max(np.abs(b).mean(), 1e-9))
        row = {"n_rays": int(nq),
               "entry_vs_canonical_rel": rel(L_entry, L_can),
               "entry_vs_raw_rel": rel(L_entry, L_raw),
               "indexed_vs_bruteforce_rel": rel(L_idx, L_can),
               "entry_mean": float(L_entry.mean()),
               "canonical_mean": float(L_can.mean()),
               "raw_mean": float(L_raw.mean())}
        if L_near is not None:
            row["near_lamp_L_mean"] = float(L_near.mean())
            row["near_lamp_frac_nonzero"] = float((L_near.mean(-1) > 1e-6).mean())
            # does the indexed result include the near lamp?
            row["indexed_vs_canonical_rel_where_near"] = rel(
                L_idx[L_near.mean(-1) > 1e-6], L_can[L_near.mean(-1) > 1e-6])
        res["frames"][str(fidx)] = row
        print(fidx, json.dumps(row), flush=True)

    # position gradient: autograd vs finite differences
    o = torch.tensor(p_gl_c[:64], dtype=torch.float64, requires_grad=True)
    d = torch.tensor(d_gl_c[:64], dtype=torch.float64)
    L = query(gs, o, d, cfg=cfgq)
    loss = L[:, 0].sum()
    g = torch.autograd.grad(loss, o)[0].numpy()
    eps = 1e-4
    fd = []
    for k in range(3):
        e = np.zeros(3); e[k] = eps
        with torch.no_grad():
            Lp = query(gs, torch.tensor(p_gl_c[:64] + e), d, cfg=cfgq)[:, 0].sum().item()
            Lm = query(gs, torch.tensor(p_gl_c[:64] - e), d, cfg=cfgq)[:, 0].sum().item()
        fd.append((Lp - Lm) / (2 * eps))
    autograd_sum = g.sum(0)
    res["gradient"] = {"autograd_sum": autograd_sum.tolist(), "fd_sum": fd,
                       "rel_diff": float(np.abs(autograd_sum - np.array(fd)).sum() /
                                         max(np.abs(np.array(fd)).sum(), 1e-12))}
    print("gradient", json.dumps(res["gradient"]), flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
