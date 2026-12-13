"""Task 1: multi-position illumination comparison at Teapot surface points.

For a few surface points x (body / spout / handle) and the same incident
directions omega, we evaluate:
  * the frozen NeRF emitter:  L_nerf(x, w)      (pipeline eval, scene frame)
  * the raw environment map:  L_map(w)          (the emitter's eval_spectrum)
  * the GS shell (centre):    L_gs(w)           (gs_env.query through the same
                                                 mi->GL mapping as the op)
and the foreground visibility V(x, w) by ray casting the GT mesh, separately.
This separates the information lost by using a position-independent map (the
spatial variation) from the error introduced by converting the map to a GS
shell (the representation error).

Usage: python experiments/teapot_multipos_light.py
Writes results/teapot_multipos_light.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
GS3 = r"D:/projPaperNew/results/teapot_env_gs3.pt"
GS2 = r"D:/projPaperNew/results/teapot_env_gs2.pt"
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
NDIR = 256




def read_ply_mesh(path):
    """vertices (nv,3) and triangle faces (nf,3) from a binary little-endian PLY."""
    with open(path, "rb") as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if line.strip() == b"end_header":
                break
        h = hdr.decode("ascii", errors="ignore")
        nv = int([l for l in h.splitlines() if l.startswith("element vertex")][0].split()[-1])
        nf = 0
        for l in h.splitlines():
            if l.startswith("element face"):
                nf = int(l.split()[-1])
        vprops = []
        for l in h.splitlines():
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                q = l.split()
                vprops.append((q[-2], q[-1]))
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
        sizes = [np.dtype(dt[t]).itemsize for t, _ in vprops]
        stride = sum(sizes)
        buf = np.frombuffer(f.read(nv * stride), dtype=np.uint8).reshape(nv, stride)
        V = np.zeros((nv, 3))
        names = [n for _, n in vprops]
        for j, n in enumerate(("x", "y", "z")):
            k = names.index(n)
            off = sum(sizes[:k])
            V[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[vprops[k][0]]).ravel()
        F = np.zeros((nf, 3), np.int64)
        for i in range(nf):
            cnt = np.frombuffer(f.read(1), dtype=np.uint8)[0]
            idx = np.frombuffer(f.read(4 * cnt), dtype=np.int32)
            F[i] = idx[:3]
        return V, F


def visibility(V, F, o, dirs):
    """True where the ray from o along dir is NOT blocked by a face."""
    v0 = V[F[:, 0]]; e1 = V[F[:, 1]] - v0; e2 = V[F[:, 2]] - v0
    out = np.ones(len(dirs))
    for st in range(0, len(dirs), 8):
        d = dirs[st:st + 8]
        O = o[None, None] + d[:, None] * 1e-4
        pvec = np.cross(d[:, None, :], e2[None])
        det = (e1[None] * pvec).sum(-1)
        ok = np.abs(det) > 1e-10
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tvec = O - v0[None]
        u = (tvec * pvec).sum(-1) * inv
        qvec = np.cross(tvec, e1[None])
        v = (qvec * d[:, None, :]).sum(-1) * inv
        t = (qvec * e2[None]).sum(-1) * inv
        hit = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        out[st:st + 8] = ~hit.any(1)
    return out


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def pick_surface_points():
    v, _ = read_ply_mesh(GT_MESH)
    c = v.mean(0)
    pts = {}
    # extreme points along the axes as proxies for spout / handle / lid / body
    for name, axis, sign in (("spout", 0, 1), ("handle", 0, -1),
                             ("lid", 2, 1), ("base", 2, -1),
                             ("body_front", 1, 1), ("body_back", 1, -1)):
        proj = (v - c) @ np.eye(3)[axis]
        idx = np.argmax(proj) if sign > 0 else np.argmin(proj)
        pts[name] = v[idx].tolist()
    return pts, v, c


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()
    s = float(pipeline.scene_scale)
    w2c = env.world_transform().inverse()

    pts, verts, cen = pick_surface_points()
    d = fib(NDIR)

    # GS shell in GL coordinates
    dsh = torch.load(GS3, map_location="cpu", weights_only=False)
    from gs_env import GaussianEnv, QueryConfig, query
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(dsh[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    dsh2 = torch.load(GS2, map_location="cpu", weights_only=False)
    shell2 = GaussianEnv(*(dsh2[k].double().to(dev) for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
    qcfg = QueryConfig(max_depth=3, support="icosphere", chunk_size=512,
                       fast_topk=True, candidate_k=128)

    # visibility by ray casting the GT mesh (once per point/direction)
    gtv, gtf = read_ply_mesh(GT_MESH)

    out = {"n_dirs": NDIR, "points": pts, "per_point": {}}
    for name, x in pts.items():
        x = np.asarray(x)
        sie = mi.SurfaceInteraction3f()
        sie.p = mi.Point3f(*[np.full(NDIR, float(v), np.float32) for v in x])
        sie.wi = mi.Vector3f(*[(-d[:, k]).astype(np.float32) for k in range(3)])
        env.set_guiding_weight(mi.Float(np.ones(NDIR, np.float32)))
        with torch.no_grad():
            L_nerf = np.asarray(env.eval(sie)).reshape(-1, 3).astype(np.float64)
        # raw map through the emitter's own sampling
        vv = w2c.transform_affine(-sie.wi)
        uv = mi.Point2f(mi.Float(np.arctan2(np.asarray(vv.x), -np.asarray(vv.z)) / (2 * np.pi)),
                        mi.Float(np.arccos(np.clip(np.asarray(vv.y), -1, 1)) / np.pi))
        L_map = np.asarray(env.eval_spectrum(uv, mi.Color0f(),
                                             mi.Bool(np.ones(NDIR, bool)))).reshape(-1, 3).astype(np.float64)
        # GS shell through the same mapping as the op
        pc = w2c.transform_affine(sie.p)
        p_gl = np.stack([(np.asarray(pc.z) * 2 - 1) * s,
                         (np.asarray(pc.x) * 2 - 1) * s,
                         (np.asarray(pc.y) * 2 - 1) * s], 1)
        d_gl = np.stack([np.asarray(vv.z), np.asarray(vv.x), np.asarray(vv.y)], 1)
        with torch.no_grad():
            L_gs = query(shell, torch.tensor(p_gl, dtype=torch.float64, device=dev),
                         torch.tensor(d_gl, dtype=torch.float64, device=dev),
                         cfg=qcfg).cpu().numpy()
            L_gs2 = query(shell2, torch.tensor(p_gl, dtype=torch.float64, device=dev),
                          torch.tensor(d_gl, dtype=torch.float64, device=dev),
                          cfg=qcfg).cpu().numpy()
        # visibility: cast slightly offset rays from x along w = -wi
        V = visibility(gtv, gtf, x, d)
        def rel(a, b, mask=None):
            if mask is None:
                return float(np.abs(a - b).sum() / (np.abs(b).sum() + 1e-12))
            return float(np.abs(a[mask] - b[mask]).sum() / (np.abs(b[mask]).sum() + 1e-12))
        vis = V > 0.5
        row = {
            "point": x.tolist(), "visible_frac": float(vis.mean()),
            "relL1_nerf_vs_map_all": rel(L_nerf, L_map),
            "relL1_nerf_vs_map_vis": rel(L_nerf, L_map, vis),
            "relL1_gs_vs_map_all": rel(L_gs, L_map),
            "relL1_gs_vs_nerf_all": rel(L_gs, L_nerf),
            "relL1_gs_vs_nerf_vis": rel(L_gs, L_nerf, vis),
            "relL1_vmap_vs_nerf": rel(L_map * V[:, None], L_nerf),
            "relL1_gs2_vs_map": rel(L_gs2, L_map),
            "relL1_gs2_vs_nerf": rel(L_gs2, L_nerf),
            "mean_nerf": L_nerf.mean(0).tolist(), "mean_map": L_map.mean(0).tolist(),
            "mean_gs": L_gs.mean(0).tolist(),
        }
        out["per_point"][name] = row
        print(f"{name:11s} vis {row['visible_frac']:.2f} | nerf-vs-map {row['relL1_nerf_vs_map_all']:.3f} "
              f"(vis {row['relL1_nerf_vs_map_vis']:.3f}) | gs-vs-map {row['relL1_gs_vs_map_all']:.3f} "
              f"| gs-vs-nerf {row['relL1_gs_vs_nerf_all']:.3f} (vis {row['relL1_gs_vs_nerf_vis']:.3f}) "
              f"| gs2: vs-map {row['relL1_gs2_vs_map']:.3f} vs-nerf {row['relL1_gs2_vs_nerf']:.3f} "
              f"| means n/m/g3/g2 {np.round(row['mean_nerf'],2)}/{np.round(row['mean_map'],2)}/{np.round(row['mean_gs'],2)}")
    json.dump(out, open(r"D:/projPaperNew/results/teapot_multipos_light.json", "w"), indent=2)


if __name__ == "__main__":
    main()
