"""Task 2: minimal spatially varying light prototype (probe interpolation).

Model:  L(x, w) = sum_k w_k(x) L_k(w),
with L_k the frozen NeRF field sampled at K surface probes, and w_k(x) an
inverse-distance / Gaussian RBF of the 3D distance between x and probe k.
The probes are placed with k-means on the training half of the GT surface
vertices; a disjoint half of the surface is held out together with the
directions, so the reported error is on unseen positions.

Labels: the targets are the NeRF emitter's queries -> this arm is a
"NeRF-distillation diagnostic" of the GS representation; the teacher cost is
reported separately.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
GS3 = r"D:/projPaperNew/results/teapot_env_gs3.pt"
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
K = 12
NDIR = 1024
NPTS = 200
NDIR_EVAL = 128


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def read_vertices(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            l = f.readline(); hdr += l
            if l.strip() == b"end_header":
                break
        h = hdr.decode("ascii", "ignore")
        nv = int([x for x in h.splitlines() if x.startswith("element vertex")][0].split()[-1])
        props = []
        for l in h.splitlines():
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                p = l.split(); props.append((p[-2], p[-1]))
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
        sizes = [np.dtype(dt[t]).itemsize for t, _ in props]
        stride = sum(sizes)
        buf = np.frombuffer(f.read(nv * stride), dtype=np.uint8).reshape(nv, stride)
        out = np.zeros((nv, 3)); names = [n for _, n in props]
        for j, n in enumerate(("x", "y", "z")):
            k = names.index(n); off = sum(sizes[:k])
            out[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
        return out


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()

    v = read_vertices(GT_MESH)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(v))
    fit_v = v[perm[: len(v) // 2]]
    hold_v = v[perm[len(v) // 2:]]

    # k-means probes on the fit half (scipy)
    from scipy.cluster.vq import kmeans2
    cen, lab = kmeans2(fit_v, K, minit="++", seed=0)
    probes = cen

    d = fib(NDIR)
    def field(points, dirs):
        """NeRF field evaluated at (len(points)*len(dirs)) pairs."""
        P = np.repeat(points, len(dirs), axis=0)
        D = np.tile(dirs, (len(points), 1))
        N = len(P)
        sie = mi.SurfaceInteraction3f()
        sie.p = mi.Point3f(*[P[:, k].astype(np.float32) for k in range(3)])
        sie.wi = mi.Vector3f(*[(-D[:, k]).astype(np.float32) for k in range(3)])
        env.set_guiding_weight(mi.Float(np.ones(N, np.float32)))
        with torch.no_grad():
            return np.asarray(env.eval(sie)).reshape(len(points), len(dirs), 3).astype(np.float64)

    # probe spherical functions (teacher samples)
    t0 = time.time()
    Lp = field(probes, d)                       # (K, NDIR, 3)
    teacher_cost = time.time() - t0
    print(f"teacher: {K} probes x {NDIR} dirs in {teacher_cost:.2f} s")

    # held-out surface points and directions
    sel = rng.choice(len(hold_v), NPTS, replace=False)
    hp = hold_v[sel]
    ev = fib(NDIR_EVAL)
    Lref = field(hp, ev)                        # (NPTS, NDIR_EVAL, 3)
    # probe interpolation: Gaussian RBF in 3D
    dist = np.linalg.norm(hp[:, None, :] - probes[None], axis=-1)   # (NPTS,K)
    sigma = np.median(np.sort(dist, axis=1)[:, 0]) * 1.5 + 1e-9
    W = np.exp(-(dist / sigma) ** 2)
    W /= W.sum(1, keepdims=True)
    # nearest probe-direction for each eval direction (probe functions share d)
    nn = np.argmin(((ev[:, None, :] - d[None]) ** 2).sum(-1), axis=1)  # (NDIR_EVAL,)
    Lpred = np.einsum("pk,kdj->pdj", W, Lp[:, nn, :])
    # centre shell (gs3) for the same (x, w)
    dsh = torch.load(GS3, map_location="cpu", weights_only=False)
    from gs_env import GaussianEnv, QueryConfig, query
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(dsh[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    s = float(pipeline.scene_scale)
    w2c = env.world_transform().inverse()
    sie = mi.SurfaceInteraction3f()
    P = np.repeat(hp, len(ev), axis=0); D = np.tile(ev, (len(hp), 1))
    sie.wi = mi.Vector3f(*[(-D[:, k]).astype(np.float32) for k in range(3)])
    vv = w2c.transform_affine(-sie.wi)
    d_gl = np.stack([np.asarray(vv.z), np.asarray(vv.x), np.asarray(vv.y)], 1)
    o_can = np.repeat(hp, len(ev), axis=0)     # the GS query is position independent; use the origin
    o_gl = np.zeros_like(o_can)
    qcfg = QueryConfig(max_depth=3, support="icosphere", chunk_size=512,
                       fast_topk=True, candidate_k=128)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        Lc = query(shell, torch.tensor(o_gl, dtype=torch.float64, device=dev),
                   torch.tensor(d_gl, dtype=torch.float64, device=dev),
                   cfg=qcfg).cpu().numpy()
    torch.cuda.synchronize(); shell_cost = time.time() - t0
    Lc = Lc.reshape(len(hp), len(ev), 3)

    def rel(a, b):
        return float(np.abs(a - b).sum() / (np.abs(b).sum() + 1e-12))

    out = {"K": K, "ndir": NDIR, "npts": NPTS,
           "relL1_probe_vs_nerf": rel(Lpred, Lref),
           "relL1_centre_shell_vs_nerf": rel(Lc, Lref),
           "teacher_cost_s": teacher_cost,
           "shell_query_cost_s": shell_cost,
           "n_field_evals": int(NPTS * NDIR_EVAL)}
    print("held-out positions: probe relL1 %.3f | centre-shell relL1 %.3f" %
          (out["relL1_probe_vs_nerf"], out["relL1_centre_shell_vs_nerf"]))
    print("cost: teacher %.2fs (%d probes x %d dirs), shell query %.2fs for %d rays" %
          (teacher_cost, K, NDIR, shell_cost, NPTS * NDIR_EVAL))
    json.dump(out, open(r"D:/projPaperNew/results/teapot_probe_prototype.json", "w"), indent=2)


if __name__ == "__main__":
    main()
