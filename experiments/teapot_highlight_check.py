"""View-19 highlight check (independent-seed mask, same-path integration).

1. Mask: a high-spp teacher render with seed 12345 selects the brightest 1%
   of foreground pixels; fixed afterwards.
2. Image-domain: teacher and K=12 probe rendered with another seed (6789);
   mean linear luminance within the mask and the sum ratio.
3. Same-path integration: at each mask pixel's actual surface hit point on
   the reconstructed mesh, sample GGX directions (two independent seeds),
   ray-cast visibility once, and evaluate the incident light from the teacher
   and from the K=12 probe on the SAME directions/weights.

Usage: python experiments/teapot_highlight_check.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"  # visibility/hit proxy (75k verts)
PROBE = r"D:/projPaperNew/results/teapot_probe_K12_c1.pt"
VIEW = 19
OUT = r"D:/projPaperNew/results/teapot_highlight_v19"
SEED_MASK, SEED_IMG = 12345, 6789
NDIR = 128
NMAX_PX = 48
ROUGH = 0.2436  # NeRF baseline material at step 2319


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], 1)


def read_ply_mesh(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            l = f.readline(); hdr += l
            if l.strip() == b"end_header":
                break
        h = hdr.decode("ascii", "ignore")
        nv = int([x for x in h.splitlines() if x.startswith("element vertex")][0].split()[-1])
        nf = int([x for x in h.splitlines() if x.startswith("element face")][0].split()[-1])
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
        V = np.zeros((nv, 3)); names = [n for _, n in props]
        for j, n in enumerate(("x", "y", "z")):
            k = names.index(n); off = sum(sizes[:k])
            V[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
        F = np.zeros((nf, 3), np.int64)
        for i in range(nf):
            cnt = np.frombuffer(f.read(1), dtype=np.uint8)[0]
            F[i] = np.frombuffer(f.read(4 * cnt), dtype=np.int32)[:3]
        return V, F


def rays_for(M, pix):
    R = M[:3, :3]; C = M[:3, 3]; Foc = 256.0
    dc = np.stack([(pix[:, 0] - 256) / Foc, -(pix[:, 1] - 256) / Foc, -np.ones(len(pix))], 1)
    dw = dc @ R.T
    dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    return C, dw


def mesh_hits(V, F, o, dirs, Vmesh=None):
    """First hit distance, point and face normal for rays from o along dirs."""
    v0 = V[F[:, 0]]; e1 = V[F[:, 1]] - v0; e2 = V[F[:, 2]] - v0
    nrm = np.cross(e1, e2); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    tbest = np.full(len(dirs), np.inf); ibest = np.full(len(dirs), -1)
    for st in range(0, len(dirs), 8):
        d = dirs[st:st + 8]
        pvec = np.cross(d[:, None, :], e2[None])
        det = (e1[None] * pvec).sum(-1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tvec = o[None, None] - v0[None]
        u = (tvec * pvec).sum(-1) * inv
        qvec = np.cross(tvec, e1[None])
        vv = (qvec * d[:, None, :]).sum(-1) * inv
        t = (qvec * e2[None]).sum(-1) * inv
        hit = ok & (u >= 0) & (u <= 1) & (vv >= 0) & (u + vv <= 1) & (t > 1e-6)
        for r in range(d.shape[0]):
            idx = np.nonzero(hit[r])[0]
            if len(idx):
                k = idx[np.argmin(t[r, idx])]
                if t[r, k] < tbest[st + r]:
                    tbest[st + r] = t[r, k]; ibest[st + r] = k
    return tbest, ibest, nrm


def ggx_dirs(n, alpha, N, rng):
    u1 = rng.random(N); u2 = rng.random(N)
    cth = np.sqrt(np.clip((1 - u1) / (1 + (alpha ** 2 - 1) * u1), 0, 1))
    sth = np.sqrt(np.clip(1 - cth ** 2, 0, 1)); phi = 2 * np.pi * u2
    h = np.stack([sth * np.cos(phi), sth * np.sin(phi), cth], 1)
    # tangent frame around n
    up = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
    t1 = np.cross(up, n); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return h[:, 0:1] * t1 + h[:, 1:2] * t2 + h[:, 2:3] * n


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env.probe_light import load_probe
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    obs = cv2.imread(os.path.join(DATA, "images", f"{VIEW:04d}.exr"), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    mask_obj = cv2.imread(os.path.join(DATA, "masks", f"{VIEW:04d}.png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
    probe = load_probe(PROBE)

    def render(use_probe, spp, seed):
        if use_probe:
            env.set_gs(probe, type("C", (), {"max_depth": 3, "support": "sigma3",
                                            "chunk_size": 8192, "fast_topk": True,
                                            "candidate_k": 0})(), float(pipeline.scene_scale), None)
        else:
            env.gs_env = None
        img = render_aggregate(scene, sensor=sensor, spp=spp, spp_per_batch=spp, seed=seed)
        return np.asarray(img)[..., :3].astype(np.float64)

    # 1) fixed mask from a high-spp teacher render with an independent seed
    T_mask = render(False, 128, SEED_MASK)
    lum = T_mask.mean(-1)
    thr = np.percentile(lum[mask_obj], 99.0)
    hm = mask_obj & (lum >= thr)
    print(f"mask: {int(hm.sum())} px, threshold {thr:.2f}, teacher mean {T_mask[hm].mean():.3f}")
    # 2) image-domain with another seed
    T_img = render(False, 32, SEED_IMG)
    P_img = render(True, 32, SEED_IMG)
    env.gs_env = None
    r_img = float(P_img[hm].mean() / max(T_img[hm].mean(), 1e-12))
    print(f"image seed {SEED_IMG}: teacher {T_img[hm].mean():.3f} probe {P_img[hm].mean():.3f} ratio {r_img:.3f}")
    # crop comparison (srgb) around the highlight bbox
    ys, xs = np.nonzero(hm)
    x0, x1 = max(0, xs.min() - 40), min(511, xs.max() + 40)
    y0, y1 = max(0, ys.min() - 40), min(511, ys.max() + 40)
    def srgb(x):
        x = np.maximum(x, 0); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    def crop(im):
        c = np.clip(srgb(im[y0:y1 + 1, x0:x1 + 1]), 0, 1)
        return cv2.resize((c[..., ::-1] * 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    comp = np.concatenate([crop(T_img), np.full((2 * (y1 - y0 + 1), 8, 3), 255, np.uint8), crop(P_img)], 1)
    cv2.imwrite(os.path.join(OUT, f"v{VIEW}_teacher_vs_probe.png"), comp)

    # 3) same-path integration at the actual SDF surface points
    # depth + normal from the pipeline's own normal/depth integrator
    dimg = mi.render(scene, sensor=sensor, integrator=pipeline.depth_integrator, spp=1)
    darr = np.asarray(dimg)
    nimg = darr[..., :3]
    dimg_c = darr[..., 3] if darr.shape[-1] >= 4 else None
    assert dimg_c is not None, f"depth channel missing, shape {darr.shape}"
    ys, xs = np.nonzero(hm)
    us = (xs + 0.5) / 512.0; vs = (ys + 0.5) / 512.0
    rays, _ = sensor.sample_ray(0.0, 0.0,
                             mi.Point2f(us.astype(np.float32), vs.astype(np.float32)),
                             mi.Point2f(np.full(len(us), 0.5, np.float32),
                                        np.full(len(us), 0.5, np.float32)))
    o = np.asarray(rays.o).reshape(-1, 3).astype(np.float64)
    dr_all = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
    depth = dimg_c[ys, xs].reshape(-1).astype(np.float64)
    ok = np.isfinite(depth) & (depth > 0)
    X = o[ok] + dr_all[ok] * depth[ok][:, None]
    dr_hit = dr_all[ok]
    # normals from the reconstructed/GT mesh (the depth integrator's normal
    # channel is NaN at the surface in this pipeline build)
    from scipy.spatial import cKDTree
    _V, _F = read_ply_mesh(MESH)
    _fn = np.cross(_V[_F[:, 1]] - _V[_F[:, 0]], _V[_F[:, 2]] - _V[_F[:, 0]])
    vn = np.zeros_like(_V)
    for c in range(3):
        np.add.at(vn, _F[:, c], _fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    _, nidx = cKDTree(_V).query(X)
    nrm = vn[nidx]
    nrm *= np.sign((nrm * (-dr_hit)).sum(1))[:, None]
    print(f"depth at mask: finite {(np.isfinite(depth)).sum()}/{len(depth)} mean {np.nanmean(np.where(np.isfinite(depth), depth, np.nan)):.4f} | nrm mean {np.round(nrm.mean(0),2)}")
    if len(X) > NMAX_PX:
        sel = np.random.default_rng(0).choice(len(X), NMAX_PX, replace=False)
        X, dr_hit, nrm = X[sel], dr_hit[sel], nrm[sel]
    w2c = env.world_transform().inverse()
    s = float(pipeline.scene_scale)
    V, F = read_ply_mesh(MESH)   # visibility proxy
    res = {}
    for seed in (11, 22):
        rng = np.random.default_rng(seed)
        Lsum_t = 0.0; Lsum_p = 0.0
        for j in range(len(X)):
            n = nrm[j]
            h = ggx_dirs(n, ROUGH ** 2, NDIR, rng)
            wi = 2 * (h * (-dr_hit[j])).sum(1, keepdims=True) * h + dr_hit[j][None]  # reflect -wo about h
            cos_o = max(float((-dr_hit[j]) @ n), 1e-6)
            cos_i = (wi * n).sum(1); keep = cos_i > 0
            wi = wi[keep]; cos_i = cos_i[keep]
            if not len(wi):
                continue
            tt, _, _ = mesh_hits(V, F, X[j], wi)
            Vv = (~np.isfinite(tt)).astype(np.float64)
            # teacher and probe on the SAME directions
            sies = mi.SurfaceInteraction3f()
            sies.p = mi.Point3f(*[np.full(len(wi), float(v), np.float32) for v in X[j]])
            sies.wi = mi.Vector3f(*[(-wi[:, k]).astype(np.float32) for k in range(3)])
            env.gs_env = None
            env.set_guiding_weight(mi.Float(np.ones(len(wi), np.float32)))
            with torch.no_grad():
                Lt = np.asarray(env.eval(sies)).reshape(-1, 3).astype(np.float64)
            # probe light in GL
            pc = w2c.transform_affine(sies.p)
            p_gl = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                             (np.asarray(pc.y) * 2 - 1) * s], 1)
            vv2 = w2c.transform_affine(-sies.wi)
            d_gl = np.stack([np.asarray(vv2.z), np.asarray(vv2.x), np.asarray(vv2.y)], 1)
            with torch.no_grad():
                Lp = probe.probe_query(torch.tensor(p_gl, dtype=torch.float64, device="cuda"),
                                       torch.tensor(d_gl, dtype=torch.float64, device="cuda")).cpu().numpy()
            if j == 0:
                print(f"dbg px0: kept {int(keep.sum())}/{len(keep)} vis {float(Vv.mean()):.2f} cos_i mean {float(cos_i.mean()):.3f} Lt mean {float(Lt.mean()):.3f} Lp mean {float(Lp.mean()):.3f}")
            w = cos_i * Vv
            Lsum_t += float((Lt.mean(-1) * w).sum())
            Lsum_p += float((Lp.mean(-1) * w).sum())
        res[str(seed)] = {"sum_teacher": Lsum_t, "sum_probe": Lsum_p,
                          "ratio": Lsum_p / max(Lsum_t, 1e-12), "n_hit": int(len(X))}
        print(f"same-path seed {seed}: teacher {Lsum_t:.2f} probe {Lsum_p:.2f} ratio {res[str(seed)]['ratio']:.3f}")
    out = {"mask_px": int(hm.sum()), "thr": float(thr),
           "teacher_mask_mean": float(T_mask[hm].mean()),
           "image": {"seed": SEED_IMG, "teacher": float(T_img[hm].mean()),
                     "probe": float(P_img[hm].mean()), "ratio": r_img},
           "same_path": res, "n_hit": int(ok.sum())}
    json.dump(out, open(os.path.join(OUT, "highlight_check.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "highlight_check.json"))


if __name__ == "__main__":
    main()
