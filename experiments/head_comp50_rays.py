"""§5.0.3 ray sets for the compositing analysis.

Regenerates the §4.65 ray populations and saves the GL-frame origins and
directions (the §4.65 npz files kept only radiance values):

  --part obs            camera background rays that cross the lamp ellipse
                        (all 180 build frames)
  --part obj --host gs  object-surface rays to a 7x7 lamp grid, GS endpoint
  --part obj --host nerf  same, NeRF endpoint

No light query is made here; the radiance for every K is computed offline by
``gs_env.nearfield_50``.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
POSITIONS = [4, 15, 26, 37]
COARSE = 4
MARGIN = 16
MAX_BOX = 160
STRIDE = 4
NG = 7


def w2gl(env, o_w, d_w):
    import mitsuba as mi
    Pw = mi.Point3f(o_w[:, 0].astype(np.float32), o_w[:, 1].astype(np.float32),
                    o_w[:, 2].astype(np.float32))
    Dw = mi.Vector3f(d_w[:, 0].astype(np.float32), d_w[:, 1].astype(np.float32),
                     d_w[:, 2].astype(np.float32))
    inv = env.world_transform().inverse()
    pc = inv.transform_affine(Pw)
    dc = inv.transform_affine(Dw)
    s = env.gs_scale
    P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                  (np.asarray(pc.y) * 2 - 1) * s], 1).astype(np.float64)
    D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)],
                 1).astype(np.float64)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    return P, D


def ellipse_frame():
    meta = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)["meta"]
    cen = np.array(meta["boundary_center"], np.float64)
    u = np.array(meta["boundary_u"], np.float64)
    u /= np.linalg.norm(u)
    a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return cen, u, f1, f2, a, b


def plane_hit(cen, u, f1, f2, a, b, o, d):
    du = d @ u
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((cen[None, :] - o) @ u) / np.where(np.abs(du) > 1e-9, du, 1e-9)
    x = o + t[:, None] * d
    dx = x - cen[None, :]
    X = (dx @ f1) / a
    Y = (dx @ f2) / b
    inside = (du > 1e-6) & (t > 0) & ((X * X + Y * Y) <= 1.0)
    return inside, t, X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["obs", "obj"], required=True)
    ap.add_argument("--host", choices=["gs", "nerf"], default="gs")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfgp = CFG[args.host]
    cfg = yaml.load(open(cfgp, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(cfgp)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    sdf = pipeline.sdf_object
    cen, u, f1, f2, a, b = ellipse_frame()
    rows = []
    info = {}
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    if args.part == "obs":
        frame_list = list(range(len(files)))
    else:
        frames = []
        for g in sorted(set(rots)):
            js = [j for j in range(len(files)) if rots[j] == g]
            js.sort(key=lambda j: files[j])
            val = {js[p] for p in POSITIONS}
            frames += [(g, j) for j in js if j in val]
        frame_list = [j for _, j in frames]
    if args.part == "obj":
        gv = np.linspace(-1, 1, NG)
        GX, GY = np.meshgrid(gv, gv, indexing="ij")
        sel = (GX * GX + GY * GY) <= 1.0
        GX, GY = GX[sel], GY[sel]
        Xg = cen[None, :] + (GX * a)[:, None] * f1[None, :] + (GY * b)[:, None] * f2[None, :]
    for j in frame_list:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx)
            rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        g = rots[j]
        if args.part == "obs":
            ys = np.arange(0, H, COARSE); xs = np.arange(0, W, COARSE)
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            pix = (yy.ravel(), xx.ravel())
            pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
            ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                       mi.Point2f(pos[:, 0], pos[:, 1]),
                                       mi.Point2f(0.5, 0.5), mi.Bool(True))
            o = np.asarray(ray.o).reshape(-1, 3).astype(np.float64)
            d = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            P, D = w2gl(env, o, d)
            ins, t, X, Y = plane_hit(cen, u, f1, f2, a, b, P, D)
            if not ins.any():
                info[str(j)] = {"group": g, "n": 0}; continue
            pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
            th = np.asarray(pi.t).reshape(-1).astype(np.float64)
            occ = np.isfinite(th) & (th > 0) & (th < t / (2.0 * env.gs_scale))
            keep = ins & ~occ
            if not keep.any():
                info[str(j)] = {"group": g, "n": 0}; continue
            cx = pix[1][keep]; cy = pix[0][keep]
            x0 = max(0, int(cx.min()) - MARGIN); x1 = min(W, int(cx.max()) + MARGIN + 1)
            y0 = max(0, int(cy.min()) - MARGIN); y1 = min(H, int(cy.max()) + MARGIN + 1)
            if (x1 - x0) > MAX_BOX or (y1 - y0) > MAX_BOX:
                x0 = max(0, int(cx.mean()) - MAX_BOX // 2); x1 = min(W, x0 + MAX_BOX)
                y0 = max(0, int(cy.mean()) - MAX_BOX // 2); y1 = min(H, y0 + MAX_BOX)
            yy2, xx2 = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
            pos2 = np.stack([((xx2.ravel() + .5) / W), ((yy2.ravel() + .5) / H)], -1).astype(np.float32)
            ray2, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                        mi.Point2f(pos2[:, 0], pos2[:, 1]),
                                        mi.Point2f(0.5, 0.5), mi.Bool(True))
            o2 = np.asarray(ray2.o).reshape(-1, 3).astype(np.float64)
            d2 = np.asarray(ray2.d).reshape(-1, 3).astype(np.float64)
            d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-12)
            P2, D2 = w2gl(env, o2, d2)
            ins2, t2, X2, Y2 = plane_hit(cen, u, f1, f2, a, b, P2, D2)
            if not ins2.any():
                info[str(j)] = {"group": g, "n": 0}; continue
            pi2 = sdf.ray_intersect_preliminary(ray2, active=mi.Bool(True))
            th2 = np.asarray(pi2.t).reshape(-1).astype(np.float64)
            occ2 = np.isfinite(th2) & (th2 > 0) & (th2 < t2 / (2.0 * env.gs_scale))
            keep2 = ins2 & ~occ2
            n = int(keep2.sum())
            if n == 0:
                info[str(j)] = {"group": g, "n": 0}; continue
            px = (yy2.ravel()[keep2], xx2.ravel()[keep2])
            ol = obs[..., :3].astype(np.float64) @ W_LUM
            rows.append(np.stack([np.full(n, j), np.full(n, g), P2[keep2, 0], P2[keep2, 1],
                                  P2[keep2, 2], D2[keep2, 0], D2[keep2, 1], D2[keep2, 2],
                                  X2[keep2], Y2[keep2], ol[px]], 1))
            info[str(j)] = {"group": g, "n": n}
        else:
            pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
            m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                           cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
            mask = m > 127
            ys, xs = np.nonzero(mask)
            selp = np.arange(len(ys))[::STRIDE]
            ys, xs = ys[selp], xs[selp]
            pos = np.stack([((xs + .5) / W), ((ys + .5) / H)], -1).astype(np.float32)
            ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                       mi.Point2f(pos[:, 0], pos[:, 1]),
                                       mi.Point2f(0.5, 0.5), mi.Bool(True))
            pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
            tt = np.asarray(pi.t).reshape(-1)
            hit = np.isfinite(tt) & (tt > 0)
            si = sdf.compute_surface_interaction(ray, pi.t)
            sp = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
            sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
            sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
            rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
            rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
            cosv = -(sn * rd).sum(1)
            good = hit & (cosv > 0.3)
            o0 = sp[good]
            if len(o0) == 0:
                info[str(j)] = {"group": g, "n": 0}; continue
            # world -> GL via the pipeline transform (same as §4.65)
            s_env = env.gs_scale
            inv = env.world_transform().inverse()
            og_mi = mi.Point3f(mi.Float(o0[:, 0].astype(np.float32)),
                               mi.Float(o0[:, 1].astype(np.float32)),
                               mi.Float(o0[:, 2].astype(np.float32)))
            pc0 = inv.transform_affine(og_mi)
            Ogl0 = np.stack([(np.asarray(pc0.z) * 2 - 1) * s_env,
                             (np.asarray(pc0.x) * 2 - 1) * s_env,
                             (np.asarray(pc0.y) * 2 - 1) * s_env], 1).astype(np.float64)
            O = np.repeat(Ogl0, len(Xg), axis=0)
            Xp = np.tile(Xg, (len(o0), 1))
            D = Xp - O
            D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
            du = D @ u
            ok = (du > 1e-6)
            gx = np.tile(GX, len(o0))[ok]
            gy = np.tile(GY, len(o0))[ok]
            O = O[ok]; D = D[ok]
            n = len(O)
            rows.append(np.stack([np.full(n, j), np.full(n, g), O[:, 0], O[:, 1], O[:, 2],
                                  D[:, 0], D[:, 1], D[:, 2], gx, gy], 1))
            info[str(j)] = {"group": g, "n": n}
        print(f"[{args.part} {args.host}] frame {j} group {g} n {info[str(j)]['n']}",
              flush=True)
    A = np.concatenate(rows, 0)
    if args.part == "obs":
        cols = ["frame", "group", "ox", "oy", "oz", "dx", "dy", "dz", "X", "Y", "obs"]
    else:
        cols = ["frame", "group", "ox", "oy", "oz", "dx", "dy", "dz", "gx", "gy"]
    name = f"rays_{args.part}_{args.host}.npz"
    np.savez_compressed(os.path.join(OUT, name), **{c: A[:, i] for i, c in enumerate(cols)})
    json.dump({"part": args.part, "host": args.host, "step": int(step),
               "frames": info, "rows": int(len(A))},
              open(os.path.join(OUT, name.replace(".npz", ".json")), "w"), indent=1)
    print("saved", name, len(A), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
