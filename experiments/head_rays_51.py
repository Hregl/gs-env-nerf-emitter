"""§5.1 ray sets: continuous sampling around the lamp footprint.

 --part cam             camera rays whose positive plane intersection has
                        r < 1.6 (background, unoccluded), all 180 frames,
                        pixels inside a per-frame ROI.
 --part obj --host gs   object-surface rays from the GS endpoint to equal-area
 --part obj --host nerf random points on the lamp plane inside r < 2.0
                        (26 directions per surface point, stride 8).

Saves GL-frame origins/directions, the normalized radius r, and (camera) the
observed linear luminance.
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
OUT = r"D:/projPaperNew/results/head_support_51"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
POSITIONS = [4, 15, 26, 37]
STRIDE = 2
ROI_R = 1.6
OBJ_STRIDE = 8
NDIR = 26
OBJ_RMAX = 2.0


def ellipse(light_meta):
    cen = np.array(light_meta["boundary_center"], np.float64)
    u = np.array(light_meta["boundary_u"], np.float64)
    u /= np.linalg.norm(u)
    a, b, phi = float(light_meta["a"]), float(light_meta["b"]), float(light_meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return {"cen": cen, "u": u, "f1": f1, "f2": f2, "a": a, "b": b}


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


def radius(P, D, ell):
    du = D @ ell["u"]
    t = ((ell["cen"][None] - P) @ ell["u"]) / np.where(np.abs(du) > 1e-9, du, 1e-9)
    x = P + t[:, None] * D
    dx = x - ell["cen"][None]
    X = (dx @ ell["f1"]) / ell["a"]
    Y = (dx @ ell["f2"]) / ell["b"]
    pos = (du > 1e-6) & (t > 0)
    return np.where(pos, np.hypot(X, Y), np.inf), pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cam", "obj"], required=True)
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
    scene = pipeline.sdf_scene; env = scene.environment()
    dm = pipeline.datamanager; rot = pipeline.rotater; sdf = pipeline.sdf_object
    light_meta = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)["meta"]
    ell = ellipse(light_meta)
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    if args.part == "obj":
        frames = []
        for g in sorted(set(rots)):
            js = [j for j in range(len(files)) if rots[j] == g]
            js.sort(key=lambda j: files[j])
            val = {js[p] for p in POSITIONS}
            frames += [(g, j) for j in js if j in val]
        frame_list = [j for _, j in frames]
    else:
        frame_list = list(range(len(files)))
    rows = []
    info = {}
    rng = np.random.default_rng(0)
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
        if args.part == "cam":
            # coarse pass to find the ROI, then a dense window (all pixels)
            ys = np.arange(0, H, 4); xs = np.arange(0, W, 4)
            yy, xx = np.meshgrid(ys, xs, indexing="ij")
            pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
            ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                       mi.Point2f(pos[:, 0], pos[:, 1]),
                                       mi.Point2f(0.5, 0.5), mi.Bool(True))
            o = np.asarray(ray.o).reshape(-1, 3).astype(np.float64)
            d = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            P, D = w2gl(env, o, d)
            rr, posi = radius(P, D, ell)
            ck = posi & (rr < ROI_R)
            if not ck.any():
                info[str(j)] = {"group": g, "n": 0}; continue
            cx = xx.ravel()[ck]; cy = yy.ravel()[ck]
            x0 = max(0, int(cx.min()) - 24); x1 = min(W, int(cx.max()) + 25)
            y0 = max(0, int(cy.min()) - 24); y1 = min(H, int(cy.max()) + 25)
            yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
            pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
            ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                       mi.Point2f(pos[:, 0], pos[:, 1]),
                                       mi.Point2f(0.5, 0.5), mi.Bool(True))
            o = np.asarray(ray.o).reshape(-1, 3).astype(np.float64)
            d = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            P, D = w2gl(env, o, d)
            rr, posi = radius(P, D, ell)
            keep = posi & (rr < ROI_R)
            if not keep.any():
                info[str(j)] = {"group": g, "n": 0}; continue
            pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
            th = np.asarray(pi.t).reshape(-1).astype(np.float64)
            tt = ((ell["cen"][None] - P) @ ell["u"]) / np.where(np.abs(D @ ell["u"]) > 1e-9, D @ ell["u"], 1e-9)
            occ = np.isfinite(th) & (th > 0) & (th < tt / (2.0 * env.gs_scale))
            keep = keep & ~occ
            n = int(keep.sum())
            if n == 0:
                info[str(j)] = {"group": g, "n": 0}; continue
            ol = obs[..., :3].astype(np.float64) @ W_LUM
            pix = (yy.ravel()[keep], xx.ravel()[keep])
            rows.append(np.stack([np.full(n, j), np.full(n, g),
                                  P[keep, 0], P[keep, 1], P[keep, 2],
                                  D[keep, 0], D[keep, 1], D[keep, 2],
                                  rr[keep], ol[pix]], 1))
            info[str(j)] = {"group": g, "n": n}
        else:
            pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
            m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                           cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
            ys, xs = np.nonzero(m > 127)
            selp = np.arange(len(ys))[::OBJ_STRIDE]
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
            good = hit & (-(sn * rd).sum(1) > 0.3)
            sp = sp[good]
            if len(sp) == 0:
                info[str(j)] = {"group": g, "n": 0}; continue
            Ogl, _ = w2gl(env, sp, np.zeros_like(sp))
            # equal-area disk samples in the lamp plane, radius < OBJ_RMAX
            u1 = rng.random(NDIR); u2 = rng.random(NDIR)
            rad = OBJ_RMAX * np.sqrt(u1)
            ang = 2 * np.pi * u2
            Xn = rad * np.cos(ang); Yn = rad * np.sin(ang)
            Xp = ell["cen"][None] + (Xn * ell["a"])[:, None] * ell["f1"][None] + \
                 (Yn * ell["b"])[:, None] * ell["f2"][None]
            O = np.repeat(Ogl, NDIR, axis=0)
            Xt = np.tile(Xp, (len(sp), 1))
            D = Xt - O
            D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
            rr = np.tile(np.hypot(Xn, Yn), len(sp))
            rows.append(np.stack([np.full(len(O), j), np.full(len(O), g),
                                  O[:, 0], O[:, 1], O[:, 2],
                                  D[:, 0], D[:, 1], D[:, 2], rr], 1))
            info[str(j)] = {"group": g, "n": int(len(O))}
        print(f"[rays51 {args.part} {args.host}] frame {j} n {info[str(j)]['n']}", flush=True)
    A = np.concatenate(rows, 0)
    cols = (["frame", "group", "ox", "oy", "oz", "dx", "dy", "dz", "r", "obs"]
            if args.part == "cam" else
            ["frame", "group", "ox", "oy", "oz", "dx", "dy", "dz", "r"])
    name = f"rays_{args.part}_{args.host}.npz"
    np.savez_compressed(os.path.join(OUT, name), **{c: A[:, i] for i, c in enumerate(cols)})
    json.dump({"part": args.part, "host": args.host, "step": int(step),
               "frames": info, "rows": int(len(A))},
              open(os.path.join(OUT, name.replace(".npz", ".json")), "w"), indent=1)
    print("saved", name, len(A), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
