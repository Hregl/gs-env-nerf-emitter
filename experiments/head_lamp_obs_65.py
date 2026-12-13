"""§4.65 step 1a: camera observations of the lamp face on the 180 build frames.

For every training frame, cast camera rays in the lamp footprint, keep those
that cross the locked lamp-face ellipse and are not occluded by the SDF, and
record (frame, group, in-plane X/a, Y/b, cos theta_v, phi_v, observed linear
luminance, GS radiance along the same ray under the §4.49 bounded entry).

The residual w = ln(obs / GS) is the lamp's radiance error as a function of
(lamp-face position, view direction).  No candidate parameter is estimated
here; this is the training-observation side of §4.65.
"""
import importlib, json, os, sys, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_lamp_learn_65"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
COARSE = 4
MARGIN = 16
MAX_BOX = 160


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    t0 = time.time()
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa: F401  §4.49 boundary patch
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager
    rot = pipeline.rotater; sdf = pipeline.sdf_object
    meta = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)["meta"]
    cen = np.array(meta["boundary_center"], np.float64)
    u = np.array(meta["boundary_u"], np.float64); u /= np.linalg.norm(u)
    a_, b_, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    print(f"[obs65] step {step} frames {len(dm.cached_train)} a={a_:.5f} b={b_:.5f}", flush=True)

    def w2gl(o_w, d_w):
        # emitter frame: canonical p = T^-1 p_world; GL = (2p-1)*s with the
        # (z,x,y) permutation (the same mapping the vMF emitter eval uses)
        Pw = mi.Point3f(o_w[:, 0].astype(np.float32), o_w[:, 1].astype(np.float32), o_w[:, 2].astype(np.float32))
        Dw = mi.Vector3f(d_w[:, 0].astype(np.float32), d_w[:, 1].astype(np.float32), d_w[:, 2].astype(np.float32))
        inv = env.world_transform().inverse()
        pc = inv.transform_affine(Pw); dc = inv.transform_affine(Dw)
        s = env.gs_scale
        P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                      (np.asarray(pc.y) * 2 - 1) * s], 1).astype(np.float64)
        D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1).astype(np.float64)
        return P, D

    def plane_hit(o, d):
        du = d @ u
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((cen[None, :] - o) @ u) / du
        x = o + t[:, None] * d
        dx = x - cen[None, :]
        X = (dx @ f1) / a_; Y = (dx @ f2) / b_
        inside = (du > 1e-6) & (t > 0) & ((X * X + Y * Y) <= 1.0)
        return inside, t, X, Y, du

    rows = []
    frame_info = {}
    n_frames = len(dm.cached_train)
    for j in range(n_frames):
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        obs_lum = obs[..., :3].astype(np.float64) @ W_LUM
        # coarse pass
        ys = np.arange(0, H, COARSE); xs = np.arange(0, W, COARSE)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        o = np.asarray(ray.o).reshape(-1, 3).astype(np.float64)
        d = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        Pgl, Dgl = w2gl(o, d)
        ins, t, X, Y, du = plane_hit(Pgl, Dgl)
        if not ins.any():
            frame_info[j] = {"group": float(rot.unique_rotations[int(rot.map_rotation_ids(j))]),
                             "n_lamp": 0}
            continue
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        th = np.asarray(pi.t).reshape(-1).astype(np.float64)
        # GL distances are scaled by 2 * gs_scale; compare in world units
        occ = np.isfinite(th) & (th > 0) & (th < t / (2.0 * env.gs_scale))
        keep = ins & ~occ
        if not keep.any():
            frame_info[j] = {"group": float(rot.unique_rotations[int(rot.map_rotation_ids(j))]),
                             "n_lamp": 0}
            continue
        # dense window
        cx = xx.ravel()[keep]; cy = yy.ravel()[keep]
        x0 = max(0, int(cx.min()) - MARGIN); x1 = min(W, int(cx.max()) + MARGIN + 1)
        y0 = max(0, int(cy.min()) - MARGIN); y1 = min(H, int(cy.max()) + MARGIN + 1)
        if (x1 - x0) > MAX_BOX or (y1 - y0) > MAX_BOX:
            x0 = max(0, int(cx.mean()) - MAX_BOX // 2); x1 = min(W, x0 + MAX_BOX)
            y0 = max(0, int(cy.mean()) - MAX_BOX // 2); y1 = min(H, y0 + MAX_BOX)
        yy2, xx2 = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
        pos2 = np.stack([((xx2.ravel() + .5) / W), ((yy2.ravel() + .5) / H)], -1).astype(np.float32)
        ray2, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos2[:, 0], pos2[:, 1]),
                                    mi.Point2f(0.5, 0.5), mi.Bool(True))
        o2 = np.asarray(ray2.o).reshape(-1, 3).astype(np.float64)
        d2 = np.asarray(ray2.d).reshape(-1, 3).astype(np.float64)
        d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-12)
        P2, D2 = w2gl(o2, d2)
        ins2, t2, X2, Y2, du2 = plane_hit(P2, D2)
        if not ins2.any():
            frame_info[j] = {"group": float(rot.unique_rotations[int(rot.map_rotation_ids(j))]),
                             "n_lamp": 0}
            continue
        pi2 = sdf.ray_intersect_preliminary(ray2, active=mi.Bool(True))
        th2 = np.asarray(pi2.t).reshape(-1).astype(np.float64)
        occ2 = np.isfinite(th2) & (th2 > 0) & (th2 < t2 / (2.0 * env.gs_scale))
        keep2 = ins2 & ~occ2
        n = int(keep2.sum())
        if n == 0:
            frame_info[j] = {"group": float(rot.unique_rotations[int(rot.map_rotation_ids(j))]),
                             "n_lamp": 0}
            continue
        pix = (yy2.ravel()[keep2], xx2.ravel()[keep2])
        ol = obs_lum[pix]
        # GS radiance along the same camera rays
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(o2[keep2, 0].astype(np.float32), o2[keep2, 1].astype(np.float32), o2[keep2, 2].astype(np.float32))
        si.wi = mi.Vector3f((-d2[keep2, 0]).astype(np.float32), (-d2[keep2, 1]).astype(np.float32), (-d2[keep2, 2]).astype(np.float32))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
        rad = np.asarray(env.eval(si), dtype=np.float64).reshape(n, 3)
        gl = rad @ W_LUM
        # view direction in the lamp frame, v = -d (from lamp to camera)
        v = -D2[keep2]
        ct = np.clip(v @ (-u), -1, 1)
        ph = np.arctan2(v @ f2, v @ f1)
        g = float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
        rows.append(np.stack([np.full(n, j), np.full(n, g), X2[keep2], Y2[keep2], ct, ph, ol, gl], 1))
        frame_info[j] = {"group": g, "n_lamp": n,
                         "obs_mean": float(ol.mean()), "gs_mean": float(gl.mean())}
        if j % 20 == 0:
            print(f"frame {j} group {g} lamp px {n} obs {ol.mean():.3f} gs {gl.mean():.3f}", flush=True)
    if rows:
        A = np.concatenate(rows, 0)
        np.savez_compressed(os.path.join(OUT, "camera_obs.npz"),
                            frame=A[:, 0].astype(np.int32), group=A[:, 1],
                            X=A[:, 2], Y=A[:, 3], cos_theta=A[:, 4], phi=A[:, 5],
                            obs=A[:, 6], gs=A[:, 7])
        print("saved camera_obs.npz rows", len(A), flush=True)
    else:
        print("NO lamp-face observations", flush=True)
    rep = {"step": int(step), "n_frames": n_frames, "coarse": COARSE, "margin": MARGIN,
           "a": a_, "b": b_, "phi": phi, "frames": frame_info, "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(OUT, "camera_obs.json"), "w"), indent=2)
    print("wall %.1f s" % rep["wall_s"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
