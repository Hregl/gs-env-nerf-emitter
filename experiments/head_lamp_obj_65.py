"""§4.65 step 1b: object-side lamp queries (coverage + NeRF diagnostic).

For both frozen Head objects, on the 16 internal frames, take reliable
foreground surface points and the directions to a 7x7 grid of lamp-plane
points inside the locked ellipse.  For each query (o, d) record the lamp-local
in-plane position, the view direction (cos theta_v, phi_v against the lamp
normal), and the GS and NeRF radiance along the same ray.  Used only for the
coverage fraction and the NeRF diagnostic map; no candidate parameter is
estimated.
"""
import argparse, json, os, sys, time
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
NERF_ARM_CKPT = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
OUT = r"D:/projPaperNew/results/head_lamp_learn_65"
POSITIONS = [4, 15, 26, 37]
STRIDE = 4
NG = 7
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=["gs", "nerf"], required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    t0 = time.time()
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa: F401  §4.49 boundary patch
    cfg = yaml.load(open(CFG[args.host], encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG[args.host])) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager
    rot = pipeline.rotater; sdf = pipeline.sdf_object
    if args.host == "gs":
        ck = torch.load(NERF_ARM_CKPT, map_location="cpu", weights_only=False)["pipeline"]
        sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
        pipeline.model.load_state_dict(sd, strict=True)
        p = pipeline.params
        for k in ("vmf.position", "vmf.std", "vmf.weight"):
            if k in ck and k in p:
                cur = p[k]; t = ck[k].float()
                try:
                    p[k] = mi.TensorXf(t.numpy()) if isinstance(cur, mi.TensorXf) else mi.Float(t.numpy())
                except Exception:
                    pass
        p.update()
    meta = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)["meta"]
    cen = np.array(meta["boundary_center"], np.float64)
    u = np.array(meta["boundary_u"], np.float64); u /= np.linalg.norm(u)
    a_, b_, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    # lamp grid (normalised in-plane coordinates)
    gv = np.linspace(-1, 1, NG)
    GX, GY = np.meshgrid(gv, gv, indexing="ij")
    sel = (GX * GX + GY * GY) <= 1.0
    GX = GX[sel]; GY = GY[sel]
    Xg = cen[None, :] + (GX * a_)[:, None] * f1[None, :] + (GY * b_)[:, None] * f2[None, :]
    print(f"[obj65 {args.host}] step {step} grid {len(GX)}", flush=True)
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        frames += [(g, j) for j in js if j in val]
    rows = []
    frame_rep = {}
    for g, j in frames:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        ys, xs = np.nonzero(mask)
        selp = np.arange(len(ys))[::STRIDE]
        ys, xs = ys[selp], xs[selp]
        pos = np.stack([((xs + .5) / W), ((ys + .5) / H)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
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
            continue
        s_env = env.gs_scale
        inv = env.world_transform().inverse()
        og_mi = mi.Point3f(mi.Float(o0[:, 0].astype(np.float32)),
                           mi.Float(o0[:, 1].astype(np.float32)),
                           mi.Float(o0[:, 2].astype(np.float32)))
        pc0 = inv.transform_affine(og_mi)
        Ogl0 = np.stack([(np.asarray(pc0.z) * 2 - 1) * s_env,
                         (np.asarray(pc0.x) * 2 - 1) * s_env,
                         (np.asarray(pc0.y) * 2 - 1) * s_env], 1).astype(np.float64)
        # world coordinates of the locked GL grid
        gcx = (Xg[:, 1] / s_env + 1) / 2; gcy = (Xg[:, 2] / s_env + 1) / 2; gcz = (Xg[:, 0] / s_env + 1) / 2
        g_mi = mi.Point3f(mi.Float(gcx.astype(np.float32)), mi.Float(gcy.astype(np.float32)),
                          mi.Float(gcz.astype(np.float32)))
        gw = env.world_transform().transform_affine(g_mi)
        Xw = np.stack([np.asarray(gw.x), np.asarray(gw.y), np.asarray(gw.z)], 1).astype(np.float64)
        ng = len(Xg)
        O = np.repeat(o0, ng, axis=0)
        Tw = np.tile(Xw, (len(o0), 1))
        D = Tw - O
        Dn = np.linalg.norm(D, axis=1)
        D /= np.maximum(Dn[:, None], 1e-12)
        OglP = np.repeat(Ogl0, ng, axis=0)
        XglP = np.tile(Xg, (len(o0), 1))
        Dgl = XglP - OglP
        Dgl /= np.maximum(np.linalg.norm(Dgl, axis=1, keepdims=True), 1e-12)
        du = Dgl @ u
        ok = np.isfinite(Dn) & (du > 1e-6)
        O = O[ok]; D = D[ok]; Dgl = Dgl[ok]; du = du[ok]
        gx = np.tile(GX, len(o0))[ok]; gy = np.tile(GY, len(o0))[ok]
        n = len(O)
        siq = mi.SurfaceInteraction3f()
        siq.p = mi.Point3f(O[:, 0].astype(np.float32), O[:, 1].astype(np.float32), O[:, 2].astype(np.float32))
        siq.wi = mi.Vector3f((-D[:, 0]).astype(np.float32), (-D[:, 1]).astype(np.float32), (-D[:, 2]).astype(np.float32))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
        gs = np.asarray(env.eval(siq), dtype=np.float64).reshape(n, 3) @ W_LUM
        nr = np.asarray(NeRFEmitter.eval(env, siq, True), dtype=np.float64).reshape(n, 3) @ W_LUM
        ct = np.clip(Dgl @ u, -1, 1)
        ph = np.arctan2((-Dgl) @ f2, (-Dgl) @ f1)
        rows.append(np.stack([np.full(n, j), np.full(n, g), gx, gy, ct, ph, gs, nr], 1))
        frame_rep[f"{pth.stem}"] = {"group": g, "n_q": n}
        print(pth.stem, "group", g, "points", len(o0), "queries", n,
              "gs %.4f nerf %.4f" % (float(gs.mean()), float(nr.mean())), flush=True)
    if rows:
        A = np.concatenate(rows, 0)
        np.savez_compressed(os.path.join(OUT, f"object_{args.host}.npz"),
                            frame=A[:, 0].astype(np.int32), group=A[:, 1], gx=A[:, 2], gy=A[:, 3],
                            cos_theta=A[:, 4], phi=A[:, 5], gs=A[:, 6], nerf=A[:, 7])
        print("saved", f"object_{args.host}.npz", "rows", len(A), flush=True)
    json.dump({"host": args.host, "step": int(step), "frames": frame_rep,
               "wall_s": time.time() - t0},
              open(os.path.join(OUT, f"object_{args.host}.json"), "w"), indent=2)
    print("wall %.1f s" % (time.time() - t0), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
