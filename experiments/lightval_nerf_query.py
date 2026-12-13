"""§4.26: query the trained NeRF emitter at the held-out positions and score it."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch, yaml
OUT = r"D:/projPaperNew/results/lightval"; CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
CFG = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/lightval/lightval_room/sdf-nerfacto/v1/config.yml"
def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED); return im[..., :3][..., ::-1].astype(np.float32)
def lum(x): return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
def main():
    import drjit as dr
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from lightval_scene import scene_dict
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"; cfg.load_step = 1999
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    print("env", type(env).__name__, "scene_scale", s, flush=True)
    W, H = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:H, 0:W]
    pos = mi.Point2f(((xx.ravel() + 0.5) / W).astype(np.float32), ((yy.ravel() + 0.5) / H).astype(np.float32))
    rays, _ = sens.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
    d = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
    sc_room = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(POS["pos0"].tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    rep = {}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(d), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[d[:, k].astype(np.float32) for k in range(3)]))
        si_hit = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si_hit.p).reshape(-1, 3); vis = np.asarray(si_hit.is_valid())
        lamp = vis & (np.abs(ph[:, 0] - LAMP_X) < 0.01) & (np.abs(ph[:, 1]) <= HY) & (np.abs(ph[:, 2] - CZ) <= HZ)
        lmap = lamp.reshape(H, W).astype(np.uint8)
        ring = ((cv2.dilate(lmap, np.ones((7, 7), np.uint8)) > 0) & (lmap == 0)).ravel()
        rest = (~lamp) & (~ring)
        # query the NeRF emitter: p in the light's local frame, wi = -propagation
        out = np.zeros((len(d), 3))
        for st in range(0, len(d), 20000):
            en = min(st + 20000, len(d))
            # same transform convention as the GS query
            inv = env.world_transform().inverse()
            pp = inv.transform_affine(mi.Point3f(*[np.full(en - st, p[c], np.float32) for c in range(3)]))
            dd = inv.transform_affine(mi.Vector3f(*[-d[st:en, c].astype(np.float32) for c in range(3)]))
            p_gl = np.stack([np.asarray(pp.z), np.asarray(pp.x), np.asarray(pp.y)], 1)
            d_gl = np.stack([np.asarray(dd.z), np.asarray(dd.x), np.asarray(dd.y)], 1)
            d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
            si = mi.SurfaceInteraction3f()
            si.p = mi.Point3f(*[(p_gl[:, c] * 2 - 1) * s for c in range(3)])
            si.wi = mi.Vector3f(*[d_gl[:, c] for c in range(3)])
            with torch.no_grad():
                v = np.asarray(dr.migrate(dr.detach(env.eval(si)), dr.AllocType.Host)).reshape(-1, 3)
            out[st:en] = v
        yp = lum(out); yg = lum(gt.reshape(-1, 3))
        e = {"lamp_in_ratio": float(yp[lamp].sum() / max(yg[lamp].sum(), 1e-9)),
             "outside_ratio": float(yp[~lamp].sum() / max(yg[~lamp].sum(), 1e-9)),
             "ring_ratio": float(yp[ring].sum() / max(yg[ring].sum(), 1e-9)),
             "rest_ratio": float(yp[rest].sum() / max(yg[rest].sum(), 1e-9))}
        rep[name] = e
        print(name, e, flush=True)
    json.dump(rep, open(os.path.join(OUT, "nerf_query.json"), "w"), indent=2)
    print("wrote", OUT)
if __name__ == "__main__":
    main()
