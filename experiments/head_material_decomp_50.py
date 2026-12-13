"""§4.50 zero-training material / geometry decomposition at the Head endpoint.

For each complete Head checkpoint (GS u320, NeRF step-2319), under one fixed
environment XML and one fixed set of cameras, output at identical sampling
settings:

  * the original-material render (two seeds, 0/1),
  * the hit-point albedo map (trained reflectance volume, trilinear),
  * the hit-point SDF normal map,
  * the constant-albedo render (reflectance volume replaced by 0.5, two
    independent seeds, 2/3).

Pre-registered choices (written before running):
  * environment: scenes/emitters/lythwood/scene.xml;
  * cameras: relight_evaluate/head_in_lythwood frames 0000, 0006, 0012, 0018
    (the conditions of the measured relight gap; not the sealed novel set);
  * sampling: 256 spp, spp_per_batch 256, box filter, identical for both arms;
  * neutral albedo: 0.5 in all channels for both arms;
  * masks: GT foreground mask (relight data) with interior = distance > 12 px
    from the silhouette boundary and contour = 0 < distance <= 8 px;
  * patch energy: RMS of the relative luminance high-pass, hp(lum)/mean(lum),
    at Gaussian sigma 4 and 8 px; seed noise = RMS of (seed_a - seed_b)/sqrt(2)
    over the same measure; fixed-pattern association = Pearson r of the
    seed-mean relative high-pass maps.

The original and constant renders use disjoint seed pairs, so any correlation
between their patterns is fixed structure, not shared sampler noise.  Each arm
runs in its own process (the datamanager mutates a shared class list).
"""
import argparse, json, os, time
import cv2
import numpy as np
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/head_in_lythwood"
OUT = r"D:/projPaperNew/results/head_material_decomp_50"
CAMERAS = [0, 6, 12, 18]
SPP = 256
SPP_BATCH = 256
SEEDS_ORIG = (0, 1)
SEEDS_CONST = (2, 3)
NEUTRAL = 0.5
SIGMAS = (4.0, 8.0)
N = 512


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def hp(a, sigma):
    return a - ndimage.gaussian_filter(a, sigma, mode="nearest")


def rms(a, m):
    return float(np.sqrt(np.mean(a[m] ** 2))) if m.any() else None


def corr(a, b, m):
    if not m.any():
        return None
    x = a[m] - a[m].mean(); y = b[m] - b[m].mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else None


def build(cfg_path):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(cfg_path, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(cfg_path)) / "nerfstudio_models"
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(DATA).resolve()
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    return pipeline, step


def render(scene, sensor, seed):
    from nerfstudio.utils.mi_util import render_aggregate
    img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP_BATCH,
                           power_of_two=False, seed=seed)
    arr = np.asarray(img, dtype=np.float32)
    return arr[..., :3], arr[..., 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["gs", "nerf"], required=True)
    args = ap.parse_args()
    arm = args.arm
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    pipeline, step = build(CFG[arm])
    scene = pipeline.sdf_scene
    sdf_shape = pipeline.sdf_object
    cams = pipeline.datamanager.eval_dataset.cameras
    params = mi.traverse(scene)
    key = "diffuse-bsdf.reflectance.volume.data"
    vol0 = np.asarray(params[key], dtype=np.float32).copy()
    # The scene's own texture lookup (gridvolume) evaluated at the hit points;
    # a manual trilinear lookup on the array is axis/domain sensitive and was
    # checked to be wrong (it returns the uncoloured 0.45 background).
    tex = mi.load_dict({"type": "volume",
                        "volume": {"type": "gridvolume", "data": mi.TensorXf(vol0)}})
    albedo_bsdf = mi.load_dict({"type": "diffuse", "reflectance": tex})
    print(f"[{arm}] step {step} volume {vol0.shape}", flush=True)
    arm_dir = os.path.join(OUT, arm)
    os.makedirs(arm_dir, exist_ok=True)
    arm_rep = {"step": int(step), "cameras": {}}
    yy, xx = np.mgrid[0:N, 0:N]
    pos = np.stack([((xx.ravel() + 0.5) / N), ((yy.ravel() + 0.5) / N)], -1).astype(np.float32)
    pos_s = mi.Point2f(pos[:, 0], pos[:, 1])
    center = mi.Point2f(0.5, 0.5)
    for ci in CAMERAS:
        t0 = time.time()
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        rgb = {}; alpha = {}
        for s in SEEDS_ORIG:
            rgb[s], alpha[s] = render(scene, sensor, s)
        # hit point albedo and SDF normal from the SDF shape
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s, center, mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t = np.asarray(pi.t).reshape(N, N)
        hit = np.isfinite(t) & (t > 0)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        p = np.asarray(si.p).reshape(N, N, 3)
        nrm = np.asarray(si.n).reshape(N, N, 3)
        alb = np.asarray(albedo_bsdf.eval_diffuse_reflectance(si)).reshape(N, N, 3)
        alb[~hit] = 0.0
        nrm[~hit] = 0.0
        # constant-albedo render, independent seeds
        params[key] = mi.TensorXf(np.full(vol0.shape, NEUTRAL, np.float32)); params.update()
        crgb = {}; calpha = {}
        for s in SEEDS_CONST:
            crgb[s], calpha[s] = render(scene, sensor, s)
        params[key] = mi.TensorXf(vol0); params.update()
        # GT foreground mask and its distance bands
        gtm = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_UNCHANGED)
        if gtm.ndim == 3:
            gtm = gtm[..., 0]
        gtm = gtm > 127
        dist_in = ndimage.distance_transform_edt(gtm)
        interior = gtm & (dist_in > 12)
        contour = gtm & (dist_in <= 8)
        for s in SEEDS_ORIG:
            cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_orig_s{s}.exr"),
                        rgb[s].astype(np.float32)[..., ::-1])
        for s in SEEDS_CONST:
            cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_const_s{s}.exr"),
                        crgb[s].astype(np.float32)[..., ::-1])
        cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_albedo.exr"),
                    alb.astype(np.float32)[..., ::-1])
        cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_normal.exr"),
                    nrm.astype(np.float32)[..., ::-1])
        cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_alpha.png"),
                    (alpha[SEEDS_ORIG[0]] * 255).clip(0, 255).astype(np.uint8))
        cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_albedo.png"),
                    cv2.cvtColor((srgb(alb) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_normal.png"),
                    cv2.cvtColor(((nrm * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8),
                                 cv2.COLOR_RGB2BGR))
        # statistics on relative high-pass maps
        stats = {}
        for name, m in (("interior", interior), ("contour", contour)):
            mm = m & hit & (alpha[SEEDS_ORIG[0]] > 0.5) & (calpha[SEEDS_CONST[0]] > 0.5)
            lum = lambda a: a.mean(-1)
            row = {"n_px": int(mm.sum()),
                   "albedo_mean": [float(x) for x in alb[mm].mean(0)],
                   "albedo_rel_std": [float(x) for x in (alb[mm].std(0) / np.maximum(alb[mm].mean(0), 1e-9))]}
            for sg in SIGMAS:
                # relative high-pass per image, using that image's mask mean
                def rel(im):
                    l = lum(im)
                    mu = float(l[mm].mean()) if mm.any() else 1.0
                    return hp(l, sg) / max(mu, 1e-9)
                ro = [rel(rgb[s]) for s in SEEDS_ORIG]
                rc = [rel(crgb[s]) for s in SEEDS_CONST]
                al = hp(lum(alb), sg)
                nhl = np.stack([hp(nrm[..., c], sg) for c in range(3)], -1).mean(-1)
                key_s = f"s{sg:g}"
                row[key_s] = {
                    "orig_hp_rms": rms(np.mean(ro, 0), mm),
                    "const_hp_rms": rms(np.mean(rc, 0), mm),
                    "const_ratio": (None if rms(np.mean(ro, 0), mm) in (None, 0) else
                                    float(rms(np.mean(rc, 0), mm) / rms(np.mean(ro, 0), mm))),
                    "orig_seed_noise": float(np.sqrt(np.mean(((ro[0] - ro[1]) / np.sqrt(2))[mm] ** 2))),
                    "orig_seed_corr": corr(ro[0], ro[1], mm),
                    "const_seed_noise": float(np.sqrt(np.mean(((rc[0] - rc[1]) / np.sqrt(2))[mm] ** 2))),
                    "const_seed_corr": corr(rc[0], rc[1], mm),
                    "corr_orig_albedo": corr(np.mean(ro, 0), al, mm),
                    "corr_const_albedo": corr(np.mean(rc, 0), al, mm),
                    "corr_orig_const": corr(np.mean(ro, 0), np.mean(rc, 0), mm),
                    "corr_orig_normal": corr(np.mean(ro, 0), nhl, mm),
                    "corr_const_normal": corr(np.mean(rc, 0), nhl, mm),
                }
            stats[name] = row
        arm_rep["cameras"][f"{ci:04d}"] = {"stats": stats, "wall_s": time.time() - t0}
        print(f"[{arm}] cam {ci} {json.dumps(stats['interior'], default=float)}", flush=True)
    json.dump({"arm": arm, **arm_rep}, open(os.path.join(OUT, f"report_{arm}.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
