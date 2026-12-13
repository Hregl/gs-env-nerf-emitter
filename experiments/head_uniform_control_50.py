"""§4.50 auxiliary control: uniform-light shading of the constant-albedo object.

Same cameras, checkpoints and sampling as the material decomposition, but the
environment is a constant 1.0 map instead of the lythwood XML and the albedo
volume is fixed at 0.5.  Under a uniform environment and neutral material the
render is albedo x cosine-weighted visibility (plus indirect); any fixed
high-frequency pattern left is geometry/visibility, not the environment's
texture and not the albedo.

Read-out: correlate this pattern with the lythwood constant-albedo render and
with the SDF normal map.  High correlation with both -> geometry/visibility.
Low correlation with the lythwood pattern -> the lythwood pattern is carried
by the environment's own texture through shading.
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
DATA = "data/instant-ngp/relight_evaluate/head_in_lythwood"
OUT = r"D:/projPaperNew/results/head_material_decomp_50"
UNIFORM = OUT + "/uniform_env.exr"
CAMERAS = [0, 6, 12, 18]
SPP = 256
SPP_BATCH = 256
SEEDS = (2, 3)
NEUTRAL = 0.5
SIGMA = 8.0
N = 512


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
    cfg.pipeline.emitter_xml_path = None
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = Path(UNIFORM).resolve()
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
    pipeline, step = build(CFG[arm])
    scene = pipeline.sdf_scene
    cams = pipeline.datamanager.eval_dataset.cameras
    params = mi.traverse(scene)
    key = "diffuse-bsdf.reflectance.volume.data"
    vol0 = np.asarray(params[key], dtype=np.float32).copy()
    params[key] = mi.TensorXf(np.full(vol0.shape, NEUTRAL, np.float32)); params.update()
    rep = {"arm": arm, "step": int(step), "spp": SPP, "seeds": list(SEEDS), "cameras": {}}
    arm_dir = os.path.join(OUT, arm)
    for ci in CAMERAS:
        t0 = time.time()
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        imgs = {}; alphas = {}
        for s in SEEDS:
            imgs[s], alphas[s] = render(scene, sensor, s)
        for s in SEEDS:
            cv2.imwrite(os.path.join(arm_dir, f"cam{ci:04d}_uni_s{s}.exr"),
                        imgs[s].astype(np.float32)[..., ::-1])
        gtm = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_UNCHANGED)
        if gtm.ndim == 3:
            gtm = gtm[..., 0]
        gtm = gtm > 127
        dist_in = ndimage.distance_transform_edt(gtm)
        interior = gtm & (dist_in > 12)
        contour = gtm & (dist_in <= 8)
        # existing lythwood maps for correlations
        cst = cv2.imread(os.path.join(arm_dir, f"cam{ci:04d}_const_s2.exr"), cv2.IMREAD_UNCHANGED)
        cst = cst[..., :3][..., ::-1].astype(np.float32)
        orig = cv2.imread(os.path.join(arm_dir, f"cam{ci:04d}_orig_s0.exr"), cv2.IMREAD_UNCHANGED)
        orig = orig[..., :3][..., ::-1].astype(np.float32)
        nrm = cv2.imread(os.path.join(arm_dir, f"cam{ci:04d}_normal.exr"), cv2.IMREAD_UNCHANGED)
        nrm = nrm[..., :3][..., ::-1].astype(np.float32)
        alpha = alphas[SEEDS[0]]
        stats = {}
        for name, m in (("interior", interior), ("contour", contour)):
            mm = m & (alpha > 0.5) & (cst.mean(-1) > 0)
            lum = lambda a: a.mean(-1)
            def rel(im):
                l = lum(im); mu = float(l[mm].mean()) if mm.any() else 1.0
                return hp(l, SIGMA) / max(mu, 1e-9)
            u = [rel(imgs[s]) for s in SEEDS]
            uly = rel(cst)
            oly = rel(orig)
            nhl = np.stack([hp(nrm[..., c], SIGMA) for c in range(3)], -1).mean(-1)
            stats[name] = {
                "n_px": int(mm.sum()),
                "uni_hp_rms": rms(np.mean(u, 0), mm),
                "uni_seed_noise": float(np.sqrt(np.mean(((u[0] - u[1]) / np.sqrt(2))[mm] ** 2))),
                "uni_seed_corr": corr(u[0], u[1], mm),
                "corr_uni_lyth_const": corr(np.mean(u, 0), uly, mm),
                "corr_uni_lyth_orig": corr(np.mean(u, 0), oly, mm),
                "corr_uni_normal": corr(np.mean(u, 0), nhl, mm),
            }
        rep["cameras"][f"{ci:04d}"] = {"stats": stats, "wall_s": time.time() - t0}
        print(f"[{arm}] cam {ci} {json.dumps(stats['interior'], default=float)}", flush=True)
    json.dump(rep, open(os.path.join(OUT, f"report_uniform_{arm}.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
