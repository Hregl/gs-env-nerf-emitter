"""§4.51 zero-training surface-albedo swap in the native Mitsuba integrator.

For each arm (GS u320, NeRF step-2319) and each material (its own albedo, the
other arm's albedo), build a transferred 256^3 reflectance volume on the
arm's own geometry and render the four fixed lythwood cameras at the same
settings as §4.50 (256 spp, spp_per_batch 256, seeds 0/1, box filter).

Transfer: every voxel in the arm's near-surface band (|sdf| < 0.02) is
projected onto the other arm's zero level set with Newton steps along the
other SDF's gradient; the other arm's albedo is sampled there with the
calibrated gridvolume mapping (world -> (z*256-0.5, y*256-0.5, x*256-0.5)).
All shading, occlusion, indirect light and pixel integration are then the
native renderer's; only the reflectance grid is replaced.

Identity (own albedo through the same transfer path) is the closure control.
Correspondence statistics (residual, displacement, normal angle, coverage)
are recorded per camera, interior and contour separately.
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
CK = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
      "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"}
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/head_in_lythwood"
OUT = r"D:/projPaperNew/results/head_albedo_swap_51"
CAMERAS = [0, 6, 12, 18]
SPP = 256
SPP_BATCH = 256
SEEDS = (0, 1)
N = 256
BAND = 0.02
TOL = 5e-3
H = 0.5 / N


def eval_vol(vol, P):
    """World (x,y,z) -> trilinear sample of a (z,y,x) or (z,y,x,C) grid."""
    q = np.stack([P[:, 2] * N - 0.5, P[:, 1] * N - 0.5, P[:, 0] * N - 0.5], 1)
    if vol.ndim == 3:
        return ndimage.map_coordinates(vol, q.T, order=1, mode="nearest")
    return np.stack([ndimage.map_coordinates(vol[..., c], q.T, order=1, mode="nearest")
                     for c in range(vol.shape[-1])], -1)


def grad_sdf(sdf, P):
    g = np.zeros_like(P)
    for i in range(3):
        e = np.zeros(3, np.float32); e[i] = H
        g[:, i] = (eval_vol(sdf, P + e) - eval_vol(sdf, P - e)) / (2 * H)
    return g


def project(sdf, P, iters=4):
    p = P.copy()
    for _ in range(iters):
        d = eval_vol(sdf, p)
        g = grad_sdf(sdf, p)
        g2 = (g * g).sum(1)
        step = np.where(g2 > 1e-12, d / np.maximum(g2, 1e-12), 0.0)
        p = p - step[:, None] * g
    res = np.abs(eval_vol(sdf, p))
    disp = np.linalg.norm(p - P, axis=1)
    gn = grad_sdf(sdf, p)
    gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
    return p, res, disp, gn


def load_vols(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)["pipeline"]
    sdf = np.asarray(ck["SamplingIntegrator.sdf.data"], dtype=np.float32)[..., 0]
    alb = np.asarray(ck["diffuse-bsdf.reflectance.volume.data"], dtype=np.float32)
    return sdf, alb


def transfer(alb_src, sdf_src, sdf_dst, alb_dst):
    """Albedo of dst sampled on src geometry's near-surface band."""
    ii, jj, kk = np.nonzero(np.abs(sdf_src) < BAND)
    P = np.stack([(kk + 0.5) / N, (jj + 0.5) / N, (ii + 0.5) / N], 1).astype(np.float32)
    p, res, disp, gn = project(sdf_dst, P)
    ok = (res < TOL) & (disp < 0.05)
    vol = alb_src.copy()
    vol[ii[ok], jj[ok], kk[ok]] = eval_vol(alb_dst, p[ok])
    return vol, {"band_voxels": int(len(P)), "valid": int(ok.sum()),
                 "coverage": float(ok.mean()),
                 "residual_median": float(np.median(res)), "residual_p90": float(np.percentile(res, 90)),
                 "disp_median": float(np.median(disp)), "disp_p90": float(np.percentile(disp, 90))}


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
    other = "nerf" if arm == "gs" else "gs"
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG[arm], encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG[arm])) / "nerfstudio_models"
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(DATA).resolve()
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    sdf_shape = pipeline.sdf_object
    cams = pipeline.datamanager.eval_dataset.cameras
    params = mi.traverse(scene)
    key = "diffuse-bsdf.reflectance.volume.data"
    alb_own = np.asarray(params[key], dtype=np.float32).copy()
    sdf_own, alb_own_ck = load_vols(CK[arm])
    sdf_oth, alb_oth = load_vols(CK[other])
    print(f"[{arm}] step {step} own sdf range {sdf_own.min():.4f}/{sdf_own.max():.4f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    rep = {"arm": arm, "step": int(step), "band": BAND, "tol": TOL,
           "ident": {}, "cross": {}, "cameras": {}}
    for mat, (src_sdf, src_alb) in (("ident", (sdf_own, alb_own_ck)),
                                    ("cross", (sdf_oth, alb_oth))):
        vol, tstat = transfer(alb_own_ck, src_sdf, sdf_own, src_alb) if mat == "ident" else \
                     transfer(alb_own_ck, sdf_own, sdf_oth, alb_oth)
        rep[mat]["transfer"] = tstat
        torch.save({"vol": torch.tensor(vol), "meta": {"arm": arm, "material": mat}},
                   os.path.join(OUT, f"{arm}_{mat}_albedo.pt"))
        outdir = os.path.join(OUT, arm, mat)
        os.makedirs(outdir, exist_ok=True)
        params[key] = mi.TensorXf(vol); params.update()
        for ci in CAMERAS:
            sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
            for s in SEEDS:
                rgb, alpha = render(scene, sensor, s)
                cv2.imwrite(os.path.join(outdir, f"cam{ci:04d}_s{s}.exr"),
                            rgb.astype(np.float32)[..., ::-1])
        params[key] = mi.TensorXf(alb_own); params.update()
    # correspondence statistics on the rendered surface points
    yy, xx = np.mgrid[0:512, 0:512]
    pos = np.stack([((xx.ravel() + .5) / 512), ((yy.ravel() + .5) / 512)], -1).astype(np.float32)
    pos_s = mi.Point2f(pos[:, 0], pos[:, 1]); center = mi.Point2f(0.5, 0.5)
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s, center, mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t = np.asarray(pi.t).reshape(512, 512)
        hit = np.isfinite(t) & (t > 0)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        P = np.asarray(si.p).reshape(512, 512, 3)
        nA = np.asarray(si.n).reshape(512, 512, 3)
        gtm = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_UNCHANGED)
        if gtm.ndim == 3:
            gtm = gtm[..., 0]
        gtm = gtm > 127
        din = ndimage.distance_transform_edt(gtm)
        cam_rep = {}
        for name, m in (("interior", gtm & (din > 12)), ("contour", gtm & (din <= 8))):
            mm = m & hit
            Pc = P[mm].reshape(-1, 3); nc = nA[mm].reshape(-1, 3)
            n = len(Pc)
            if n == 0:
                cam_rep[name] = None
                continue
            pB, res, disp, gn = project(sdf_oth, Pc)
            ang = np.degrees(np.arccos(np.clip((nc * gn).sum(1), -1, 1)))
            cam_rep[name] = {"n_px": int(n),
                             "valid_frac": float(((res < TOL) & (disp < 0.05)).mean()),
                             "residual_median": float(np.median(res)),
                             "residual_p90": float(np.percentile(res, 90)),
                             "disp_median": float(np.median(disp)),
                             "disp_p90": float(np.percentile(disp, 90)),
                             "normal_deg_mean": float(ang.mean()),
                             "normal_deg_p90": float(np.percentile(ang, 90))}
        rep["cameras"][f"{ci:04d}"] = cam_rep
        print(f"[{arm}] cam {ci} {json.dumps(cam_rep['interior'], default=float)}", flush=True)
    json.dump(rep, open(os.path.join(OUT, f"report_{arm}.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
