"""§4.82 control: the GS base colour through the same 64^3 path (cell E).

Downsample the GS base colour to 64^3 (sampled at the 64^3 voxel centres),
upsample back at the GS near-surface band with the same trilinear
interpolation, restore the GS per-channel means on that band, keep the GS
albedo outside the band, and render the four lythwood cameras.  Also read
back the actual per-channel means at the commonly visible surface hit
points for A, E, C and D, since the locked means are voxel means.
"""
import argparse, json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
CK_GS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt"
CK_NERF = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/nerfstudio_models/step-000002010.ckpt"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_lythwood"
OUT = r"D:/projPaperNew/results/teapot_decomp_81"
CAMERAS = [0, 6, 12, 18]
SEEDS = (0, 1)
BAND = 0.02
TOL = 5e-3
KEY = "principled-bsdf.base_color.volume.data"
N64 = 64


def eval_vol(vol, P, n):
    q = np.stack([P[:, 2] * n - 0.5, P[:, 1] * n - 0.5, P[:, 0] * n - 0.5], 1)
    if vol.ndim == 3:
        return ndimage.map_coordinates(vol, q.T, order=1, mode="nearest")
    return np.stack([ndimage.map_coordinates(vol[..., c], q.T, order=1, mode="nearest")
                     for c in range(vol.shape[-1])], -1)


def grad_sdf(sdf, P, n):
    g = np.zeros_like(P)
    h = 0.5 / n
    for i in range(3):
        e = np.zeros(3, np.float32); e[i] = h
        g[:, i] = (eval_vol(sdf, P + e, n) - eval_vol(sdf, P - e, n)) / (2 * h)
    return g


def project(sdf, P, n, iters=4):
    p = P.copy()
    for _ in range(iters):
        d = eval_vol(sdf, p, n)
        g = grad_sdf(sdf, p, n)
        g2 = (g * g).sum(1)
        p = p - np.where(g2 > 1e-12, d / np.maximum(g2, 1e-12), 0.0)[:, None] * g
    return p, np.abs(eval_vol(sdf, p, n)), np.linalg.norm(p - P, axis=1)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)["pipeline"]
    sdf = np.asarray(ck["SamplingIntegrator.sdf.data"], dtype=np.float32)[..., 0]
    alb = np.asarray(ck[KEY], dtype=np.float32)
    return sdf, alb


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=256)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sdf_g, alb_g = load(CK_GS)
    sdf_n, alb_n = load(CK_NERF)
    ng, nn = sdf_g.shape[0], sdf_n.shape[0]
    ii, jj, kk = np.nonzero(np.abs(sdf_g) < BAND)
    P = np.stack([(kk + 0.5) / ng, (jj + 0.5) / ng, (ii + 0.5) / ng], 1).astype(np.float32)
    pn, res, disp = project(sdf_n, P, nn)
    ok = (res < TOL) & (disp < 0.05)
    g_pts = eval_vol(alb_g, P[ok], ng)
    n_pts = eval_vol(alb_n, pn[ok], nn)
    mean_g = g_pts.mean(0); mean_n = n_pts.mean(0)
    # cell E: GS albedo through a 64^3 grid
    ax = (np.arange(N64) + 0.5) / N64
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    P64 = np.stack([Z.ravel(), Y.ravel(), X.ravel()], 1).astype(np.float32)
    g64 = eval_vol(alb_g, P64, ng).reshape(N64, N64, N64, 3).astype(np.float32)
    e_pts = eval_vol(g64, P[ok], N64)
    m_e = e_pts.mean(0)
    gain_e = (mean_g / m_e).astype(np.float32)
    E = alb_g.copy()
    E[ii[ok], jj[ok], kk[ok]] = (e_pts * gain_e).astype(np.float32)
    cross = alb_g.copy()
    cross[ii[ok], jj[ok], kk[ok]] = n_pts.astype(np.float32)
    C = (cross * (mean_g / mean_n).astype(np.float32)).astype(np.float32)
    D = cross
    print("mean_gs", np.round(mean_g, 4), "mean64", np.round(m_e, 4),
          "gain_e", np.round(gain_e, 4), flush=True)
    # scene
    from nerfstudio.utils.eval_utils import eval_setup as _es  # noqa
    cfg = yaml.load(open(CFG_GS, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG_GS)) / "nerfstudio_models"
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(REPO) / DATA
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = _es(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    sdf_obj = pipeline.sdf_object
    cams = pipeline.datamanager.eval_dataset.cameras
    params = mi.traverse(scene)
    alb_own = np.asarray(params[KEY], dtype=np.float32).copy()
    rep = {"step": int(step), "spp": args.spp, "mean_gs": mean_g.tolist(),
           "mean64": m_e.tolist(), "gain_e": gain_e.tolist(),
           "valid": int(ok.sum()), "band": int(len(P)), "E": {}, "hit_means": {}}
    # hit-point readback for A, E, C, D
    grids = {"A": alb_own, "E": E, "C": C, "D": D}
    yy, xx = np.mgrid[0:512, 0:512]
    pos = np.stack([((xx.ravel() + .5) / 512), ((yy.ravel() + .5) / 512)], -1).astype(np.float32)
    pos_s = mi.Point2f(pos[:, 0], pos[:, 1]); center = mi.Point2f(0.5, 0.5)
    hits_by_cam = {}
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos_s, center, mi.Bool(True))
        pi = sdf_obj.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t = np.asarray(pi.t).reshape(512, 512)
        hit = np.isfinite(t) & (t > 0)
        si = sdf_obj.compute_surface_interaction(ray, pi.t)
        Ph = np.asarray(si.p).reshape(512, 512, 3)[hit].astype(np.float64)
        m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        Ph = Ph[m[hit]]
        hits_by_cam[ci] = Ph
        row = {}
        for k, g in grids.items():
            v = eval_vol(g, Ph, ng)
            row[k] = v.mean(0).tolist()
        rep["hit_means"][f"{ci:04d}"] = row
        print(ci, {k: np.round(v, 4).tolist() for k, v in row.items()}, flush=True)
    # render E only
    params[KEY] = mi.TensorXf(E); params.update()
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        exr = cv2.imread(os.path.join(REPO, DATA, "images", f"{ci:04d}.exr"),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        scores = []
        for s in SEEDS:
            img = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=128,
                                   power_of_two=False, seed=s, params=pipeline.params)
            prgb = np.asarray(img, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != m.shape[:2]:
                prgb = cv2.resize(prgb, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
            d = srgb(prgb)[m] - srgb(exr)[m]
            scores.append(float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))))
        rep["E"][f"{ci:04d}"] = {"psnr": scores, "mean": float(np.mean(scores))}
        print("E", ci, [round(x, 3) for x in scores], flush=True)
    params[KEY] = mi.TensorXf(alb_own); params.update()
    json.dump(rep, open(os.path.join(OUT, "cellE82.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
