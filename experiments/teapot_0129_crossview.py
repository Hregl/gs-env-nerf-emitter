"""§4.5 follow-up: does the 0129 over-bright shoulder recur on other views?

Projects the 0129 lobe surface points (reliable GT-matching hits) into all 20
held-out cameras with the eval cameras, samples the sRGB luminance residual
(render - GT, 256 spp + denoise EXRs) at the projected pixels, and reports,
per frame, how many points are visible and how over-bright they are compared
with the 0129 control points.

Outputs: results/teapot_0129_crossview/summary.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
EXR = (REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/novel256")
OUT = r"D:/projPaperNew/results/teapot_0129_crossview"
NORMALS = r"D:/projPaperNew/results/teapot_0129_normals/normals.npz"
PATHS = r"D:/projPaperNew/results/teapot_0129_paths/paths.npz"


def srgb(x):
    lim = 0.0031308
    return np.clip(np.where(x > lim, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055, 12.92 * x), 0, 1)


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def load_exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    cams = dm.eval_dataset.cameras
    names = [os.path.splitext(os.path.basename(str(x)))[0]
             for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    n = np.load(NORMALS)
    pz = np.load(PATHS)
    # unique surface points of each set
    lobe_m = pz["lobe"] & (n["reliable"])
    ctrl_m = pz["control"] & (n["reliable"])
    P_lobe = pz["p"][lobe_m]
    P_ctrl = pz["p"][ctrl_m]
    K = cams.get_intrinsics_matrices().cpu().numpy()
    c2w = cams.camera_to_worlds.cpu().numpy()  # (N,3,4)
    H, W = int(cams.height[0]), int(cams.width[0])
    rep = {"n_points": {"lobe": int(len(P_lobe)), "control": int(len(P_ctrl))}, "frames": {}}
    for k, name in enumerate(names):
        R = c2w[k][:, :3]; t = c2w[k][:, 3]
        Xc = (P_lobe - t) @ R  # world -> camera (R orthonormal: R^T (p-t) = (p-t) @ R)
        Z = -Xc[:, 2]  # nerfstudio cameras look down -z
        u = K[k][0, 0] * Xc[:, 0] / np.maximum(Z, 1e-9) + K[k][0, 2]
        v = K[k][1, 2] - K[k][1, 1] * Xc[:, 1] / np.maximum(Z, 1e-9)
        pred = srgb(load_exr(os.path.join(EXR, name + ".exr")))
        gt = srgb(load_exr(os.path.join(DATA, "images", name + ".exr")))
        res = lum(pred) - lum(gt)
        valid = (Z > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        ui = np.clip(u[valid].astype(int), 0, W - 1); vi = np.clip(v[valid].astype(int), 0, H - 1)
        r = res[vi, ui]
        # control points in the same camera
        Xc2 = (P_ctrl - t) @ R; Z2 = -Xc2[:, 2]
        u2 = K[k][0, 0] * Xc2[:, 0] / np.maximum(Z2, 1e-9) + K[k][0, 2]
        v2 = K[k][1, 2] - K[k][1, 1] * Xc2[:, 1] / np.maximum(Z2, 1e-9)
        v2m = (Z2 > 0) & (u2 >= 0) & (u2 < W - 1) & (v2 >= 0) & (v2 < H - 1)
        rc = res[np.clip(v2[v2m].astype(int), 0, H - 1), np.clip(u2[v2m].astype(int), 0, W - 1)]
        rep["frames"][name] = {
            "visible_frac": float(valid.mean()),
            "lobe_mean_residual": float(r.mean()) if r.size else None,
            "lobe_frac_over_0.05": float((r > 0.05).mean()) if r.size else None,
            "control_mean_residual": float(rc.mean()) if rc.size else None,
            "control_frac_over_0.05": float((rc > 0.05).mean()) if rc.size else None,
        }
        print(name, {kk: (None if vv is None else round(vv, 4)) for kk, vv in rep["frames"][name].items()}, flush=True)
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
