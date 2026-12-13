"""§4.43 step 3 (geometry only): disk vs oriented ellipse on the true split.

Fits an oriented ellipse in the localised lamp plane to the 164 training
frames' fully visible lamp contours, then compares disk and ellipse on the 16
held-out validation frames (contour IoU, missed core, visible over-coverage).
No radiance refit.
"""
import json, math, os
import cv2, numpy as np, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
INFO = r"D:/projPaperNew/results/head_geom_split_43/split.json"
OUT = r"D:/projPaperNew/results/head_ellipse_geometry_43"


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from scipy.optimize import differential_evolution, minimize
    info = json.load(open(INFO))
    val = set(info["val_frames"])
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    depth = float(info["depth"]); r0 = float(info["r_bound"])
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    frames = []
    for j in range(len(c2w)):
        im = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = im.mean(-1)
        b = ((~m) & (y > 20.0)).astype(np.uint8)
        n, lab, st, cn = cv2.connectedComponentsWithStats(b, 8)
        M = c2w[j]; R, C = M[:3, :3], M[:3, 3]
        pc = (cen - C) @ R
        if pc[2] >= -1e-6:
            continue
        u0 = 256 * pc[0] / (-pc[2]) + 256; v0 = -256 * pc[1] / (-pc[2]) + 256
        obs = np.zeros_like(b)
        for i in range(1, n):
            x, yy, w, h, a = st[i]
            if a < 50 or x <= 2 or yy <= 2 or x + w >= 510 or yy + h >= 510:
                continue
            if np.hypot(cn[i][0] - u0, cn[i][1] - v0) < 25:
                obs |= (lab == i).astype(np.uint8)
        if obs.sum() == 0:
            continue
        frames.append({"j": j, "M": M, "obs": obs, "mask": m, "val": j in val})
    train = [f for f in frames if not f["val"]]
    test = [f for f in frames if f["val"]]
    print("frames train", len(train), "val", len(test), flush=True)

    def project_mask(f, a, b, phi, S=2):
        cph, sph = math.cos(phi), math.sin(phi)
        f1 = cph * e1 + sph * e2; f2 = -sph * e1 + cph * e2
        th = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        X = cen[None, :] + a * np.cos(th)[:, None] * f1[None, :] + b * np.sin(th)[:, None] * f2[None, :]
        M = f["M"]; R, C = M[:3, :3], M[:3, 3]
        pc = (X - C) @ R
        if np.any(pc[:, 2] >= -1e-6):
            return None
        us = 256 * pc[:, 0] / (-pc[:, 2]) + 256; vs = -256 * pc[:, 1] / (-pc[:, 2]) + 256
        poly = np.stack([us * S, vs * S], 1).astype(np.int32)
        m = np.zeros((512 * S, 512 * S), np.uint8)
        cv2.fillPoly(m, [poly], 1)
        m = cv2.resize(m.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) > 0.5
        return m

    def iou(f, a, b, phi):
        em = project_mask(f, a, b, phi)
        if em is None:
            return 0.0
        o = f["obs"] > 0
        inter = (em & o).sum(); un = (em | o).sum()
        return float(inter / max(un, 1))

    sub = train[::max(1, len(train) // 24)][:24]
    def obj(x):
        a, b, phi = x
        return 1.0 - float(np.mean([iou(f, a, b, phi) for f in sub]))
    de = differential_evolution(obj, [(0.004, 0.05), (0.004, 0.05), (0.0, math.pi)],
                                seed=0, maxiter=60, popsize=20, tol=1e-4, polish=False)
    nm = minimize(obj, de.x, method="Nelder-Mead", options={"maxiter": 300, "xatol": 1e-5, "fatol": 1e-6})
    a, b, phi = [float(v) for v in nm.x]
    print("ellipse a,b,phi", a, b, phi, "train obj", nm.fun, flush=True)

    def metrics(f, model):
        a_, b_, phi_ = model
        if a_ is None:
            d = np.zeros((512, 512), np.uint8)
            th = np.linspace(0, 2 * math.pi, 360, endpoint=False)
            X = cen[None, :] + r0 * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
            M = f["M"]; R, C = M[:3, :3], M[:3, 3]
            pc = (X - C) @ R
            if np.any(pc[:, 2] >= -1e-6):
                return None
            us = 256 * pc[:, 0] / (-pc[:, 2]) + 256; vs = -256 * pc[:, 1] / (-pc[:, 2]) + 256
            cv2.fillPoly(d, [np.stack([us, vs], 1).astype(np.int32)], 1)
            em = d > 0
        else:
            em = project_mask(f, a_, b_, phi_)
            if em is None:
                return None
        o = f["obs"] > 0
        vis = ~f["mask"]
        emv = em & vis
        inter = float((emv & o).sum()); obsA = float(o.sum()); diskA = float(emv.sum())
        return {"iou": inter / max(diskA + obsA - inter, 1e-9),
                "missed": float((o & ~em).sum() / max(obsA, 1e-9)),
                "over": float((emv & ~o).sum() / max(diskA, 1e-9)),
                "obs_area": obsA, "disk_area": diskA}
    res = {}
    for tag, model in (("disk", (None, None, None)), ("ellipse", (a, b, phi))):
        rows = [metrics(f, model) for f in test]
        rows = [r for r in rows if r is not None]
        res[tag] = {k: float(np.mean([r[k] for r in rows])) for k in ("iou", "missed", "over", "obs_area", "disk_area")}
        res[tag]["n"] = len(rows)
        tr_rows = [metrics(f, model) for f in train]
        tr_rows = [r for r in tr_rows if r is not None]
        res[tag]["train_iou"] = float(np.mean([r["iou"] for r in tr_rows]))
    res["ellipse_params"] = {"a": a, "b": b, "phi": phi, "axis_ratio": max(a, b) / max(min(a, b), 1e-9)}
    json.dump(res, open(os.path.join(OUT, "geometry.json"), "w"), indent=2)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
