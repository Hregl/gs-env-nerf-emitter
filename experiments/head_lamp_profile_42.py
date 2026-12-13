"""§4.42 step 1: separate centroid offset from edge widening for the Head lamp.

For the 8 largest visible-lamp frames, render the near-only emission of the
old 3-Gaussian and new 13-Gaussian lights.  On the observed contour, measure:
centroid offset, total integral, 10-90% edge width along the observed normal,
and 5-px outer-ring leakage.  Repeat the width/ring after translating the
predicted centroid onto the observed one (diagnostic only; official scores
keep the unshifted images).
"""
import json, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
OLD = r"D:/projPaperNew/results/head_rule_light_40/head_rule_light.pt"
NEW = r"D:/projPaperNew/results/head_local_lamp_41/head_local_light.pt"
OUT = r"D:/projPaperNew/results/head_lamp_profile_42"
FRAMES = [170, 77, 40, 105, 44, 16, 160, 95]
SPP = 64
C0 = 0.28209479177387814


def bilinear(img, x, y):
    return cv2.remap(img.astype(np.float32), x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]

    def load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return ck
    ck_old, ck_new = load(OLD), load(NEW)

    def near_only(ck):
        rad = ck["centers"].double().norm(dim=1).numpy()
        sh = ck["sh"].double().cuda().clone()
        sh[torch.from_numpy(rad >= 1.0).cuda()] = -0.5 / C0
        gs = GaussianEnv(ck["centers"].double().cuda(), ck["scales"].double().cuda(),
                         ck["quats"].double().cuda(), ck["opacities"].double().cuda(), sh)
        ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        return gs, ix, qc
    lights = {"old": near_only(ck_old), "new": near_only(ck_new)}

    def render_near(which, j):
        gs, ix, qc = lights[which]
        env.set_gs(gs, qc, s, ix)
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32).mean(-1)

    rep = {"frames": FRAMES, "spp": SPP, "per_frame": []}
    for j in FRAMES:
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = img.mean(-1); bgmask = ~m
        bright = (bgmask & (y > 20.0)).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(bright, 8)
        # largest component not touching the border
        best, besta = None, -1
        for i in range(1, n):
            x0, y0, w, h, a = st[i]
            if x0 <= 2 or y0 <= 2 or x0 + w >= 510 or y0 + h >= 510:
                continue
            if a > besta:
                best, besta = i, a
        blob = (lab == best).astype(np.uint8) if best is not None else np.zeros_like(bright)
        if blob.sum() == 0:
            continue
        # local background from an annulus
        ring_est = (cv2.dilate(blob, np.ones((31, 31), np.uint8)) > 0) & (blob == 0) & bgmask
        bkg = float(np.median(y[ring_est])) if ring_est.any() else float(np.median(y[bgmask]))
        obs = np.clip(y - bkg, 0, None)
        ys, xs = np.nonzero(blob)
        cy, cx = float(ys.mean()), float(xs.mean())
        win = 40
        y0, y1 = max(0, int(cy - win)), min(512, int(cy + win + 1))
        x0, x1 = max(0, int(cx - win)), min(512, int(cx + win + 1))
        # contour points and outward normals
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = cnts[0][::4, 0, :].astype(np.float64)
        dt = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        gy, gx = np.gradient(dt)
        rows = {"j": j, "obs_centroid": [cy, cx], "bkg": bkg}
        for which in ("old", "new"):
            pred = render_near(which, j)
            np.savez_compressed(os.path.join(OUT, f"near_{which}_{j:03d}.npz"), img=pred.astype(np.float32))
            # predicted centroid in the window (weighted)
            pwin = np.clip(pred[y0:y1, x0:x1], 0, None)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            wsum = pwin.sum()
            pcy = float((pwin * yy).sum() / wsum) if wsum > 0 else cy
            pcx = float((pwin * xx).sum() / wsum) if wsum > 0 else cx
            rows[which] = {"centroid": [pcy, pcx], "offset_px": float(np.hypot(pcy - cy, pcx - cx))}
            # integral over the window
            rows[which]["obs_integral"] = float(obs[y0:y1, x0:x1].sum())
            rows[which]["pred_integral"] = float(pred[y0:y1, x0:x1].sum())
            # fixed and relative-threshold areas in the window
            rows[which]["obs_area20"] = int((obs[y0:y1, x0:x1] > 20).sum())
            rows[which]["pred_area20"] = int((pred[y0:y1, x0:x1] > 20).sum())
            opeak = float(obs[y0:y1, x0:x1].max()); ppeak = float(pred[y0:y1, x0:x1].max())
            rows[which]["obs_area_half"] = int((obs[y0:y1, x0:x1] > 0.5 * opeak).sum())
            rows[which]["pred_area_half"] = int((pred[y0:y1, x0:x1] > 0.5 * ppeak).sum())

            def width_profile(pimg, use_obs):
                ws = []
                for (px, py) in pts:
                    nx, ny = -gx[int(py), int(px)], -gy[int(py), int(px)]
                    nl = np.hypot(nx, ny)
                    if nl < 1e-6:
                        continue
                    nx, ny = nx / nl, ny / nl
                    ss = np.arange(-6, 6.01, 0.25)
                    prof = bilinear(obs if use_obs else pimg, px + ss * nx, py + ss * ny)
                    inside = np.median(prof[ss <= -3]); outside = np.median(prof[ss >= 3])
                    if inside - outside < 1e-3:
                        continue
                    vals = (prof - outside) / (inside - outside)
                    i90 = np.where(vals >= 0.9)[0]
                    if len(i90) == 0:
                        continue
                    i90 = i90[-1]
                    i10 = np.where((vals <= 0.1) & (np.arange(len(ss)) > i90))[0]
                    if len(i10) == 0:
                        continue
                    ws.append(abs(ss[i10[0]] - ss[i90]))
                return float(np.median(ws)) if ws else None

            ringmask = (cv2.dilate(blob, np.ones((11, 11), np.uint8)) > 0) & (blob == 0) & bgmask
            rows[which]["obs_width"] = width_profile(obs, True)
            rows[which]["obs_ring_mean"] = float(obs[ringmask].mean()) if ringmask.any() else None
            rows[which]["width_orig"] = width_profile(pred, False)
            rows[which]["ring_integral"] = float(pred[ringmask].sum())
            rows[which]["ring_mean"] = float(pred[ringmask].mean()) if ringmask.any() else None
            sh_img = cv2.warpAffine(pred, np.float32([[1, 0, cx - pcx], [0, 1, cy - pcy]]), (512, 512),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            rows[which]["width_aligned"] = width_profile(sh_img, False)
            rows[which]["ring_integral_aligned"] = float(sh_img[ringmask].sum())
            rows[which]["ring_mean_aligned"] = float(sh_img[ringmask].mean()) if ringmask.any() else None
        rep["per_frame"].append(rows)
        print(json.dumps(rows, default=float), flush=True)
    keys = ["offset_px", "pred_integral", "obs_integral", "pred_area20", "obs_area20",
            "pred_area_half", "obs_area_half", "obs_width", "width_orig", "width_aligned",
            "ring_integral", "ring_integral_aligned", "ring_mean", "ring_mean_aligned",
            "obs_ring_mean"]
    rep["means"] = {which: {k: float(np.mean([r[which][k] for r in rep["per_frame"] if r[which].get(k) is not None]))
                            for k in keys} for which in ("old", "new")}
    json.dump(rep, open(os.path.join(OUT, "profile.json"), "w"), indent=2)
    print(json.dumps(rep["means"], indent=1), flush=True)


if __name__ == "__main__":
    main()
