"""§4.10: decompose the 90-degree vs 180-degree base-colour gradient by surface.

For the eight frames of the 90 and 180 degree groups, at a=0 with the frozen
denominator s0:
  - render pred0, pred(+eps), pred(-eps) at 64 spp with the same seed;
  - per-pixel signed contribution to dL/da = mean_ch[s0*sign(pred0-ref)*dpred/da];
  - hit points from a 1-spp path dump, clustered into coarse surface regions
    (k-means on the object coordinates, shared across frames);
  - report per group: visible share and per-pixel contribution per region,
    the common regions before/after reweighting to equal visible shares, a
    highlight split (top 10% observed luminance), and background/contour
    pixels separately;
  - validate that the pixel contributions sum to the frame dL/da.

Outputs: results/teapot_bc_regions/{summary.json, region_points.npz}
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
OUT = r"D:/projPaperNew/results/teapot_bc_regions"
KEY = "principled-bsdf.base_color.volume.data"
GROUPS = {90: [45, 55, 65, 75], 180: [90, 100, 110, 120]}
EPS = 0.05
SPP = 64
K = 8
HL = 0.10


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from scipy.cluster.vq import kmeans2

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    cfg.pipeline.spp = 128
    cfg.pipeline.primal_spp_mult = 4
    cfg.pipeline.spp_per_batch = 256
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    train_files = [os.path.basename(str(x))
                   for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    base = np.asarray(mi.TensorXf(pipeline.params[KEY])).astype(np.float32)

    def set_scale(a):
        pipeline.params[KEY] = mi.TensorXf(np.clip(base * np.exp(a), 1e-5, 1.0))
        pipeline.params.update()

    def render(j, sensor, seed=0):
        return render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256,
                                seed=seed)[..., :3]

    frames = []
    for g, js in GROUPS.items():
        for j in js:
            img = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                             cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            ref = mi.TensorXf(img)
            m = cv2.imread(os.path.join(DATA, "masks",
                                        train_files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[..., 0] > 128
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j)
                rot.apply_mi_sensor(sensor, j)
            set_scale(0.0); p0 = render(j, sensor)
            set_scale(+EPS); pp = render(j, sensor)
            set_scale(-EPS); pm = render(j, sensor)
            set_scale(0.0)
            p0n = np.asarray(p0).astype(np.float32)
            ppn = np.asarray(pp).astype(np.float32)
            pmn = np.asarray(pm).astype(np.float32)
            refn = img
            s0 = 1.0 / (1e-3 + np.maximum(p0n, refn))
            grad = (ppn - pmn) / (2 * EPS)
            contrib = ((s0 * np.sign(p0n - refn)) * grad).sum(-1) / p0n.size
            dl = (contrib.sum())
            # validation against the shared-denominator loss difference
            Lp = np.abs(ppn * s0 - refn * s0).mean()
            Lm = np.abs(pmn * s0 - refn * s0).mean()
            # hit points from a 1-spp dump
            pre = os.path.join(OUT, f"dump_{j:03d}_")
            for f in os.listdir(OUT):
                if f.startswith(f"dump_{j:03d}_") and f.endswith(".npz"):
                    os.remove(os.path.join(OUT, f))
            os.environ["HL_DUMP"] = pre
            render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
            os.environ.pop("HL_DUMP", None)
            P, PX, PY = [], [], []
            for f in sorted(os.listdir(OUT)):
                if f.startswith(f"dump_{j:03d}_") and f.endswith(".npz"):
                    with np.load(os.path.join(OUT, f)) as z:
                        P.append(z["p"]); PX.append(z["px"]); PY.append(z["py"])
            P = np.concatenate(P); PX = np.concatenate(PX); PY = np.concatenate(PY)
            ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
            P, PX, PY = P[ok], PX[ok], PY[ok]
            hit = np.zeros((512, 512, 3), np.float32)
            hit[PY, PX] = P
            frames.append({"group": g, "j": j, "contrib": contrib, "hit": hit,
                           "mask": m, "ref_lum": refn.mean(-1), "wo": None,
                           "dl": float(dl), "fd": float((Lp - Lm) / (2 * EPS))})
            np.savez_compressed(os.path.join(OUT, f"frame_{j:03d}.npz"),
                                contrib=contrib.astype(np.float32),
                                hit=hit.astype(np.float32), mask=m,
                                ref_lum=refn.mean(-1).astype(np.float32),
                                group=np.array([g]), j=np.array([j]))
            print(j, "dL", round(frames[-1]["dl"], 5), "fd", round(frames[-1]["fd"], 5),
                  flush=True)

    # shared region clustering on hit points of foreground pixels
    pts = []
    for fr in frames:
        sel = fr["mask"] & (np.abs(fr["hit"]).sum(-1) > 0)
        pts.append(fr["hit"][sel])
    pts = np.concatenate(pts)
    if len(pts) > 50000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 50000, replace=False)]
    cent, _ = kmeans2(pts, K, minit="++", seed=0)
    # assign every frame's pixels to regions
    for fr in frames:
        d = ((fr["hit"][..., None, :] - cent[None, None, :, :]) ** 2).sum(-1)
        fr["region"] = d.argmin(-1)
        er = cv2.erode(fr["mask"].astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        fr["interior"] = fr["mask"] & er
        fr["contour"] = fr["mask"] & ~er
        lum = fr["ref_lum"][fr["mask"]]
        thr = np.quantile(lum, 1 - HL)
        fr["highlight"] = fr["mask"] & (fr["ref_lum"] >= thr)

    summary = {"k": K, "eps": EPS, "spp": SPP, "highlight_quantile": HL,
               "regions_centroids": cent.tolist(), "groups": {}}
    for g in GROUPS:
        frs = [f for f in frames if f["group"] == g]
        nfg = sum(int(f["mask"].sum()) for f in frs)
        reg = {}
        for r in range(K):
            px = 0; c = 0.0; hi = 0.0; lo = 0.0
            for f in frs:
                sel = f["mask"] & (f["region"] == r)
                px += int(sel.sum()); c += float(f["contrib"][sel].sum())
                hsel = sel & f["highlight"]; lsel = sel & ~f["highlight"]
                hi += float(f["contrib"][hsel].sum()); lo += float(f["contrib"][lsel].sum())
            reg[str(r)] = {"share": px / nfg, "pixels": px, "contrib": c,
                           "contrib_per_px": c / max(px, 1),
                           "highlight_contrib": hi, "rest_contrib": lo}
        bg = 0.0; ct = 0.0
        for f in frs:
            bg += float(f["contrib"][~f["mask"]].sum())
            ct += float(f["contrib"][f["contour"]].sum())
        summary["groups"][str(g)] = {"foreground_pixels": nfg, "regions": reg,
                                     "background_contrib": bg,
                                     "contour_contrib": ct,
                                     "dl_sum": float(sum(f["dl"] for f in frs)),
                                     "fd_sum": float(sum(f["fd"] for f in frs))}
    # common regions and reweighted comparison
    r90 = summary["groups"]["90"]["regions"]
    r180 = summary["groups"]["180"]["regions"]
    common = [r for r in map(str, range(K))
              if r90[r]["share"] >= 0.02 and r180[r]["share"] >= 0.02]
    target = {r: 0.5 * (r90[r]["share"] + r180[r]["share"]) for r in common}
    tot = sum(target.values())
    target = {r: v / tot for r, v in target.items()}
    def reweighted(regs):
        return sum(target[r] * regs[r]["contrib_per_px"] for r in common)
    summary["common"] = {
        "regions": common,
        "coverage": {"90": sum(r90[r]["share"] for r in common),
                     "180": sum(r180[r]["share"] for r in common)},
        "mean_before": {"90": sum(r90[r]["share"] * r90[r]["contrib_per_px"] for r in common)
                        / max(sum(r90[r]["share"] for r in common), 1e-12),
                        "180": sum(r180[r]["share"] * r180[r]["contrib_per_px"] for r in common)
                        / max(sum(r180[r]["share"] for r in common), 1e-12)},
        "mean_after": {"90": reweighted(r90), "180": reweighted(r180)},
        "diff_after": reweighted(r90) - reweighted(r180),
        "target_shares": target,
    }
    print(json.dumps(summary["common"], indent=1))
    for g in ("90", "180"):
        print(g, {r: (round(v["share"], 3), round(v["contrib_per_px"], 6))
                  for r, v in summary["groups"][g]["regions"].items()})
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "region_points.npz"), centroids=cent)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
