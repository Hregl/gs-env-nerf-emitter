"""§4.54 audit of the current Teapot near-lamp light on internal validation frames.

Fixed split of the 180 training views: within each rotation group the four
frames at 0-based positions 4, 15, 26, 37 are validation (16 frames); the
official 20 test frames are untouched.  For each validation frame:

  * query the GS environment at the background camera rays and compare the
    lamp core (>20), a 15 px outer ring and the background mean with the
    training observation;
  * render the frozen historical GS endpoint with its own GS light at 64 spp
    and report the object foreground sRGB PSNR/MAE.

Outputs per-frame JSON and npz (predicted/observed background, masks).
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
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
       "sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_light_audit_54"
POSITIONS = [4, 15, 26, 37]
GROUPS = [0.0, 90.0, 180.0, 270.0]
CORE_THR = 20.0
RING_PX = 15
SPP = 64
SEED = 0


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames")
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    files = [Path(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    print(f"step {step} train {len(files)} rot { {g: rots.count(g) for g in GROUPS} }", flush=True)
    split = {}
    for g in GROUPS:
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j].stem)
        split[g] = {"train": js, "val": [js[p] for p in POSITIONS]}
        print("group", g, "val files", [files[j].name for j in split[g]["val"]], flush=True)
    os.makedirs(OUT, exist_ok=True)
    rep = {"step": int(step), "split": {str(int(g)): {"val_files": [files[j].name for j in split[g]["val"]],
                                                      "n_train": len(split[g]["train"])}
                                        for g in GROUPS},
           "core_thr": CORE_THR, "ring_px": RING_PX, "spp": SPP, "seed": SEED,
           "frames": {}}
    t0 = time.time()
    frames = [(g, j) for g in GROUPS for j in split[g]["val"]]
    if args.limit:
        frames = frames[:args.limit]
    for g, j in frames:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx)
            rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                   mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        si = mi.SurfaceInteraction3f(); si.p = ray.o; si.wi = -ray.d
        pred = np.asarray(env.eval(si)).reshape(H, W, 3).astype(np.float32)
        p = files[j]
        mp = p.parent.parent / "masks" / (p.stem + ".png")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.zeros((H, W), np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        bg = m < 64
        bg = bg & (ndimage.distance_transform_edt(bg) > 2)
        lo, lp = obs.mean(-1), pred.mean(-1)
        core = bg & (lo > CORE_THR)
        ring = np.zeros_like(core)
        if core.any():
            ring = (cv2.dilate(core.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~core
        def stats(mask, a):
            return {"n": int(mask.sum()), "rgb": [float(x) for x in a[mask].mean(0)] if mask.any() else None,
                    "lum": float(a[mask].mean()) if mask.any() else None}
        so, sp = stats(core, obs), stats(core, pred)
        ro, rp = stats(ring, obs), stats(ring, pred)
        rec = {
            "group": g, "file": p.name, "mi_index": int(j), "image_index": idx,
            "background_mean": {"obs": float(lo[bg].mean()), "pred": float(lp[bg].mean())},
            "core": {"obs": so, "pred": sp,
                     "ratio_lum": (sp["lum"] / so["lum"]) if so["lum"] else None,
                     "ratio_rgb": [sp["rgb"][c] / so["rgb"][c] for c in range(3)] if so["rgb"] else None},
            "ring": {"obs": ro, "pred": rp,
                     "ratio_lum": (rp["lum"] / ro["lum"]) if ro["lum"] else None},
            "ring_over_core": {"obs": (ro["lum"] / so["lum"]) if so["lum"] else None,
                               "pred": (rp["lum"] / sp["lum"]) if sp["lum"] else None},
        }
        # frozen object foreground render
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        ogt = obs.reshape(prgb.shape)
        mask = m > 127
        d = srgb(prgb)[mask] - srgb(ogt)[mask]
        rec["foreground"] = {"n_px": int(mask.sum()),
                             "psnr_srgb": float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))),
                             "mae_srgb": float(np.mean(np.abs(d))) if mask.any() else None}
        rep["frames"][f"{p.stem}"] = rec
        np.savez(os.path.join(OUT, f"frame_{p.stem}.npz"), pred=pred, obs=obs, mask=m,
                 core=core, ring=ring)
        print(p.name, "core", sp["lum"], "/", so["lum"], "ratio",
              None if so["lum"] is None else round(sp["lum"] / so["lum"], 3),
              "ring", rp["lum"], "/", ro["lum"],
              None if ro["lum"] is None else round(rp["lum"] / ro["lum"], 3),
              "fg", round(rec["foreground"]["psnr_srgb"], 3), flush=True)
    # aggregates
    valid = [r for r in rep["frames"].values() if r["core"]["obs"] and r["core"]["obs"]["n"] > 0]
    rep["aggregate"] = {}
    for g in GROUPS:
        grp = [r for r in valid if r["group"] == g]
        rep["aggregate"][str(int(g))] = {
            "n_valid": len(grp),
            "core_ratio_mean": float(np.mean([r["core"]["ratio_lum"] for r in grp])) if grp else None,
            "ring_ratio_mean": float(np.mean([r["ring"]["ratio_lum"] for r in grp])) if grp else None,
            "fg_psnr_mean": float(np.mean([r["foreground"]["psnr_srgb"] for r in grp])) if grp else None,
            "fg_mae_mean": float(np.mean([r["foreground"]["mae_srgb"] for r in grp])) if grp else None,
        }
    rep["aggregate"]["all"] = {
        "n_validation": len(rep["frames"]), "n_valid": len(valid),
        "core_ratio_mean": float(np.mean([r["core"]["ratio_lum"] for r in valid])) if valid else None,
        "ring_ratio_mean": float(np.mean([r["ring"]["ratio_lum"] for r in valid])) if valid else None,
        "fg_psnr_mean": float(np.mean([r["foreground"]["psnr_srgb"] for r in valid])) if valid else None,
        "fg_mae_mean": float(np.mean([r["foreground"]["mae_srgb"] for r in valid])) if valid else None,
        "wall_s": time.time() - t0,
    }
    json.dump(rep, open(os.path.join(OUT, "audit.json"), "w"), indent=2)
    print(json.dumps(rep["aggregate"], indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
