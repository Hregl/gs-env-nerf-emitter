"""§4.69 evaluation: original vs candidate light on the 16 internal frames.

Native renders at 512^2 / 64 spp, seeds 1/2, the same masks; the foreground
sRGB PSNR/MAE; the lamp core (>20) and 15 px ring SSE from the fixed
observation masks.  --consistency additionally renders fit frame 0002 and
compares against P + sum delta N from the fit arrays.
"""
import argparse, json, os, sys, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_row_69"
POSITIONS = [4, 15, 26, 37]
SPP = 64
SEEDS = (1, 2)
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
RING_PX, CORE_THR = 15, 20.0
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--consistency", action="store_true")
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--load-dir", default=None, help="experiment dir name under outputs/synthetic")
    ap.add_argument("--load-step", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa: F401  §4.49 boundary patch
    cfg = yaml.load(open(args.config, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(args.config)) / "nerfstudio_models"
    if args.load_dir:
        cfg.output_dir = Path(REPO) / "outputs" / "synthetic"
        cfg.experiment_name = args.load_dir
        cfg.method_name = "sdf-nerfacto"
        cfg.timestamp = "v1"
    if args.load_step:
        cfg.load_step = args.load_step
    cfg.pipeline.gs_env_checkpoint = Path(args.light)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        frames += [(g, j) for j in js if j in val]
    # de-duplicate while preserving order
    seen = set(); fr2 = []
    for g, j in frames:
        if j not in seen:
            seen.add(j); fr2.append((g, j))
    frames = fr2
    rep = {"tag": args.tag, "light": args.light, "step": int(step), "spp": SPP,
           "seeds": list(SEEDS), "frames": {}}
    print(f"[{args.tag}] step {step} frames {[(g, files[j]) for g, j in frames]}", flush=True)
    cons = None
    if args.consistency:
        fa = np.load(os.path.join(OUT, "fit_arrays.npz"))
        fit = json.load(open(os.path.join(OUT, "fit.json")))
        delta = np.array(fit["fit"]["delta"])
        P = fa["P_0002"]; Y = fa["Y_0002"]; N = fa["N_0002"]
        pred = P + N @ delta
        j = next(j for j in range(len(files)) if files[j][:-4] == "0002")
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        m = cv2.imread(str(Path(str(dm.mi_train_dataparser_outputs.image_filenames[j])).parent.parent /
                           "masks" / "0002.png"), cv2.IMREAD_GRAYSCALE)
        mask = m > 127
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                               power_of_two=False, seed=1, params=pipeline.params)
        act = (np.asarray(img, dtype=np.float32)[..., :3].astype(np.float64) @ W_LUM)[mask]
        res = act - pred
        cons = {"fit_frame": "0002", "n_px": int(mask.sum()),
                "resid_rms": float(np.sqrt(np.mean(res ** 2))),
                "rel_rms": float(np.sqrt(np.mean(res ** 2)) / max(float(pred.mean()), 1e-12)),
                "mean_act": float(act.mean()), "mean_pred": float(pred.mean())}
        print("consistency", cons, flush=True)
        rep["consistency"] = cons
    for g, j in frames:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        ol = obs[..., :3].astype(np.float64) @ W_LUM
        bg = (~mask) & (ndimage.distance_transform_edt(~mask) > 2)
        core = bg & (ol > CORE_THR)
        ring = np.zeros_like(core)
        if core.any():
            ring = (cv2.dilate(core.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~core
        rec = {"group": g, "file": pth.name, "n_px": int(mask.sum()), "seeds": {}}
        for s in SEEDS:
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                                   power_of_two=False, seed=s, params=pipeline.params)
            prgb = np.asarray(img, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
            lum = prgb.astype(np.float64) @ W_LUM
            d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
            rec["seeds"][str(s)] = {
                "fg_psnr": float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))),
                "fg_mae": float(np.mean(np.abs(d))),
                "core_sse": float(((lum - ol)[core] ** 2).mean()) if core.any() else None,
                "ring_sse": float(((lum - ol)[ring] ** 2).mean()) if ring.any() else None}
        rep["frames"][pth.stem] = rec
        print(pth.stem, {s: round(rec["seeds"][str(s)]["fg_psnr"], 3) for s in SEEDS},
              "core", None if rec["seeds"]["1"]["core_sse"] is None else round(rec["seeds"]["1"]["core_sse"], 3),
              "ring", None if rec["seeds"]["1"]["ring_sse"] is None else round(rec["seeds"]["1"]["ring_sse"], 3),
              flush=True)
    rep["aggregate"] = {}
    for s in SEEDS:
        v = {st: r["seeds"][str(s)]["fg_psnr"] for st, r in rep["frames"].items()}
        rep["aggregate"][str(s)] = {
            "fg_all": float(np.mean(list(v.values()))),
            "fg_lamp8": float(np.mean([v[x] for x in LAMP])),
            "fg_nolamp8": float(np.mean([v[x] for x in NOLAMP])),
            "mae_all": float(np.mean([r["seeds"][str(s)]["fg_mae"] for r in rep["frames"].values()])),
            "core": float(np.mean([r["seeds"][str(s)]["core_sse"] for r in rep["frames"].values() if r["seeds"][str(s)]["core_sse"] is not None])),
            "ring": float(np.mean([r["seeds"][str(s)]["ring_sse"] for r in rep["frames"].values() if r["seeds"][str(s)]["ring_sse"] is not None]))}
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, f"eval_{args.tag}.json"), "w"), indent=2)
    print(json.dumps(rep["aggregate"], indent=1))
    print("wall %.1f s" % rep["wall_s"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
