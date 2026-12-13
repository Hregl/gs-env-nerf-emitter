"""§4.59 native-render check on the §4.58 training pixels.

Same 16 build views, same every-8th-mask-pixel foreground (SDF-hit pixels),
same observation, same 64 spp / seed 0 for the original-rule light and the
§4.58 near-direction light; the linear luminance SSE against the training
observation, per view and pooled.
"""
import argparse, json, os
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
       "sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_native_train_59"
POSITIONS = [4, 15, 26, 37]
FG_STRIDE = 8
SPP = 64
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.load_step = 2319
    cfg.pipeline.gs_env_checkpoint = Path(args.light)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    sdf_shape = pipeline.sdf_object
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    build = {}
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        b = [j for j in js if j not in val]
        build[g] = [b[int(round(x))] for x in np.linspace(2, len(b) - 3, 4)]
    views = [j for g in sorted(build) for j in build[g]]
    print(f"[{args.tag}] obj step {step}; views {[files[j] for j in views]}", flush=True)
    rep = {"tag": args.tag, "light": args.light, "spp": SPP, "seed": SEED,
           "views": [files[j] for j in views], "per_view": {}}
    ss_all = 0.0; n_all = 0
    for j in views:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        p = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(p.parent.parent / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.zeros((H, W), np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        ys, xs = np.nonzero(mask)
        sel = np.arange(len(ys))[::FG_STRIDE]
        ys, xs = ys[sel], xs[sel]
        pos = mi.Point2f(((xs + .5) / W).astype(np.float32), ((ys + .5) / H).astype(np.float32))
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos, mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        tt = np.asarray(pi.t).reshape(-1); hit = np.isfinite(tt) & (tt > 0)
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        rl = prgb[ys[hit], xs[hit]].mean(-1).astype(np.float64)
        ol = obs[ys[hit], xs[hit]].mean(-1).astype(np.float64)
        e = rl - ol
        sse = float((e * e).sum()); n = int(len(e))
        rep["per_view"][p.stem] = {"n_px": n, "sse": sse, "mse": sse / max(n, 1),
                                   "render_mean": float(rl.mean()), "obs_mean": float(ol.mean())}
        ss_all += sse; n_all += n
        print(p.stem, "n", n, "sse", round(sse, 3), "mse", round(sse / max(n, 1), 6),
              "render/obs", round(float(rl.mean()), 4), round(float(ol.mean()), 4), flush=True)
    rep["pooled"] = {"n_px": n_all, "sse": ss_all, "mse": ss_all / max(n_all, 1)}
    print("pooled", rep["pooled"], flush=True)
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
