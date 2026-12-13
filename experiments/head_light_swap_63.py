"""§4.63 Head fixed-object / swapped-light native forward.

Each cell renders one frozen Head endpoint in its own native pipeline with one
of the two capture lights:

  gs_gs    GS object,   GS light     (native GS pipeline)
  gs_nerf  GS object,   NeRF light   (GS pipeline built with no GS override,
                                      NeRF endpoint model state loaded)
  nerf_gs  NeRF object, GS light     (NeRF pipeline with gs_env_checkpoint set)
  nerf_nerf NeRF object, NeRF light  (native NeRF pipeline)

Light entry check: every cell saves the environment radiance at 4,096 fixed
points/directions under one fixed frame rotation, so the same light can be
compared across hosts offline.  --probe-only skips the renders.

Renders: the 16 internal training-side frames, 512^2, 64 spp, seeds 1 and 2;
foreground sRGB PSNR/MAE on the GT mask (the standard forward protocol).
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
NREF_CKPT = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models",
             "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models"}
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
NERF_ARM_CKPT = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
OUT = r"D:/projPaperNew/results/head_light_swap_63"
POSITIONS = [4, 15, 26, 37]
SPP = 64
SEEDS = (1, 2)
NPROBE = 4096


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    phi = i * (np.pi * (3 - np.sqrt(5)))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=["gs", "nerf"], required=True)
    ap.add_argument("--light", choices=["gs", "nerf"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()
    tag = args.tag
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    # The GS light's validated entry is the ellipse-boundary query of §4.49;
    # the endpoint launcher re-applies it before the pipeline is built, and so
    # must every GS-light cell here.
    if args.light == "gs":
        import sys as _sys
        if r"D:/projPaperNew/tools" not in _sys.path:
            _sys.path.insert(0, r"D:/projPaperNew/tools")
        import head_gs_bounded_eval  # noqa: F401  (applies gs_env.query patch)
        print("[%s] head_gs_bounded_eval patch applied" % tag, flush=True)
    cfg = yaml.load(open(CFG[args.host], encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG[args.host])) / "nerfstudio_models"
    if args.light == "gs":
        cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    else:
        cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    use_gs = args.light == "gs"
    print(f"[{tag}] host {args.host} light {args.light} step {step} gs={use_gs} "
          f"scene_scale {pipeline.scene_scale}", flush=True)
    # ---- NeRF light transplant into the GS host
    if args.light == "nerf" and args.host == "gs":
        ck = torch.load(NERF_ARM_CKPT, map_location="cpu", weights_only=False)["pipeline"]
        sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
        model_sd = pipeline.model.state_dict()
        missing = sorted(set(model_sd) - set(sd)); extra = sorted(set(sd) - set(model_sd))
        print("model transplant: keys", len(sd), "missing", missing[:5], "extra", extra[:5], flush=True)
        pipeline.model.load_state_dict(sd, strict=True)
        p = pipeline.params
        for k in ("vmf.position", "vmf.std", "vmf.weight"):
            if k in ck and k in p:
                cur = p[k]
                t = ck[k].float()
                try:
                    if isinstance(cur, mi.TensorXf):
                        p[k] = mi.TensorXf(t.numpy())
                    else:
                        p[k] = mi.Float(t.numpy())
                    print("vmf copied", k, type(cur).__name__, flush=True)
                except Exception as e:
                    print("vmf copy failed", k, type(cur).__name__, repr(e), flush=True)
        p.update()
    # ---- fixed internal frames
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        frames += [(g, j) for j in js if j in val]
    print("frames", [(g, files[j]) for g, j in frames], flush=True)

    def frame_setup(j):
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        return sensor, batch, idx

    # ---- light entry probe (same 4096 queries in every cell)
    g, j0 = frames[0]
    sensor0, _, idx0 = frame_setup(j0)
    u = fib_sphere(NPROBE)
    P = 0.5 + 1.2 * u
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(P[:, 0].astype(np.float32), P[:, 1].astype(np.float32), P[:, 2].astype(np.float32))
    si.wi = mi.Vector3f((-u[:, 0]).astype(np.float32), (-u[:, 1]).astype(np.float32), (-u[:, 2]).astype(np.float32))
    # the integrator sets this during a render; for a direct emitter query the
    # NeRF emitter op needs a guiding weight of matching length.
    if hasattr(env, "set_guiding_weight"):
        env.set_guiding_weight(mi.Float(np.ones(NPROBE, np.float32)))
    rad = np.asarray(env.eval(si), dtype=np.float64).reshape(NPROBE, 3)
    np.savez(os.path.join(OUT, f"probe_{tag}.npz"), points=P, dirs=u, radiance=rad)
    print("probe saved; radiance mean %.4f max %.2f nan %d" % (
        float(np.nanmean(rad)), float(np.nanmax(rad)), int(np.isnan(rad).sum())), flush=True)
    if args.probe_only:
        print("DONE", flush=True)
        return
    # ---- renders
    rep = {"tag": tag, "host": args.host, "light": args.light, "step": int(step),
           "spp": SPP, "seeds": list(SEEDS), "frames": {}, "probe": "probe_%s.npz" % tag}
    for g, j in frames:
        sensor, batch, idx = frame_setup(j)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        p = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(p.parent.parent / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"missing mask {p.stem}")
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        rec = {"group": g, "file": p.name, "n_px": int(mask.sum()), "seeds": {}}
        for s in SEEDS:
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=s, params=pipeline.params)
            prgb = np.asarray(img, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
            d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
            rec["seeds"][str(s)] = {"fg_psnr": float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))),
                                     "fg_mae": float(np.mean(np.abs(d)))}
        rep["frames"][p.stem] = rec
        print(p.stem, "group", g,
              {s: round(rec["seeds"][str(s)]["fg_psnr"], 3) for s in SEEDS}, flush=True)
    rep["wall_s"] = time.time() - t0
    rep["aggregate"] = {}
    for s in SEEDS:
        v = [r["seeds"][str(s)]["fg_psnr"] for r in rep["frames"].values()]
        mae = [r["seeds"][str(s)]["fg_mae"] for r in rep["frames"].values()]
        rep["aggregate"][str(s)] = {"fg_psnr_mean": float(np.mean(v)), "fg_psnr_median": float(np.median(v)),
                                     "fg_mae_mean": float(np.mean(mae))}
    json.dump(rep, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=2)
    print(json.dumps(rep["aggregate"], indent=1))
    print("wall %.1f s" % rep["wall_s"])
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
