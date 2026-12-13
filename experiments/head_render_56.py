"""§5.6 renderer: pure-GS lights and the mixed NeRF/GS diagnostic light.

--mix none        the usual GS environment light (lightpath), official eval path
--mix base        mixed pipeline, all rays -> GS light (A-reference within the
                  mixed path)
--mix full        all rays -> NeRF light (N)
--mix lamp_nerf   ellipse-interior rays -> NeRF, rest -> GS (M)
--mix rest_nerf   ellipse-interior rays -> GS, rest -> NeRF (R)

The NeRF light is a separate read-only model instance: on the GS host a second
NeRF pipeline is built only as a light provider and its nerf_emitter_op is
installed on the environment; the GS object's model/scene are never touched.
"""
import argparse
import functools
import json
import os
import sys
import time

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
OUT = r"D:/projPaperNew/results/head_attribution_56/eval"
POSITIONS = [4, 15, 26, 37]
SPP = 256
SPP_BATCH = 64


def cfg_for(host):
    p = CFG[host]
    c = yaml.load(open(p, encoding="utf-8"), Loader=yaml.Loader)
    c.vis = "none"
    c.load_dir = Path(p).parent / "nerfstudio_models"
    c.pipeline.model.eval_use_mask = True
    c.pipeline.datamanager.dataparser.load_mask = True
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--mix", default="none",
                    choices=["none", "base", "full", "lamp_nerf", "rest_nerf"])
    ap.add_argument("--mode", default="eval", choices=["eval", "raw"])
    ap.add_argument("--seeds", default="1,1001")
    ap.add_argument("--frames", default="")
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--spp", type=int, default=SPP)
    ap.add_argument("--store", default="float32", choices=["float16", "float32"])
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    d = args.outdir if args.mode == "eval" else os.path.join(
        os.path.dirname(args.outdir), "raw56")
    os.makedirs(d, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401  (sets the §5.3 shell env)
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator

    c = cfg_for(args.host)
    c.pipeline.gs_env_checkpoint = Path(args.lightpath)
    _, pipeline, _, step = eval_setup(None, _config=c, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    nerf_pipe = None
    if args.mix != "none":
        import head_mixed_light_64 as m64
        if args.host == "gs":
            # separate read-only NeRF light instance; the GS object is untouched.
            # InputDataset mutates its class-level "exclude" list in place, so a
            # second eval_setup needs a fresh copy of that list.
            from nerfstudio.data.datasets.base_dataset import InputDataset
            InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
            _, nerf_pipe, _, nstep = eval_setup(None, _config=cfg_for("nerf"), test_mode="test")
            from emitters.nerf_emitter_op import nerf_emitter_op
            env.set_op(functools.partial(
                nerf_emitter_op, pipeline=nerf_pipe,
                torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
                scene_scale=nerf_pipe.scene_scale,
                path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
            print(f"[{args.tag}] NeRF light from a separate pipeline (step {nstep})", flush=True)
        m64.install_mixed_eval()
        m64.MIX["mode"] = args.mix
        print(f"[{args.tag}] mix mode {args.mix} (host {args.host})", flush=True)

    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        frames += [(g, js[p]) for p in POSITIONS]
    want = [files[j][:-4] for _, j in frames]
    if args.frames:
        keep = {x.strip() for x in args.frames.split(",")}
        want = [s for s in want if s in keep]

    if args.probe:
        g0, j0 = frames[0]
        batch = dm.cached_train[j0]
        idx = int(batch.get("image_idx", j0))
        sensor = box_gen(j0)
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        from emitters.nerf import NeRFEmitter
        m64.MIX["mode"] = args.mix
        n = 4096
        rng = np.random.default_rng(56)
        P = rng.uniform(0.5, 1.7, (n, 3)); D = rng.normal(size=(n, 3)); D /= np.linalg.norm(D, axis=1)[:, None]
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(P[:, 0].astype(np.float32), P[:, 1].astype(np.float32), P[:, 2].astype(np.float32))
        si.wi = mi.Vector3f((-D[:, 0]).astype(np.float32), (-D[:, 1]).astype(np.float32), (-D[:, 2]).astype(np.float32))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
        full = np.asarray(NeRFEmitter.eval(env, si, True), dtype=np.float64).reshape(n, 3)
        sub = np.arange(0, n, 64)
        si2 = mi.SurfaceInteraction3f()
        si2.p = dr.gather(mi.Point3f, si.p, mi.UInt32(sub))
        si2.wi = dr.gather(mi.Vector3f, si.wi, mi.UInt32(sub))
        part = np.asarray(NeRFEmitter.eval(env, si2, True), dtype=np.float64).reshape(-1, 3)
        print("probe NeRF full-vs-subset maxdiff", float(np.abs(part - full[sub]).max()), flush=True)
        np.savez(os.path.join(os.path.dirname(d), "probe56", f"nerf_{args.host}.npz"),
                 P=P, D=D, rad=full)
        stats = m64.MIX["stats"]; m64.MIX["stats"] = {"lamp": 0, "all": 0}
        m64.MIX["mode"] = args.mix
        r = np.asarray(env.eval(si), dtype=np.float64).reshape(n, 3)
        print("probe mode", args.mix, "mean", float(r.mean()),
              "lamp_frac", m64.MIX["stats"]["lamp"] / max(m64.MIX["stats"]["all"], 1), flush=True)
        print("PROBE DONE", flush=True)
        return

    rep = {"host": args.host, "light": args.tag, "mix": args.mix, "mode": args.mode,
           "spp": args.spp, "spp_per_batch": SPP_BATCH, "seeds": seeds,
           "seed_sequences": {str(s): [s + i for i in range(args.spp // SPP_BATCH)] for s in seeds},
           "frames": {}}
    store = {}
    for stem in want:
        j = stem2j[stem]
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        if "mask" not in batch:
            batch["mask"] = torch.as_tensor(mask[..., None].astype(np.float32),
                                            device=pipeline.device)
        rec = {"group": float(rots[j]), "file": stem, "seeds": {}}
        for seed in seeds:
            t0 = time.perf_counter()
            sensor = box_gen(j)
            rot.apply_sdf_scene(scene, idx)
            rot.apply_mi_sensor(sensor, idx)
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=SPP_BATCH,
                                   power_of_two=False, seed=seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            prgb = np.asarray(raw, dtype=np.float32)[..., :3]
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
            if args.mode == "raw":
                store[f"{stem}_{seed}_raw"] = prgb.astype(args.store)
                rec["seeds"][str(seed)] = {"wall_s": time.perf_counter() - t0}
                print(f"[raw {args.host} {args.tag} {args.mix}] {stem} {seed} "
                      f"wall {time.perf_counter()-t0:.2f}s", flush=True)
            else:
                den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
                img = den(raw)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                pd = np.asarray(img, dtype=np.float32)[..., :3]
                if pd.shape[:2] != (H, W):
                    pd = cv2.resize(pd, (W, H), interpolation=cv2.INTER_AREA)
                out = {"rgb": torch.as_tensor(pd, dtype=torch.float32, device=pipeline.device)}
                try:
                    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
                    metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
                    met = {k: float(v) for k, v in metrics.items()}
                except Exception as e:
                    met = {"error": repr(e)[:200]}

                def srgb(x):
                    x = np.clip(x, 0, 1)
                    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)
                dd = srgb(pd)[mask] - srgb(obs[..., :3])[mask]
                met["fg_srgb_psnr"] = float(10 * np.log10(1 / max(float(np.mean(dd * dd)), 1e-12)))
                met["fg_srgb_mae"] = float(np.abs(dd).mean())
                ddr = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
                met["fg_srgb_psnr_raw"] = float(10 * np.log10(1 / max(float(np.mean(ddr * ddr)), 1e-12)))
                met["wall_s"] = float(wall)
                rec["seeds"][str(seed)] = met
                store[f"{stem}_{seed}_raw"] = prgb.astype(args.store)
                store[f"{stem}_{seed}_den"] = pd.astype(args.store)
                print(f"[eval {args.host} {args.tag} {args.mix}] {stem} {seed} "
                      f"psnr={met.get('psnr', float('nan')):.4f} wall={wall:.2f}s", flush=True)
        rep["frames"][stem] = rec
    npz_path = os.path.join(d, f"{args.host}_{args.tag}_lin.npz")
    if store and os.path.exists(npz_path):
        old = dict(np.load(npz_path))
        old.update(store)
        store = old
    np.savez_compressed(npz_path, **store)
    json.dump(rep, open(os.path.join(d, f"{args.host}_{args.tag}.json"), "w"), indent=1)
    if args.mode == "eval":
        rep["mean"] = {str(s): {"psnr": float(np.mean([r["seeds"][str(s)]["psnr"]
                                                       for r in rep["frames"].values()]))}
                       for s in seeds}
    print(json.dumps(rep.get("mean", {}), indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
