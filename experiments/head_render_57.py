"""§5.7 renderer: A, M, O, W, K, AA, NA, AN, NN.

A: plain GS light path (identical to §5.6 A).
M: §5.6 mixed light (ellipse -> NeRF) reproduced, new module.
O: object-hit ellipse queries -> NeRF; camera-direct -> A.
W: covered object-hit ellipse queries -> NeRF.
K/AA/NA/AN/NN: table modes on covered object-hit ellipse queries; rest A.

Formal protocol: 512^2, 256 spp, spp_per_batch 64, box filter, one plain
OptiX denoise, eval_use_mask, cloned batch, official metrics.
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
OUT = r"D:/projPaperNew/results/head_cross_57/eval"
TABLE = r"D:/projPaperNew/results/head_cross_57/table57.npz"
GAINS = r"D:/projPaperNew/results/head_cross_57/gains57.npz"
POSITIONS = [4, 15, 26, 37]
SPP = 256
SPP_BATCH = 64
TAGS = "A M O W K AA NA AN NN".split()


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
    ap.add_argument("--tag", required=True, choices=TAGS)
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--legacy", action="store_true",
                    help="M only: use the §5.6 mixed light (head_mixed_light_64)")
    ap.add_argument("--mode", default="eval", choices=["eval", "raw"])
    ap.add_argument("--seeds", default="1,1001")
    ap.add_argument("--frames", default="")
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--spp", type=int, default=SPP)
    ap.add_argument("--store", default="float32", choices=["float16", "float32"])
    ap.add_argument("--resume", action="store_true",
                    help="skip frames/seeds already present with a matching protocol")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    d = args.outdir if args.mode == "eval" else os.path.join(
        os.path.dirname(args.outdir), "raw57")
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
    mode_stats = None
    if args.tag != "A":
        if args.tag == "M" and args.legacy:
            import head_mixed_light_64 as m64
            if args.host == "gs":
                _attach_nerf(env, pipeline)
            m64.install_mixed_eval()
            m64.MIX["mode"] = "lamp_nerf"
        else:
            import head_mixed_light_57 as m57
            if args.host == "gs":
                _attach_nerf(env, pipeline)
            m57.install(TABLE, GAINS, args.host)
            m57.MIX["mode"] = args.tag
        print(f"[{args.tag}] mix57 installed (host {args.host})", flush=True)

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

    rep = {"host": args.host, "light": args.tag, "mix": ("none" if args.tag == "A" else "mix57"),
           "mode": args.mode, "spp": args.spp, "spp_per_batch": SPP_BATCH,
           "seeds": seeds,
           "seed_sequences": {str(s): [s + i for i in range(args.spp // SPP_BATCH)] for s in seeds},
           "frames": {}}
    store = {}
    prev = None
    json_path0 = os.path.join(d, f"{args.host}_{args.tag}.json")
    if args.resume and os.path.exists(json_path0):
        try:
            old_rep = json.load(open(json_path0))
            if (old_rep.get("host") == rep["host"] and old_rep.get("light") == rep["light"]
                    and old_rep.get("mode") == rep["mode"] and old_rep.get("spp") == rep["spp"]
                    and old_rep.get("seeds") == rep["seeds"]):
                prev = old_rep
            else:
                print(f"[{args.tag}] resume: protocol mismatch", flush=True)
        except Exception as exc:
            print(f"[{args.tag}] resume: {exc!r}", flush=True)
    for stem in want:
        if prev is not None and stem in prev.get("frames", {}):
            got = prev["frames"][stem].get("seeds", {})
            if all(str(s) in got for s in seeds):
                print(f"[{args.tag}] resume skip {stem}", flush=True)
                continue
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
            if args.tag != "A":
                _reset_stats()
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
            stats = _stats() if args.tag != "A" else None
            if args.mode == "raw":
                store[f"{stem}_{seed}_raw"] = prgb.astype(args.store)
                rec["seeds"][str(seed)] = {"wall_s": time.perf_counter() - t0, "stats": stats}
                print(f"[raw {args.host} {args.tag}] {stem} {seed} "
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
                met["stats"] = stats
                rec["seeds"][str(seed)] = met
                store[f"{stem}_{seed}_raw"] = prgb.astype(args.store)
                store[f"{stem}_{seed}_den"] = pd.astype(args.store)
                print(f"[eval {args.host} {args.tag}] {stem} {seed} "
                      f"psnr={met.get('psnr', float('nan')):.4f} wall={wall:.2f}s "
                      f"stats={stats}", flush=True)
        rep["frames"][stem] = rec
    json_path = os.path.join(d, f"{args.host}_{args.tag}.json")
    if prev is not None:
        prev["frames"].update(rep["frames"])
        rep = prev
    npz_path = os.path.join(d, f"{args.host}_{args.tag}_lin.npz")
    if store and os.path.exists(npz_path):
        old = dict(np.load(npz_path))
        old.update(store)
        store = old
    np.savez_compressed(npz_path, **store)
    if args.mode == "eval":
        rep["mean"] = {}
        for s in seeds:
            vals = [r["seeds"][str(s)]["psnr"] for r in rep["frames"].values()
                    if str(s) in r["seeds"]]
            rep["mean"][str(s)] = {"psnr": float(np.mean(vals)), "n_frames": len(vals)}
    tmp = json_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rep, fh, indent=1)
    os.replace(tmp, json_path)
    if args.mode == "eval":
        print(json.dumps(rep.get("mean", {}), indent=1))


def _attach_nerf(env, pipeline):
    from nerfstudio.data.datasets.base_dataset import InputDataset
    InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
    cfg_n = cfg_for("nerf")
    from nerfstudio.utils.eval_utils import eval_setup
    _, nerf_pipe, _, nstep = eval_setup(None, _config=cfg_n, test_mode="test")
    from emitters.nerf_emitter_op import nerf_emitter_op
    env.set_op(functools.partial(
        nerf_emitter_op, pipeline=nerf_pipe,
        torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
        scene_scale=nerf_pipe.scene_scale,
        path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
    print(f"NeRF light from a separate pipeline (step {nstep})", flush=True)


def _reset_stats():
    import head_mixed_light_57 as m57
    m57.MIX["stats"] = {}
    m57.MIX["call_stats"] = {}


def _stats():
    import head_mixed_light_57 as m57
    st = dict(m57.MIX.get("stats", {}))
    cs = m57.MIX.get("call_stats", {})
    n = max(int(st.get("calls", 0)), 1)
    st["call_frac"] = {k: v / n for k, v in cs.items()}
    return st


if __name__ == "__main__":
    main()
