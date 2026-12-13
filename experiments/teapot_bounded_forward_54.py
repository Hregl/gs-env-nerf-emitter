"""§4.54 forward comparison of Teapot light candidates on the validation frames.

Usage: teapot_bounded_forward_54.py --light <pt> --tag <name> [--boundary]

Loads the historical frozen Teapot object with the given light, applies the
bounded lamp disks to the GS query when requested, and reports on the 16
internal validation frames: the lamp-core / outer-ring light-query metrics
(same definitions as the audit) and the frozen-object foreground sRGB
PSNR/MAE at 64 spp, seed 0.
"""
import argparse, importlib, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
       "sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_bounded_forward_54"
POSITIONS = [4, 15, 26, 37]
CORE_THR, RING_PX, SPP, SEED = 20.0, 15, 64, 0
C0 = 0.28209479177387814


def make_bounded(planes, lid, n_shell):
    gq = importlib.import_module("gs_env.query")
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    plP = torch.tensor([p["P"] for p in planes], dtype=torch.float64, device="cuda")
    pln = torch.tensor([p["n"] for p in planes], dtype=torch.float64, device="cuda")
    ple1 = torch.tensor([p["e1"] for p in planes], dtype=torch.float64, device="cuda")
    ple2 = torch.tensor([p["e2"] for p in planes], dtype=torch.float64, device="cuda")
    plr = torch.tensor([p["r"] for p in planes], dtype=torch.float64, device="cuda")
    lid_t = torch.tensor(lid, dtype=torch.long, device="cuda")

    def bounded(gs, o, d, index, cfg):
        if index is None:
            return gq.__orig_query_indexed__(gs, o, d, index, cfg)
        dev = gs.centers.device
        o = o.to(dev).double(); d = d.to(dev).double()
        centers = gs.centers.double().to(dev); scales = gs.scales.double().to(dev)
        quats = gs.quats.double().to(dev); opac = gs.opacities.double().to(dev)
        e = torch.clamp(0.5 + C0 * gs.sh.double().to(dev), min=0)[:, 0, :]
        rotm = quat_to_matrix(quats)
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=dev)
        for st in range(0, len(o), 8192):
            en = min(st + 8192, len(o))
            oo, dd = o[st:en], d[st:en]
            idxs, mask, count, fb = index.select(oo, dd, cfg.candidate_k)
            mm, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); bb = (o_l * d_l).sum(-1)
            tp = -bb / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=cfg.alpha_clamp)
            al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(cfg.max_depth, k))
            order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1); beta = torch.ones(mm, dtype=oo.dtype, device=dev); alive = nv > 0
            acc = torch.zeros((en - st, 3), dtype=torch.float64, device=dev)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv)
                ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                inl = gj >= n_shell
                if bool(inl.any()):
                    ri = torch.nonzero(inl).flatten()
                    li = lid_t[gj[ri] - n_shell]
                    P = plP[li]; nrm = pln[li]
                    e1 = ple1[li]; e2 = ple2[li]; rr = plr[li]
                    nd = (dd[ri] * nrm).sum(-1)
                    t = ((P - oo[ri]) * nrm).sum(-1) / torch.where(
                        nd.abs() > 1e-9, nd, torch.full_like(nd, 1e-9))
                    x = oo[ri] + t[:, None] * dd[ri] - P
                    u = (x * e1).sum(-1); v = (x * e2).sum(-1)
                    inside = (nd > 1e-6) & (t > 0) & ((u * u + v * v) <= rr * rr)
                    w = w.clone()
                    w[ri] = torch.where(inside, w[ri], torch.zeros_like(w[ri]))
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                acc += torch.where((gj >= 0)[:, None], w[:, None] * e[gcl], torch.zeros_like(e[gcl]))
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > cfg.transmittance_cutoff)
            out[st:en] = acc
        return out.float()
    gq.__orig_query_indexed__ = gq.query_indexed
    gq.query_indexed = bounded


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--boundary", action="store_true")
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--load-step", type=int, default=2319)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    light = torch.load(args.light, map_location="cpu", weights_only=False)
    meta = light.get("meta", {})
    if args.boundary:
        make_bounded(meta["lamp_planes"], meta["local_lamp_ids"], int(meta["n_shell"]))
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(args.config, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(args.config)) / "nerfstudio_models"
    cfg.load_step = args.load_step
    cfg.pipeline.gs_env_checkpoint = Path(args.light)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        frames += [(g, j) for j in js if j in val]
    print(f"[{args.tag}] light {args.light} object step {step} frames {len(frames)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    rep = {"tag": args.tag, "light": args.light, "boundary": bool(args.boundary),
           "object_step": int(step), "seed": int(args.seed), "config": args.config,
           "n_lamp_rays": int(meta.get("n_lamp_rays", 0)),
           "build_wall_s": meta.get("build_wall_s"), "frames": {}}
    t0 = time.time()
    for g, j in frames:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        si = mi.SurfaceInteraction3f(); si.p = ray.o; si.wi = -ray.d
        pred = np.asarray(env.eval(si)).reshape(H, W, 3).astype(np.float32)
        p = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        mp = p.parent.parent / "masks" / (p.stem + ".png")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.zeros((H, W), np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        bg = (m < 64) & (ndimage.distance_transform_edt(m < 64) > 2)
        lo, lp = obs.mean(-1), pred.mean(-1)
        core = bg & (lo > CORE_THR)
        ring = np.zeros_like(core)
        if core.any():
            ring = (cv2.dilate(core.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~core
        def mean(a, mask):
            return float(a[mask].mean()) if mask.any() else None
        rec = {"group": g, "core_n": int(core.sum()),
               "core_obs": mean(obs, core), "core_pred": mean(pred, core),
               "core_ratio": (mean(pred, core) / mean(obs, core)) if core.any() else None,
               "ring_obs": mean(obs, ring), "ring_pred": mean(pred, ring),
               "ring_ratio": (mean(pred, ring) / mean(obs, ring)) if ring.any() else None}
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=args.seed, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        ogt = obs.reshape(prgb.shape); mask = m > 127
        d = srgb(prgb)[mask] - srgb(ogt)[mask]
        rec["fg_psnr"] = float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12)))
        rec["fg_mae"] = float(np.mean(np.abs(d))) if mask.any() else None
        rec["file"] = p.name
        rep["frames"][p.stem] = rec
        print(p.stem, "core", rec["core_ratio"], "ring", rec["ring_ratio"],
              "fg", round(rec["fg_psnr"], 3), flush=True)
    valid = [r for r in rep["frames"].values() if r["core_n"] > 0]
    rep["aggregate"] = {
        "n_valid": len(valid), "n_frames": len(rep["frames"]),
        "core_ratio_mean": float(np.mean([r["core_ratio"] for r in valid])) if valid else None,
        "ring_ratio_mean": float(np.mean([r["ring_ratio"] for r in valid])) if valid else None,
        "fg_psnr_mean": float(np.mean([r["fg_psnr"] for r in valid])) if valid else None,
        "fg_mae_mean": float(np.mean([r["fg_mae"] for r in valid])) if valid else None,
        "fg_psnr_all": float(np.mean([r["fg_psnr"] for r in rep["frames"].values()])),
        "fg_mae_all": float(np.mean([r["fg_mae"] for r in rep["frames"].values()])),
        "wall_s": time.time() - t0,
    }
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print(json.dumps(rep["aggregate"], indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
