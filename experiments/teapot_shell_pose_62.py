"""§4.62 step 1: cross-pose base-colour conflicts of the frozen u160 object.

For each of the 16 build training views (4 per rotation group), render the
current scene natively at 256^2 / 64 spp / seed 0, find the SDF surface point
behind every foreground pixel, and compare the observed and rendered luminance
at reliable, depth-continuous, front-facing interior pixels.  The per-pixel
ratio is the multiplicative factor the rendered radiance (hence, for
diffuse-dominated pixels, the shared base colour) would need at that pose.

World surface points are the same surface across frames because the pipeline
rotates the emitter to_world and the sensor, not the SDF object.  Regions are
azimuth (12) x elevation (4) bins about the mean reliable surface point.  A
region is conflicted when the requested factor flips from >= +10% to <= -10%
across frames with >= 2 frames on each side and both signs surviving the
removal of the single largest-|w| frame.  The round proceeds only if >= 4
eligible regions are conflicted, each seen in >= 2 rotation groups.

Step 1 only: no light or object change, no validation or test frames.
"""
import json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("GS_MAX_DEPTH", "2")
os.environ.setdefault("GS_QUERY_CHUNK", "8192")
os.environ.setdefault("GS_CANDIDATE_K", "64")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u160/"
       "sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_shell_pose_62"
POSITIONS = [4, 15, 26, 37]
SPP, SEED = 64, 0
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
SIL_PX = 4            # interior erosion at 256^2
DEPTH_REL = 0.03      # 3x3 depth range / t
COS_MIN = 0.3
LUM_FLOOR = 1e-3
HILITE_PCT = 98.0
AZ_BINS, EL_BINS = 12, 4
MIN_GROUPS, MIN_FRAMES, MIN_PX, MIN_PX_FRAME = 2, 4, 200, 20
W_HI, W_LO = 0.10, -0.10   # conflict amplitude
SIDE = 0.05                # per-side magnitude


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", default=None, help="light .pt; default = pipeline config")
    ap.add_argument("--tag", default="original")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"; cfg.load_step = 2159
    cfg.pipeline.datamanager.camera_res_scale_factor = 0.5
    if args.light:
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
    views = [(g, j) for g in sorted(build) for j in build[g]]
    print("views", [(g, files[j]) for g, j in views], flush=True)

    pts = []; logs = []; ols = []; rls = []; fid = []
    frame_rep = {}
    for gi, (g, j) in enumerate(views):
        t1 = time.time()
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
            raise RuntimeError(f"missing mask for {p.stem}")
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        rgb = np.asarray(img, dtype=np.float32)[..., :3].astype(np.float64)
        if rgb.shape[:2] != (H, W):
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        lum_o = obs[..., :3].astype(np.float64) @ W_LUM
        lum_r = rgb @ W_LUM
        # surface points from the SDF
        yy, xx = np.mgrid[0:H, 0:W]
        pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t = np.asarray(pi.t).reshape(-1).astype(np.float64)
        hit = np.isfinite(t) & (t > 0)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        sp = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
        sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
        sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
        rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
        cos = -(sn * rd).sum(1)
        tgrid = t.reshape(H, W)
        tg = np.where(np.isfinite(tgrid) & (tgrid > 0), tgrid, np.nan)
        tmax = ndimage.maximum_filter(np.nan_to_num(tg, nan=1e6), 3)
        tmin = ndimage.minimum_filter(np.nan_to_num(tg, nan=0.0), 3)
        depth_ok = (tmax - tmin) < DEPTH_REL * np.maximum(tmin, 1e-6)
        interior = ndimage.distance_transform_edt(mask) > SIL_PX
        hilite = lum_o < np.percentile(lum_o[mask], HILITE_PCT)
        rel = (hit.reshape(H, W) & mask & interior & depth_ok & hilite
               & (cos.reshape(H, W) > COS_MIN)
               & (lum_o > LUM_FLOOR) & (lum_r > LUM_FLOOR))
        sel = rel.reshape(-1)
        npx = int(sel.sum())
        lr = np.log(lum_o.reshape(-1)[sel] / lum_r.reshape(-1)[sel])
        pts.append(sp[sel]); logs.append(lr)
        ols.append(lum_o.reshape(-1)[sel]); rls.append(lum_r.reshape(-1)[sel])
        fid.append(np.full(npx, gi, np.int32))
        frame_rep[f"{files[j][:-4]}"] = {"group": g, "n_rel": npx, "wall_s": time.time() - t1}
        print(f"[{files[j][:-4]}] group {g} reliable {npx} px, {time.time()-t1:.1f}s", flush=True)
    P = np.concatenate(pts); LR = np.concatenate(logs)
    OL = np.concatenate(ols); RL = np.concatenate(rls); FI = np.concatenate(fid)
    c = P.mean(0)
    d = P - c
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    az = np.arctan2(d[:, 2], d[:, 0])
    el = d[:, 1] / r
    azb = np.clip(((az + np.pi) / (2 * np.pi) * AZ_BINS).astype(int), 0, AZ_BINS - 1)
    elb = np.clip(np.digitize(el, np.linspace(-1, 1, EL_BINS + 1)[1:-1]), 0, EL_BINS - 1)
    reg = azb * EL_BINS + elb
    frames_meta = [{"idx": gi, "group": g, "stem": files[j][:-4]} for gi, (g, j) in enumerate(views)]
    rep = {"step": int(step), "tag": args.tag, "light": args.light or "config",
           "center": c.tolist(), "spp": SPP, "seed": SEED,
           "sil_px": SIL_PX, "depth_rel": DEPTH_REL, "cos_min": COS_MIN,
           "lamp_hilite_pct": HILITE_PCT, "az_bins": AZ_BINS, "el_bins": EL_BINS,
           "views": frames_meta, "frames": frame_rep,
           "n_reliable": int(len(P)), "regions": {}, "wall_s": None}
    print("center", c, "reliable", len(P), flush=True)
    rows = []
    for rid in range(AZ_BINS * EL_BINS):
        ri = reg == rid
        if not ri.any():
            continue
        fids, counts = np.unique(FI[ri], return_counts=True)
        keep = counts >= MIN_PX_FRAME
        fids_k = fids[keep]
        groups = sorted({frames_meta[int(k)]["group"] for k in fids})
        frames_ok = len(fids_k)
        eligible = (len(groups) >= MIN_GROUPS and frames_ok >= MIN_FRAMES
                    and int(counts.sum()) >= MIN_PX and frames_ok >= 3)
        w = {}
        for k in fids_k:
            v = LR[ri & (FI == k)]
            w[int(k)] = float(np.median(v))
            w[f"frac_hi_{int(k)}"] = float(np.mean(np.exp(v) > 1.05))
            w[f"frac_lo_{int(k)}"] = float(np.mean(np.exp(v) < 0.95))
        wv = np.array([w[int(k)] for k in fids_k])
        gval = {}
        for g in groups:
            ks = [int(k) for k in fids_k if frames_meta[int(k)]["group"] == g]
            gval[g] = float(np.mean([w[k] for k in ks]))
        res = {"az_bin": int(rid // EL_BINS), "el_bin": int(rid % EL_BINS),
               "n_px": int(counts.sum()), "n_frames": int(len(counts)),
               "frames_used": [frames_meta[int(k)]["stem"] for k in fids_k],
               "groups": groups, "eligible": bool(eligible),
               "group_means": gval,
               "per_frame_w": {frames_meta[int(k)]["stem"]: float(w[int(k)]) for k in fids_k},
               "w_max": float(wv.max()), "w_min": float(wv.min()),
               "mean_obs_lum": float(OL[ri].mean()), "mean_rnd_lum": float(RL[ri].mean())}
        if eligible:
            hi = [k for k in fids_k if w[int(k)] > SIDE]
            lo = [k for k in fids_k if w[int(k)] < -SIDE]
            kbig = int(fids_k[np.argmax(np.abs(wv))])
            rem = [k for k in fids_k if k != kbig]
            survives = (any(w[int(k)] >= SIDE for k in rem) and any(w[int(k)] <= -SIDE for k in rem))
            conflicted = bool(wv.max() >= W_HI and wv.min() <= W_LO and len(hi) >= 2 and len(lo) >= 2
                              and survives)
            res.update({"conflicted": conflicted, "n_hi": len(hi), "n_lo": len(lo),
                        "survives_remove_max": bool(survives)})
        else:
            res.update({"conflicted": False, "n_hi": None, "n_lo": None,
                        "survives_remove_max": None})
        rep["regions"][str(rid)] = res
        rows.append(res)
    elig = [r for r in rows if r["eligible"]]
    conf = [r for r in elig if r["conflicted"]]
    conf_groups_ok = all(len(r["groups"]) >= 2 for r in conf)
    decision = bool(len(conf) >= 4 and conf_groups_ok)
    rep["decision"] = {"n_regions": len(rows), "n_eligible": len(elig),
                       "n_conflicted": len(conf),
                       "conflicted_regions": [f"az{r['az_bin']}_el{r['el_bin']}" for r in conf],
                       "all_conflicted_have_2_groups": bool(conf_groups_ok),
                       "proceed_to_step2": decision}
    rep["wall_s"] = time.time() - t0
    print("eligible", len(elig), "conflicted", len(conf), "proceed", decision)
    for r in sorted(elig, key=lambda x: -float(np.abs(x["w_max"] - x["w_min"])))[:20]:
        print("region az%d el%d px%d frames%d groups%s w[%+.3f,%+.3f] group_means %s conflicted %s" % (
            r["az_bin"], r["el_bin"], r["n_px"], r["n_frames"], r["groups"],
            r["w_max"], r["w_min"], {k: round(v, 3) for k, v in r["group_means"].items()},
            r["conflicted"]))
        print("   per frame", {k: round(v, 3) for k, v in r["per_frame_w"].items()}, flush=True)
    json.dump(rep, open(os.path.join(OUT, f"step1_{args.tag}.json"), "w"), indent=2)
    print(json.dumps(rep["decision"], indent=1))
    print("wall %.1f s" % rep["wall_s"])
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
