"""§4.61 fixed-direction step selection on the u160 checkpoint.

The §4.60 near-lamp update direction is recovered from the saved original and
candidate lights; one scalar multiplies it.  The scalar is selected on the 16
build training views rendered natively at 256^2 (the mid-correction render
resolution), seed 0, 16 spp: the foreground linear luminance SSE with the
lamp-core and 15 px ring SSE constraints.  The candidate light is saved; the
validation at two paired seeds is run separately.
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
ORIG = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
CAND60 = r"D:/projPaperNew/results/teapot_mid_corr_60/teapot_light_midcorr.pt"
OUT = r"D:/projPaperNew/results/teapot_mid_step_61"
POSITIONS = [4, 15, 26, 37]
SPP = 16
SEED = 0
C0 = 0.28209479177387814
S60 = 17.427169002384236
ALPHAS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
RING_PX = 15
CORE_THR = 20.0
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-gradient", action="store_true",
                    help="re-run the 16-view gradient to measure its wall clock "
                         "and check its cosine with the recovered direction")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters import gs_env_op
    t0 = time.time()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"; cfg.load_step = 2159
    cfg.pipeline.datamanager.camera_res_scale_factor = 0.5
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    gs = env.gs_env
    near = (gs.centers.norm(dim=1) < 1.2).cpu()
    n_near = int(near.sum())
    lk0 = torch.load(ORIG, map_location="cpu", weights_only=False)
    lk1 = torch.load(CAND60, map_location="cpu", weights_only=False)
    sh_orig = lk0["sh"].float()
    assert sh_orig.shape == gs.sh.shape, (sh_orig.shape, gs.sh.shape)
    drift = float((sh_orig.cuda() - gs.sh.detach()).abs().max())
    print("saved-original vs loaded sh max diff", drift, flush=True)
    d = (lk1["sh"].float()[near] - sh_orig[near]) / S60
    print("direction near norm", float(d.norm()), "n", n_near, flush=True)
    e0 = torch.clamp(0.5 + C0 * sh_orig, min=0)[:, 0, :]
    e_mean = float(e0[near].mean())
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

    def view_data(j):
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
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        return sensor, obs, (m > 127)

    def sh_for(alpha):
        s = alpha * e_mean * np.sqrt(n_near * 3) / C0
        sh = sh_orig.clone()
        sh[near] = sh[near] + s * d
        return sh, s

    def render_losses(sh):
        gs.sh.data = sh.cuda()
        fg = []; core = []; ring = []
        for j in views:
            sensor, obs, mask = view_data(j)
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=SEED, params=pipeline.params)
            rgb = np.asarray(img, dtype=np.float32)[..., :3]
            lum = rgb.astype(np.float64) @ W_LUM
            ol = obs[..., :3].astype(np.float64) @ W_LUM
            fg.append(float(((lum - ol)[mask] ** 2).mean()))
            bg = (mask == False) & (ndimage.distance_transform_edt(mask == False) > 2)
            lamp = bg & (ol > CORE_THR)
            if lamp.any():
                core.append(float(((lum - ol)[lamp] ** 2).mean()))
                rings = (cv2.dilate(lamp.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~lamp
                if rings.any():
                    ring.append(float(((lum - ol)[rings] ** 2).mean()))
        return float(np.mean(fg)), (float(np.mean(core)) if core else None), (float(np.mean(ring)) if ring else None)

    # ---- optional: measured gradient wall clock (deployment cost) and its
    # cosine with the recovered §4.60 direction
    grad_info = None
    if args.time_gradient:
        gs.sh.requires_grad_(True)
        if gs_env_op.LIGHT_GRAD["buf"] is not None:
            gs_env_op.LIGHT_GRAD["buf"].zero_()
        tg = time.time()
        for j in views:
            sensor, obs, mask = view_data(j)
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=SEED, params=pipeline.params)
            rgb = img[..., :3]
            lum = rgb[..., 0] * W_LUM[0] + rgb[..., 1] * W_LUM[1] + rgb[..., 2] * W_LUM[2]
            obs_t = mi.TensorXf(obs[..., :3].astype(np.float32))
            ol = obs_t[..., 0] * W_LUM[0] + obs_t[..., 1] * W_LUM[1] + obs_t[..., 2] * W_LUM[2]
            m = mi.TensorXf(mask.astype(np.float32))
            dd = lum - ol
            dr.backward(dr.sum(dd * dd * m) / dr.sum(m))
        buf = gs_env_op.LIGHT_GRAD["buf"]
        g_near = buf[near.to(buf.device)][:, 0, :].detach().clone().cpu()
        gs.sh.requires_grad_(False)
        d3 = d[:, 0, :]
        assert d3.shape == g_near.shape, (d3.shape, g_near.shape)
        gd = -g_near / max(float(g_near.norm()), 1e-30)
        cos = float((gd * d3).sum()) / max(float(d3.norm()), 1e-30)
        grad_info = {"wall_s": time.time() - tg, "grad_norm": float(g_near.norm()),
                     "cos_with_recovered": cos}
        print("gradient timing", json.dumps(grad_info), flush=True)
        gs.sh.data = sh_orig.cuda()

    t_sel0 = time.time()
    rows = {}
    base_fg = base_core = base_ring = None
    # Pre-clamp emission check: the locked rule is on e = 0.5 + C0 sh, not on
    # the clamped emission.  The original light itself carries six near rows at
    # -6.0e-8 (float32 zero); NEG_TOL separates those from genuine negatives
    # (alpha = 0.10 gives three rows at -2.296).
    NEG_TOL = 1e-6
    for a in ALPHAS:
        sh, s = sh_for(a)
        raw_min = float((0.5 + C0 * sh[near]).min())
        if raw_min < -NEG_TOL:
            print("alpha", a, "non-negative violated; raw min", raw_min, flush=True)
            rows[str(a)] = {"alpha": a, "s": s, "raw_min": raw_min,
                            "rejected_nonnegative": True}
            continue
        fg, core, ring = render_losses(sh)
        if a == 0.0:
            base_fg, base_core, base_ring = fg, core, ring
        rows[str(a)] = {"alpha": a, "s": s, "raw_min": raw_min, "fg": fg, "core": core, "ring": ring,
                        "fg_delta_pct": (100 * (fg - base_fg) / base_fg) if base_fg else None}
        print("alpha", a, "s", round(s, 3), "raw_min", "%.4f" % raw_min, "fg", round(fg, 6),
              "core", None if core is None else round(core, 6),
              "ring", None if ring is None else round(ring, 6), flush=True)
    # selection: min fg with core/ring not increasing
    feasible = [r for k, r in rows.items()
                if not r.get("rejected_nonnegative") and r["alpha"] > 0
                and (r["core"] is None or base_core is None or r["core"] <= base_core + 1e-12)
                and (r["ring"] is None or base_ring is None or r["ring"] <= base_ring + 1e-12)]
    best = min(feasible, key=lambda r: r["fg"]) if feasible else None
    print("best", None if best is None else best["alpha"], flush=True)
    rep = {"direction_norm": float(d.norm()), "n_near": n_near, "e_mean": e_mean,
           "alphas": rows, "base": {"fg": base_fg, "core": base_core, "ring": base_ring},
           "best_alpha": None if best is None else best["alpha"],
           "gradient": grad_info,
           "wall_s_step_selection": time.time() - t_sel0,
           "wall_s_total": time.time() - t0}
    cand = None
    if best is not None:
        sh, s = sh_for(best["alpha"])
        out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lk0.items()}
        out["sh"] = sh
        meta = dict(lk0.get("meta") or {})
        meta.update({"rule": "mid_step_61", "radius": 1.5, "alpha_emission": best["alpha"],
                     "step_sh": float(s), "s60": S60,
                     "source": "u160 fixed near direction, step selected on native training foreground"})
        out["meta"] = meta
        torch.save(out, os.path.join(OUT, "teapot_light_midstep.pt"))
        cand = {"alpha": best["alpha"], "s": float(s), "fg_delta_pct": best["fg_delta_pct"]}
    rep["candidate"] = cand
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, "step.json"), "w"), indent=2)
    print(json.dumps({"best_alpha": rep["best_alpha"], "candidate": cand, "wall_s": rep["wall_s"]}, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
