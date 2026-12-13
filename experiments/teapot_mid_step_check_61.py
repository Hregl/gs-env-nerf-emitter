"""§4.61 diagnostic check (post-selection, not part of the selection rule).

1. Recompute the 16-view native gradient and its cosine with the recovered
   §4.60 direction (the step.json cosine field was invalid: (51,3) against
   (51,1,3) broadcast to (51,51,3)).
2. Render the same 16 build views at alpha = 0 and 0.01, seed 0, 16 spp, and
   report the lamp-core / ring observation and render luminance means, so the
   core-SSE constraint that rejected every alpha can be interpreted.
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
SPP, SEED = 16, 0
C0 = 0.28209479177387814
S60 = 17.427169002384236
CORE_THR, RING_PX = 20.0, 15
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def main():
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
    d = (lk1["sh"].float()[near] - sh_orig[near]) / S60
    d3 = d[:, 0, :]
    e_mean = float(torch.clamp(0.5 + C0 * sh_orig, min=0)[near].mean())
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
        return sensor, obs, (m > 127), p.stem

    # ---- gradient recomputation and cosine
    gs.sh.data = sh_orig.cuda()
    gs.sh.requires_grad_(True)
    if gs_env_op.LIGHT_GRAD["buf"] is not None:
        gs_env_op.LIGHT_GRAD["buf"].zero_()
    tg = time.time()
    for j in views:
        sensor, obs, mask, _ = view_data(j)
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
    g = buf[near.to(buf.device)][:, 0, :].detach().clone().cpu()
    gs.sh.requires_grad_(False)
    g_wall = time.time() - tg
    gnorm = float(g.norm())
    assert d3.shape == g.shape, (d3.shape, g.shape)
    gd = -g / max(gnorm, 1e-30)
    cos = float((gd * d3).sum() / max(float(d3.norm()), 1e-30))
    print("gradient wall %.1f s norm %.12f cos(recovered) %.6f" % (g_wall, gnorm, cos), flush=True)

    # ---- core/ring pixel means at alpha 0 and 0.01
    rows = {}
    for a in (0.0, 0.01):
        s = a * e_mean * np.sqrt(n_near * 3) / C0
        sh = sh_orig.clone(); sh[near] = sh[near] + s * d
        gs.sh.data = sh.cuda()
        per = {}
        for j in views:
            sensor, obs, mask, stem = view_data(j)
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=SEED, params=pipeline.params)
            rgb = np.asarray(img, dtype=np.float32)[..., :3]
            lum = rgb.astype(np.float64) @ W_LUM
            ol = obs[..., :3].astype(np.float64) @ W_LUM
            bg = (~mask) & (ndimage.distance_transform_edt(~mask) > 2)
            lamp = bg & (ol > CORE_THR)
            ring = np.zeros_like(lamp)
            if lamp.any():
                ring = (cv2.dilate(lamp.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~lamp
            rec = {"core_n": int(lamp.sum()), "ring_n": int(ring.sum())}
            for name, msk in (("core", lamp), ("ring", ring)):
                if msk.any():
                    rec[name + "_obs"] = float(ol[msk].mean())
                    rec[name + "_rnd"] = float(lum[msk].mean())
                    rec[name + "_sse"] = float(((lum - ol)[msk] ** 2).mean())
                else:
                    rec[name + "_obs"] = rec[name + "_rnd"] = rec[name + "_sse"] = None
            per[stem] = rec
        rows[str(a)] = per
        core_obs = [r["core_obs"] for r in per.values() if r["core_obs"] is not None]
        core_rnd = [r["core_rnd"] for r in per.values() if r["core_rnd"] is not None]
        ring_obs = [r["ring_obs"] for r in per.values() if r["ring_obs"] is not None]
        ring_rnd = [r["ring_rnd"] for r in per.values() if r["ring_rnd"] is not None]
        core_sse = [r["core_sse"] for r in per.values() if r["core_sse"] is not None]
        ring_sse = [r["ring_sse"] for r in per.values() if r["ring_sse"] is not None]
        print("alpha %.2f core obs %.3f rnd %.3f (rnd/obs %.3f) sse %.3f | ring obs %.3f rnd %.3f (rnd/obs %.3f) sse %.3f" % (
            a, np.mean(core_obs), np.mean(core_rnd), np.mean(core_rnd) / np.mean(core_obs),
            np.mean(core_sse), np.mean(ring_obs), np.mean(ring_rnd),
            np.mean(ring_rnd) / np.mean(ring_obs), np.mean(ring_sse)), flush=True)
    rep = {"gradient_wall_s": g_wall, "grad_norm": gnorm, "cos_recovered": cos,
           "direction_norm": float(d3.norm()), "alpha_means": rows,
           "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(OUT, "check.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
