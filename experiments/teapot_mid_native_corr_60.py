"""§4.60 mid-training native foreground correction on the u160 checkpoint.

Fix the u160 object, the 51 near-lamp geometry and the background shell; use
the 16 build views at the training resolution (camera_res_scale_factor 0.5)
and the formal Mitsuba integrator.  The foreground loss is the linear
luminance SSE against the training observation on the object mask.

1. Native gradient of the foreground SSE w.r.t. the 51 near SH rows through
   the renderer (GSOp LIGHT_GRAD);
2. paired finite difference along the normalised descent direction (the
   emission change 1%) to verify the direction;
3. one candidate at the same small step; the training losses recorded.

Outputs the near gradient, the FD comparison, the candidate light and the
wall clock.  No object training; no test views.
"""
import argparse, json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("GS_MAX_DEPTH", "2")
os.environ.setdefault("GS_QUERY_CHUNK", "8192")
os.environ.setdefault("GS_CANDIDATE_K", "64")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u160/"
       "sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_mid_corr_60"
POSITIONS = [4, 15, 26, 37]
SPP = 16
SEED = 0
C0 = 0.28209479177387814


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.01, help="candidate emission fraction")
    ap.add_argument("--fd-only", action="store_true")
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
    gs = env.gs_env; gs.sh.requires_grad_(True)
    near = gs.centers.norm(dim=1) < 1.2
    n_near = int(near.sum())
    e0 = torch.clamp(0.5 + C0 * gs.sh.detach(), min=0)[:, 0, :]
    e_near_mean = float(e0[near].mean())
    print(f"step {step} near {n_near} e_mean {e_near_mean:.3f}", flush=True)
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
    print("views", [files[j] for j in views], flush=True)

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

    def loss_for(j, sh_override=None):
        sensor, obs, mask = view_data(j)
        if sh_override is not None:
            gs.sh.data = sh_override
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        rgb = img[..., :3]
        lum = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
        obs_t = mi.TensorXf(obs[..., :3].astype(np.float32))
        ol = obs_t[..., 0] * 0.2126 + obs_t[..., 1] * 0.7152 + obs_t[..., 2] * 0.0722
        m = mi.TensorXf(mask.astype(np.float32))
        d = lum - ol
        return dr.sum(d * d * m) / dr.sum(m)

    # ---- native gradient over the 16 build views
    if gs_env_op.LIGHT_GRAD["buf"] is not None:
        gs_env_op.LIGHT_GRAD["buf"].zero_()
    losses = []
    for j in views:
        loss = loss_for(j)
        losses.append(float(np.array(dr.detach(loss)).ravel()[0]))
        dr.backward(loss)
        print("grad view", files[j], "loss", round(losses[-1], 6), flush=True)
    buf = gs_env_op.LIGHT_GRAD["buf"]
    assert buf is not None
    g_near = buf[near][:, 0, :].detach().clone()  # (51,3)
    g_norm = float(g_near.norm())
    loss0 = float(np.mean(losses))
    print("gradient near norm", g_norm, "loss0 mean", loss0, flush=True)
    # ---- FD along the descent direction (emission change alpha_fd = 1%)
    d_dir = -g_near / max(g_norm, 1e-30)
    alpha_fd = 0.01
    s_fd = alpha_fd * e_near_mean * np.sqrt(n_near * 3) / C0
    sh_base = gs.sh.detach().clone()
    def with_step(s):
        sh = sh_base.clone()
        sh[near] = sh[near] + s * d_dir[:, None, :]
        return sh
    gs.sh.requires_grad_(False)
    fd = {}
    for tag, s in (("plus", s_fd), ("minus", -s_fd)):
        ls = []
        sh = with_step(s)
        for j in views:
            ls.append(float(np.array(dr.detach(loss_for(j, sh))).ravel()[0]))
        fd[tag] = float(np.mean(ls))
        print("fd", tag, fd[tag], flush=True)
    predicted = float((-g_near * (s_fd * d_dir)).sum()) / len(views)  # mean per-view loss change
    actual = (fd["plus"] - fd["minus"]) / 2.0
    print("FD predicted", predicted, "actual", actual, "ratio", actual / predicted if predicted else None, flush=True)
    # ---- candidate at the requested step
    cand = None
    if not args.fd_only:
        s_c = args.alpha * e_near_mean * np.sqrt(n_near * 3) / C0
        sh_c = with_step(s_c)
        cand_losses = [float(np.array(dr.detach(loss_for(j, sh_c))).ravel()[0]) for j in views]
        cand = {"alpha": args.alpha, "step_sh": s_c, "loss_mean": float(np.mean(cand_losses)),
                "loss0_mean": loss0, "delta_pct": 100 * (np.mean(cand_losses) - loss0) / loss0}
        print("candidate", json.dumps(cand), flush=True)
        # save the light
        LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
        lk = torch.load(LIGHT, map_location="cpu", weights_only=False)
        lsh = lk["sh"].clone()
        near_cpu = near.cpu()
        lsh[near_cpu] = sh_c[near].cpu().float()
        out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lk.items()}
        out["sh"] = lsh
        meta = dict(lk.get("meta") or {})
        meta.update({"rule": "mid_corr_60", "radius": 1.5, "alpha_emission": args.alpha,
                     "step_sh": float(s_c), "near_norm": g_norm,
                     "source": "u160 native foreground-SSE gradient, 16 build views"})
        out["meta"] = meta
        torch.save(out, os.path.join(OUT, "teapot_light_midcorr.pt"))
    rep = {"step": int(step), "n_views": len(views), "views": [files[j] for j in views],
           "near": n_near, "e_near_mean": e_near_mean, "spp": SPP, "seed": SEED,
           "grad_near_norm": g_norm, "loss0_mean": loss0,
           "losses": losses, "fd": {"alpha": alpha_fd, "s": s_fd, "plus": fd["plus"],
                                     "minus": fd["minus"], "predicted": predicted, "actual": actual,
                                     "ratio": (actual / predicted if predicted else None)},
           "candidate": cand,
           "wall_s": time.time() - t0}
    json.dump(rep, open(os.path.join(OUT, "midcorr.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("grad_near_norm", "loss0_mean", "fd", "candidate", "wall_s")},
                     indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
