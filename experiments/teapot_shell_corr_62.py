"""§4.62 step 2: one cross-pose-shared low-frequency shell brightness correction.

Freeze the 51 near lamps, the shell geometry, the Gaussian count and the query
configuration.  The 4,557 shell rows get one angular factor from real SH up to
l = 2 (8 non-constant functions), shifted to emission-weighted zero mean so the
shell's total emitted luminance is preserved and each row keeps its chroma.

Direction: the native foreground gradient over the 16 build views (16 spp,
seed 0, GSOp.LIGHT_GRAD), projected onto the 8 coefficients and preconditioned
by the emission-weighted Gram (steepest descent per unit factor RMS rho).
Steps: rho in {0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15}; emission must
stay non-negative.  Selection on the same 16 build views: foreground SSE, with
training-background, lamp-core (>20) and 15 px ring SSE not increasing; one
candidate at the feasible rho with the smallest foreground SSE.  The candidate
is written into the existing SH emission coefficient; the query path is
unchanged.
"""
import json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage
import scipy.special as sps

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("GS_MAX_DEPTH", "2")
os.environ.setdefault("GS_QUERY_CHUNK", "8192")
os.environ.setdefault("GS_CANDIDATE_K", "64")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u160/"
       "sdf-nerfacto/v1/eval_config.yml")
ORIG = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_shell_corr_62"
POSITIONS = [4, 15, 26, 37]
SPP, SEED = 16, 0
C0 = 0.28209479177387814
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
RING_PX, CORE_THR = 15, 20.0
RHOS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15]


def real_sh(u):
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    return np.stack([
        np.sqrt(3 / (4 * np.pi)) * y,
        np.sqrt(3 / (4 * np.pi)) * z,
        np.sqrt(3 / (4 * np.pi)) * x,
        np.sqrt(15 / (4 * np.pi)) * x * y,
        np.sqrt(15 / (4 * np.pi)) * y * z,
        np.sqrt(5 / (16 * np.pi)) * (3 * z * z - 1),
        np.sqrt(15 / (4 * np.pi)) * x * z,
        np.sqrt(15 / (16 * np.pi)) * (x * x - y * y),
    ], 1)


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
    centers = gs.centers.detach().cpu()
    near = (centers.norm(dim=1) < 1.2)
    shell = ~near
    n_shell = int(shell.sum()); n_near = int(near.sum())
    lk0 = torch.load(ORIG, map_location="cpu", weights_only=False)
    sh0 = lk0["sh"].float()
    assert sh0.shape == gs.sh.shape, (sh0.shape, gs.sh.shape)
    e0 = torch.clamp(0.5 + C0 * sh0, min=0)[:, 0, :].double().numpy()  # (N,3)
    u = (centers[shell] / centers[shell].norm(dim=1, keepdim=True)).double().numpy()
    B = real_sh(u)                                   # (n_shell, 8)
    w = (e0[shell.numpy()] @ W_LUM)                  # (n_shell,)
    W = w.sum()
    Bm = (w @ B) / W
    Bc = B - Bm[None, :]
    G = (Bc * w[:, None]).T @ Bc / W                 # (8,8)
    print("shell", n_shell, "near", n_near, "W", float(W), "G cond", float(np.linalg.cond(G)), flush=True)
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

    # ---- precompute frames (rotated sensors, observations, masks)
    frames = []
    for j in views:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, Wd = obs.shape[:2]
        p = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(p.parent.parent / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None:
            m = np.zeros((H, Wd), np.uint8)
        if m.shape[:2] != (H, Wd):
            m = cv2.resize(m, (Wd, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        ol = obs[..., :3].astype(np.float64) @ W_LUM
        bg = (~mask) & (ndimage.distance_transform_edt(~mask) > 2)
        core = bg & (ol > CORE_THR)
        ring = np.zeros_like(core)
        if core.any():
            ring = (cv2.dilate(core.astype(np.uint8), np.ones((2 * RING_PX + 1,) * 2, np.uint8)) > 0) & bg & ~core
        back = bg & ~core & ~ring
        frames.append({"j": j, "stem": p.stem, "sensor": sensor, "idx": idx, "obs": obs,
                       "mask": mask, "core": core, "ring": ring, "back": back, "ol": ol})
    print("frames ready", flush=True)

    def losses(sh):
        gs.sh.data = sh.cuda()
        fg = []; core_s = []; ring_s = []; back_s = []
        for f in frames:
            rot.apply_sdf_scene(scene, f["idx"])
            img = render_aggregate(scene, sensor=f["sensor"], spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=SEED, params=pipeline.params)
            rgb = np.asarray(img, dtype=np.float32)[..., :3]
            if rgb.shape[:2] != f["ol"].shape:
                rgb = cv2.resize(rgb, (f["ol"].shape[1], f["ol"].shape[0]), interpolation=cv2.INTER_AREA)
            lum = rgb.astype(np.float64) @ W_LUM
            d = lum - f["ol"]
            fg.append(float((d * d)[f["mask"]].mean()))
            if f["core"].any():
                core_s.append(float((d * d)[f["core"]].mean()))
            if f["ring"].any():
                ring_s.append(float((d * d)[f["ring"]].mean()))
            if f["back"].any():
                back_s.append(float((d * d)[f["back"]].mean()))
        return (float(np.mean(fg)), float(np.mean(core_s)) if core_s else None,
                float(np.mean(ring_s)) if ring_s else None, float(np.mean(back_s)) if back_s else None)

    # ---- native foreground gradient over the 16 views
    gs.sh.requires_grad_(True)
    if gs_env_op.LIGHT_GRAD["buf"] is not None:
        gs_env_op.LIGHT_GRAD["buf"].zero_()
    tg = time.time()
    for f in frames:
        rot.apply_sdf_scene(scene, f["idx"])
        img = render_aggregate(scene, sensor=f["sensor"], spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        rgb = img[..., :3]
        lum = rgb[..., 0] * W_LUM[0] + rgb[..., 1] * W_LUM[1] + rgb[..., 2] * W_LUM[2]
        obs_t = mi.TensorXf(f["obs"][..., :3].astype(np.float32))
        ol = obs_t[..., 0] * W_LUM[0] + obs_t[..., 1] * W_LUM[1] + obs_t[..., 2] * W_LUM[2]
        m = mi.TensorXf(f["mask"].astype(np.float32))
        d = lum - ol
        dr.backward(dr.sum(d * d * m) / dr.sum(m))
    buf = gs_env_op.LIGHT_GRAD["buf"]
    g_sh = buf[shell.to(buf.device)][:, 0, :].detach().clone().cpu().double().numpy()  # (n_shell,3)
    gs.sh.requires_grad_(False)
    g_wall = time.time() - tg
    e_shell = e0[shell.numpy()]  # (n_shell,3)
    dLdf = (g_sh * e_shell).sum(1) / C0
    g = Bc.T @ dLdf
    a_unit = np.linalg.solve(G, -g)
    scale = np.sqrt(float(a_unit @ G @ a_unit))
    a_unit = a_unit / max(scale, 1e-30)
    rms_check = float(np.sqrt(a_unit @ G @ a_unit))
    print("grad wall %.1f s  g %s  unit-rms %.6f" % (g_wall, np.round(g, 6), rms_check), flush=True)

    function = lambda rho: a_unit * rho
    rows = {}
    base = None
    for rho in RHOS:
        a = function(rho)
        f_i = 1.0 + Bc @ a
        f_min = float(f_i.min())
        if f_min <= 0:
            print("rho", rho, "non-positive factor", f_min, flush=True)
            rows[str(rho)] = {"rho": rho, "rejected_factor": True, "f_min": f_min}
            continue
        e_s = e_shell * f_i[:, None]
        sh = sh0.clone()
        shell_np = shell.numpy()
        live = e_shell.sum(1) > 0
        full_live = shell_np.copy(); full_live[shell_np] = live
        new_sh = (e_s - 0.5) / C0
        sh_np = sh.numpy()
        sh_np[full_live] = new_sh[live][:, None, :]
        sh = torch.from_numpy(sh_np)
        fg, core, ring, back = losses(sh)
        if rho == 0.0:
            base = (fg, core, ring, back)
        rows[str(rho)] = {"rho": rho, "a": a.tolist(), "f_min": f_min, "f_max": float(f_i.max()),
                          "fg": fg, "core": core, "ring": ring, "back": back,
                          "fg_delta_pct": (100 * (fg - base[0]) / base[0]) if base else None,
                          "shell_lum_ratio": float((w * f_i).sum() / W)}
        print("rho", rho, "f[%.4f,%.4f]" % (f_min, float(f_i.max())), "fg %.6f" % fg,
              "core", None if core is None else round(core, 4),
              "ring", None if ring is None else round(ring, 4),
              "back", None if back is None else round(back, 6), flush=True)
    feasible = []
    for k, r in rows.items():
        if r.get("rejected_factor") or r["rho"] == 0 or base is None:
            continue
        if ((base[1] is None or r["core"] is None or r["core"] <= base[1] + 1e-12)
                and (base[2] is None or r["ring"] is None or r["ring"] <= base[2] + 1e-12)
                and (base[3] is None or r["back"] is None or r["back"] <= base[3] + 1e-12)):
            feasible.append(r)
    best = min(feasible, key=lambda r: r["fg"]) if feasible else None
    print("best rho", None if best is None else best["rho"], flush=True)
    rep = {"step": int(step), "n_shell": n_shell, "n_near": n_near, "W": float(W),
           "basis": "real SH l<=2, emission-weighted zero mean", "rows": rows,
           "base": None if base is None else {"fg": base[0], "core": base[1], "ring": base[2], "back": base[3]},
           "grad_wall_s": g_wall, "best_rho": None if best is None else best["rho"],
           "wall_s_step_selection": time.time() - t0}
    cand = None
    if best is not None:
        a = function(best["rho"])
        f_i = 1.0 + Bc @ a
        e_s = e_shell * f_i[:, None]
        sh = sh0.clone()
        shell_np = shell.numpy(); live = e_shell.sum(1) > 0
        full_live = shell_np.copy(); full_live[shell_np] = live
        sh_np = sh.numpy(); sh_np[full_live] = ((e_s - 0.5) / C0)[live][:, None, :]
        sh = torch.from_numpy(sh_np)
        out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lk0.items()}
        out["sh"] = sh
        meta = dict(lk0.get("meta") or {})
        meta.update({"rule": "shell_corr_62", "radius": 1.5, "rho": best["rho"],
                     "a": list(map(float, a)),
                     "source": "u160 native foreground gradient, SH l<=2 shell factor, mean preserved"})
        out["meta"] = meta
        torch.save(out, os.path.join(OUT, "teapot_light_shell62.pt"))
        cand = {"rho": best["rho"], "fg": best["fg"], "fg_delta_pct": best["fg_delta_pct"],
                "core": best["core"], "ring": best["ring"], "back": best["back"]}
    rep["candidate"] = cand
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, "step2.json"), "w"), indent=2)
    print(json.dumps({"best_rho": rep["best_rho"], "candidate": cand,
                      "grad_wall_s": g_wall, "wall_s": rep["wall_s"]}, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
