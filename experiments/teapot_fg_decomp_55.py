"""§4.55 foreground-error decomposition: near-lamp vs refitted shell.

For one light (the original-build control or the bounded candidate), on fixed
validation frames, at the same foreground surface points and the same fixed
cosine-hemisphere directions, evaluate the GS light query with the arm's own
transmittance and accumulate the emitted radiance separately for the near
group and the shell.  The diffuse direct prediction is albedo x mean(L), and
the full renderer image is also saved so the near+shell sum can be checked
against the complete render difference.

Groups:
  control (teapot_light_original.pt): near = |center| < 1.2 (the 51 near),
  shell = the other 4,557.
  candidate (teapot_light_bounded.pt): near = the 63 local Gaussians
  (index >= meta n_shell), shell = the 4,557 shell.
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
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
       "sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_fg_decomp_55"
POSITIONS = [4, 15, 26, 37]
NDIR = 64
STRIDE = 3
SPP = 64
SEED = 0
C0 = 0.28209479177387814


def fibonacci_cosine(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    r = np.sqrt(i / n)
    phi = i * (np.pi * (3 - np.sqrt(5)))
    z = np.sqrt(np.clip(1 - i / n, 0, 1))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def query_split(gs, o, d, index, cfg, is_near, chunk=8192):
    """Full GS query with separate near/shell accumulated radiance (own beta)."""
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    dev = gs.centers.device
    o = o.to(dev).double(); d = d.to(dev).double()
    centers = gs.centers.double(); scales = gs.scales.double()
    quats = gs.quats.double(); opac = gs.opacities.double()
    e = torch.clamp(0.5 + C0 * gs.sh.double(), min=0)[:, 0, :]
    rotm = quat_to_matrix(quats)
    near_shell = torch.zeros((len(o), 6), dtype=torch.float64, device=dev)
    for st in range(0, len(o), chunk):
        en = min(st + chunk, len(o))
        oo, dd = o[st:en], d[st:en]
        idxs, mask, count, fb = index.select(oo, dd, cfg.candidate_k)
        if bool(fb.any()):
            raise RuntimeError("index fallback")
        m, k = idxs.shape
        cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
        o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
        sup = SupportSurface("sigma3", dtype=oo.dtype)
        th, valid = sup.hit(o_l, d_l); valid = valid & mask
        th = torch.where(valid, th, torch.full_like(th, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        tp = -b / torch.clamp(a, min=1e-30)
        pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
        al = torch.clamp(og * dens, max=cfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
        steps = max(1, min(cfg.max_depth, k))
        order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
        nv = valid.sum(1)
        beta = torch.ones(m, dtype=oo.dtype, device=dev); alive = nv > 0
        acc = torch.zeros((en - st, 6), dtype=oo.dtype, device=dev)
        for kk in range(steps):
            ok = order[:, kk]; sa = alive & (kk < nv)
            ak = al.gather(1, ok[:, None]).squeeze(1)
            w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
            gj = idxs.gather(1, ok[:, None]).squeeze(1)
            gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
            contrib = w[:, None] * e[gcl]
            nm = is_near[gcl] & (gj >= 0)
            contrib = torch.where((gj >= 0)[:, None], contrib, torch.zeros_like(contrib))
            acc[:, :3] += torch.where(nm[:, None], contrib, torch.zeros_like(contrib))
            acc[:, 3:] += torch.where(nm[:, None], torch.zeros_like(contrib), contrib)
            beta = torch.where(sa, beta * (1 - ak), beta)
            alive = sa & (beta > cfg.transmittance_cutoff)
        near_shell[st:en] = acc
    return near_shell[:, :3].float(), near_shell[:, 3:].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frames", default="0016,0041,0054,0091,0141,0004,0028,0066")
    args = ap.parse_args()
    frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    light = torch.load(args.light, map_location="cpu", weights_only=False)
    meta = light.get("meta", {})
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.load_step = 2319
    cfg.pipeline.gs_env_checkpoint = Path(args.light)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    sdf_shape = pipeline.sdf_object
    gs = env.gs_env; ix = env.gs_index; qc = env.gs_cfg
    if "n_shell" in meta:
        near = np.zeros(int(meta["n"]), bool); near[int(meta["n_shell"]):] = True
        near = torch.tensor(near, device="cuda")
    else:
        near = gs.centers.norm(dim=1) < 1.2
    print(f"[{args.tag}] step {step} light {args.light} near {int(near.sum())} of {len(near)}", flush=True)
    # albedo texture (base colour volume of the frozen object)
    ck = torch.load(str(cfg.load_dir / "step-000002319.ckpt"), map_location="cpu", weights_only=False)["pipeline"]
    alb_vol = np.asarray(ck["principled-bsdf.base_color.volume.data"], dtype=np.float32)[..., :3]
    tex = mi.load_dict({"type": "volume", "volume": {"type": "gridvolume", "data": mi.TensorXf(alb_vol)}})
    alb_bsdf = mi.load_dict({"type": "diffuse", "reflectance": tex})
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    jmap = {}
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        for p in POSITIONS:
            jmap[Path(files[js[p]]).stem] = js[p]
    os.makedirs(OUT, exist_ok=True)
    dirs_local = torch.tensor(fibonacci_cosine(NDIR), dtype=torch.float64, device="cuda")
    rep = {"tag": args.tag, "light": args.light, "ndir": NDIR, "stride": STRIDE,
           "frames": {}}
    for stem in frames:
        j = jmap[stem]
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
        sel = np.arange(len(ys))[::STRIDE]
        ys, xs = ys[sel], xs[sel]
        pos = mi.Point2f(((xs + .5) / W).astype(np.float32), ((ys + .5) / H).astype(np.float32))
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), pos, mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
        t = np.asarray(pi.t).reshape(-1)
        hit = np.isfinite(t) & (t > 0)
        si = sdf_shape.compute_surface_interaction(ray, pi.t)
        P = np.asarray(si.p).reshape(-1, 3); N = np.asarray(si.n).reshape(-1, 3)
        alb = np.asarray(alb_bsdf.eval_diffuse_reflectance(si)).reshape(-1, 3)
        hit = hit & np.isfinite(P).all(1) & np.isfinite(N).all(1)
        # world cosine directions around N (same set for both arms)
        nn = N[hit]
        up = np.where(np.abs(nn[:, 2:3]) < 0.999, np.array([0., 0., 1.]), np.array([1., 0., 0.]))
        t1 = np.cross(up, nn); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(nn, t1)
        dl = dirs_local.cpu().numpy()
        D = (dl[None, :, 0:1] * t1[:, None, :] + dl[None, :, 1:2] * t2[:, None, :]
             + dl[None, :, 2:3] * nn[:, None, :]).reshape(-1, 3).astype(np.float32)
        O = np.repeat(P[hit], NDIR, axis=0)
        # light frame (same mapping as the preflight)
        inv = env.world_transform().inverse()
        po = inv.transform_affine(mi.Point3f(*[O[:, c] for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[D[:, c] for c in range(3)]))
        p_gl = np.stack([np.asarray(po.z), np.asarray(po.x), np.asarray(po.y)], 1)
        p_gl = torch.tensor((p_gl * 2 - 1) * s, dtype=torch.float64, device="cuda")
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1)
        d_gl = torch.tensor(d_gl, dtype=torch.float64, device="cuda")
        d_gl = d_gl / d_gl.norm(dim=1, keepdim=True).clamp(min=1e-12)
        near_r, shell_r = query_split(gs, p_gl, d_gl, ix, qc, near)
        nr = near_r.cpu().numpy().reshape(-1, NDIR, 3)
        sh = shell_r.cpu().numpy().reshape(-1, NDIR, 3)
        # diffuse direct prediction: albedo * mean over cosine directions
        alb_h = alb[hit]
        pred_near = nr.mean(1) * alb_h
        pred_shell = sh.mean(1) * alb_h
        pred = pred_near + pred_shell
        # full render
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        rnd = prgb[ys[hit], xs[hit]]
        gt = obs[ys[hit], xs[hit]]
        out = {"ys": ys[hit], "xs": xs[hit], "obs": gt, "render": rnd,
               "pred_near": pred_near, "pred_shell": pred_shell, "pred": pred,
               "n_px": int(hit.sum())}
        np.savez(os.path.join(OUT, f"{args.tag}_{stem}.npz"), **out)
        rep["frames"][stem] = {"n_px": int(hit.sum()),
                               "pred_mean": float(pred.mean()), "obs_mean": float(gt.mean()),
                               "render_mean": float(rnd.mean())}
        print(stem, "px", int(hit.sum()), "pred", round(float(pred.mean()), 4),
              "render", round(float(rnd.mean()), 4), "obs", round(float(gt.mean()), 4), flush=True)
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
