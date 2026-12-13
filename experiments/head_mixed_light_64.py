"""§4.64 mixed-light diagnostics: lamp-face rays vs the rest (Head).

Each frozen Head object is rendered in its native host with BOTH capture
lights installed.  A query ray is classified by whether, from its actual
origin in the emitter's canonical GL frame, it crosses the locked lamp-face
ellipse (the §4.49 support).  Four modes:

  base       all rays      -> GS
  full       all rays      -> NeRF
  lamp_nerf  lamp-face     -> NeRF, rest -> GS
  rest_nerf  lamp-face     -> GS,   rest -> NeRF
  shellgs    lamp-face     -> 0,    rest -> GS      (§4.72 lamp isolation)

Renders: 16 internal training-side frames, 512^2, 64 spp, seeds 1 and 2,
foreground sRGB PSNR/MAE and the linear foreground SSE.  Frame 0004 (both
seeds, all four modes) also saves the per-pixel linear foreground luminance
for the additivity check.

Host choices: GS object -> the GS pipeline with the NeRF endpoint model state
transplanted; NeRF object -> the NeRF pipeline with gs_env_checkpoint set.
The §4.49 ellipse-boundary query patch is applied to the GS light in both.
"""
import argparse, importlib, json, os, sys, time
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
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
NERF_ARM_CKPT = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
OUT = r"D:/projPaperNew/results/head_mixed_light_64"
POSITIONS = [4, 15, 26, 37]
SPP = 64
SEEDS = (1, 2)
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
MIX = {"mode": "base", "inside_fn": None, "stats": {"lamp": 0, "all": 0}}

# ---- ellipse support (light meta, canonical GL frame)
_ck = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)["meta"]
_cen = np.array(_ck["boundary_center"], np.float64)
_u = np.array(_ck["boundary_u"], np.float64); _u = _u / np.linalg.norm(_u)
_a, _b, _phi = float(_ck["a"]), float(_ck["b"]), float(_ck["phi"])
_tmp = np.array([0.0, 0.0, 1.0]) if abs(_u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
_e1 = np.cross(_u, _tmp); _e1 /= np.linalg.norm(_e1); _e2 = np.cross(_u, _e1)
_f1 = np.cos(_phi) * _e1 + np.sin(_phi) * _e2
_f2 = -np.sin(_phi) * _e1 + np.cos(_phi) * _e2


def inside_np(P, D):
    du = D @ _u
    denom = np.where(np.abs(du) > 1e-9, du, 1e-9)
    t = ((_cen[None, :] - P) @ _u) / denom
    X = P + t[:, None] * D - _cen[None, :]
    U = X @ _f1; V = X @ _f2
    return (du > 1e-6) & (t > 0) & ((U / _a) ** 2 + (V / _b) ** 2 <= 1.0)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    phi = i * (np.pi * (3 - np.sqrt(5)))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


NPROBE = 4096


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def install_mixed_eval():
    import drjit as dr
    import mitsuba as mi
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    orig_gs = VonMisesFisherEmitter.eval
    MIX["orig_gs"] = orig_gs

    def mix_eval(self, si, active=True):
        mode = MIX["mode"]
        if mode in ("gs", "base"):
            return orig_gs(self, si, active)
        if mode in ("nerf", "full"):
            return NeRFEmitter.eval(self, si, active)
        if self.gs_env is None:
            return NeRFEmitter.eval(self, si, active)
        is_mask = hasattr(active, "IsDynamic")
        full_n = dr.width(si.p)
        if is_mask:
            idx_all = dr.compress(active)
            if dr.width(idx_all) == 0:
                return mi.Color3f(0.0)
            p_w = dr.gather(mi.Point3f, si.p, idx_all)
            w_w = dr.gather(mi.Vector3f, si.wi, idx_all)
            n_all = dr.width(idx_all)
        else:
            idx_all = None
            p_w = si.p; w_w = si.wi; n_all = full_n
        inv = self.world_transform().inverse()
        p_c = inv.transform_affine(p_w); d_c = inv.transform_affine(-w_w)
        s = self.gs_scale
        ox = (p_c.x * 2.0 - 1.0) * s; oy = (p_c.y * 2.0 - 1.0) * s; oz = (p_c.z * 2.0 - 1.0) * s
        P = np.stack([np.asarray(oz), np.asarray(ox), np.asarray(oy)], 1).astype(np.float64)
        D = np.stack([np.asarray(d_c.z), np.asarray(d_c.x), np.asarray(d_c.y)], 1).astype(np.float64)
        ins = inside_np(P, D)
        MIX["stats"]["lamp"] += int(ins.sum()); MIX["stats"]["all"] += int(n_all)
        col = dr.zeros(mi.Color3f, n_all)
        for sel, is_lamp in ((ins, True), (~ins, False)):
            idx = dr.compress(mi.Bool(sel))
            if dr.width(idx) == 0:
                continue
            si_s = mi.SurfaceInteraction3f()
            si_s.p = dr.gather(mi.Point3f, p_w, idx)
            si_s.wi = dr.gather(mi.Vector3f, w_w, idx)
            if mode == "shellgs":
                # §4.72: shell-only under the GS light (lamp-face rays zeroed),
                # so L_gs = base - shellgs isolates the lamp contribution.
                if is_lamp:
                    continue
                L = orig_gs(self, si_s, True)
            else:
                use_nerf = (mode == "lamp_nerf") == is_lamp
                L = NeRFEmitter.eval(self, si_s, True) if use_nerf else orig_gs(self, si_s, True)
            dr.scatter(col, L, idx)
        if idx_all is None:
            return col
        full = dr.zeros(mi.Color3f, full_n)
        dr.scatter(full, col, idx_all)
        return full

    VonMisesFisherEmitter.eval = mix_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=["gs", "nerf"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--modes", default="base,full,lamp_nerf,rest_nerf")
    ap.add_argument("--frames", default="", help="comma list of stems; default all 16")
    ap.add_argument("--lin-frames", default="0004",
                    help="comma list of stems whose per-pixel linear maps are saved")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--eval-probe", action="store_true")
    args = ap.parse_args()
    modes = [m for m in args.modes.split(",") if m]
    seeds = tuple(int(s) for s in args.seeds.split(",") if s)
    want_frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    lin_frames = {x.strip() for x in args.lin_frames.split(",") if x.strip()}
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    # §4.49 GS-light entry patch (applied before the pipeline is built)
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa: F401
    print(f"[{args.tag}] boundary query patch applied", flush=True)
    install_mixed_eval()
    cfg = yaml.load(open(CFG[args.host], encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG[args.host])) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)   # both lights present in both hosts
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    if args.host == "gs":
        ck = torch.load(NERF_ARM_CKPT, map_location="cpu", weights_only=False)["pipeline"]
        sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
        pipeline.model.load_state_dict(sd, strict=True)
        p = pipeline.params
        for k in ("vmf.position", "vmf.std", "vmf.weight"):
            if k in ck and k in p:
                cur = p[k]; t = ck[k].float()
                try:
                    p[k] = mi.TensorXf(t.numpy()) if isinstance(cur, mi.TensorXf) else mi.Float(t.numpy())
                except Exception as e:
                    print("vmf copy failed", k, repr(e), flush=True)
        p.update()
        print("[%s] NeRF endpoint model transplanted" % args.tag, flush=True)
    print(f"[{args.tag}] host {args.host} step {step} scene_scale {pipeline.scene_scale} "
          f"gs_env {'set' if getattr(env, 'gs_env', None) is not None else 'none'}", flush=True)
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        frames += [(g, j) for j in js if j in val]
    if want_frames:
        frames = [(g, j) for g, j in frames if files[j][:-4] in want_frames]
    print("frames", [(g, files[j]) for g, j in frames], flush=True)
    if args.eval_probe:
        g0, j0 = frames[0]
        sensor0 = dm.mi_train_sensor_generator(j0)
        b0 = dm.cached_train[j0]
        idx0 = int(b0.get("image_idx", j0))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx0); rot.apply_mi_sensor(sensor0, idx0)
        u = fib_sphere(NPROBE); P = 0.5 + 1.2 * u
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(P[:, 0].astype(np.float32), P[:, 1].astype(np.float32), P[:, 2].astype(np.float32))
        si.wi = mi.Vector3f((-u[:, 0]).astype(np.float32), (-u[:, 1]).astype(np.float32), (-u[:, 2]).astype(np.float32))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(NPROBE, np.float32)))
        from emitters.nerf import NeRFEmitter as _NE
        _orig = MIX["orig_gs"]
        _g1 = np.asarray(_orig(env, si, True), dtype=np.float64).reshape(NPROBE, 3)
        print("triplet GS before mean %.4f" % float(_g1.mean()), flush=True)
        _n1 = np.asarray(_NE.eval(env, si, True), dtype=np.float64).reshape(NPROBE, 3)
        print("triplet NeRF middle mean %.4f" % float(_n1.mean()), flush=True)
        _g2 = np.asarray(_orig(env, si, True), dtype=np.float64).reshape(NPROBE, 3)
        print("triplet GS after mean %.4f gs_env_is_none %s" % (float(_g2.mean()), env.gs_env is None), flush=True)
        for mode in modes:
            MIX["mode"] = mode
            MIX["stats"] = {"lamp": 0, "all": 0}
            rad = np.asarray(env.eval(si), dtype=np.float64).reshape(NPROBE, 3)
            print("evalprobe %-10s mean %.4f max %.3f nan %d lamp_frac %.4f" % (
                mode, float(np.nanmean(rad)), float(np.nanmax(rad)), int(np.isnan(rad).sum()),
                MIX["stats"]["lamp"] / max(MIX["stats"]["all"], 1)), flush=True)
        from emitters.nerf import NeRFEmitter
        orig = MIX["orig_gs"]
        A = np.asarray(orig(env, si, True), dtype=np.float64).reshape(NPROBE, 3)
        idx = mi.UInt32(np.arange(0, NPROBE, 64))
        si_s = mi.SurfaceInteraction3f()
        si_s.p = dr.gather(mi.Point3f, si.p, idx)
        si_s.wi = dr.gather(mi.Vector3f, si.wi, idx)
        B = np.asarray(orig(env, si_s, True), dtype=np.float64).reshape(-1, 3)
        print("subset GS: full mean %.4f subset mean %.4f maxdiff %.4g" % (
            float(A.mean()), float(B.mean()), float(np.abs(B - A[np.arange(0, NPROBE, 64)]).max())), flush=True)
        C = np.asarray(NeRFEmitter.eval(env, si, True), dtype=np.float64).reshape(NPROBE, 3)
        D = np.asarray(NeRFEmitter.eval(env, si_s, True), dtype=np.float64).reshape(-1, 3)
        print("subset NeRF: full mean %.4f subset mean %.4f maxdiff %.4g" % (
            float(C.mean()), float(D.mean()), float(np.abs(D - C[np.arange(0, NPROBE, 64)]).max())), flush=True)
        print("DONE", flush=True)
        return
    rep = {"tag": args.tag, "host": args.host, "step": int(step), "spp": SPP, "seeds": list(seeds),
           "modes": modes, "frames": {}}
    stem_out = os.path.join(OUT, f"linear_{args.tag}.npz")
    lin = {}
    for g, j in frames:
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        if rot is not None:
            rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"missing mask {pth.stem}")
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        obs_lum = obs[..., :3].astype(np.float64) @ W_LUM
        if pth.stem in lin_frames:
            lin.setdefault(f"obs_{pth.stem}", obs_lum[mask].astype(np.float32))
            lin.setdefault(f"mask_{pth.stem}", mask.astype(np.uint8))
        rec = {"group": g, "file": pth.name, "n_px": int(mask.sum()), "modes": {}}
        for mode in modes:
            MIX["mode"] = mode
            MIX["stats"] = {"lamp": 0, "all": 0}
            rec["modes"][mode] = {"seeds": {}}
            for s in seeds:
                img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                       power_of_two=False, seed=s, params=pipeline.params)
                prgb = np.asarray(img, dtype=np.float32)[..., :3]
                if prgb.shape[:2] != (H, W):
                    prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
                lum = prgb.astype(np.float64) @ W_LUM
                d = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
                sse = float(((lum - obs_lum)[mask] ** 2).mean())
                rec["modes"][mode]["seeds"][str(s)] = {
                    "fg_psnr": float(10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))),
                    "fg_mae": float(np.mean(np.abs(d))), "fg_sse_linear": sse}
                if pth.stem in lin_frames:
                    key = f"{mode}_s{s}_{pth.stem}"
                    lin[key] = (lum[mask]).astype(np.float32)
                    if pth.stem == "0004":
                        lin[f"{mode}_s{s}"] = lin[key]
            rec["modes"][mode]["lamp_frac"] = (MIX["stats"]["lamp"] / max(MIX["stats"]["all"], 1))
        rep["frames"][pth.stem] = rec
        print(pth.stem, "group", g, {m: round(rec["modes"][m]["seeds"]["1"]["fg_psnr"], 2) for m in modes},
              "lamp_frac", round(rec["modes"]["lamp_nerf"]["lamp_frac"], 4), flush=True)
    if lin:
        np.savez_compressed(stem_out, **lin)
        print("saved", stem_out, flush=True)
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, f"{args.tag}.json"), "w"), indent=2)
    print("wall %.1f s" % rep["wall_s"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
