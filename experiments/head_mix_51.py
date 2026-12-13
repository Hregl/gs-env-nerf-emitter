"""§5.1.2 native region-replacement attribution (diagnostic).

The frozen GS endpoint is rendered with the Q2 GS light as the base; in each
mode a radial region of the lamp plane is replaced by the NeRF capture light:

  base_q2    all rays Q2 GS
  full_nerf  all rays NeRF
  core_nerf  r < 0.9            -> NeRF, rest Q2
  edge_nerf  0.9 <= r < 1.3     -> NeRF, rest Q2
  out_nerf   1.0 <= r < 1.3     -> NeRF, rest Q2

Two frames, two seeds, 64 spp (debug level; the formal protocol is reserved
for a candidate in §5.1.6).
"""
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
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
GS_LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
NERF_ARM = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
OUT = r"D:/projPaperNew/results/head_support_51/mix"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
STEMS = ("0017", "0185")
SEEDS = (1, 2)
SPP = 64

_ck = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)["meta"]
_cen = np.array(_ck["boundary_center"], np.float64)
_u = np.array(_ck["boundary_u"], np.float64); _u = _u / np.linalg.norm(_u)
_a, _b, _phi = float(_ck["a"]), float(_ck["b"]), float(_ck["phi"])
_tmp = np.array([0., 0., 1.]) if abs(_u[2]) < 0.9 else np.array([1., 0., 0.])
_e1 = np.cross(_u, _tmp); _e1 /= np.linalg.norm(_e1); _e2 = np.cross(_u, _e1)
_f1 = np.cos(_phi) * _e1 + np.sin(_phi) * _e2
_f2 = -np.sin(_phi) * _e1 + np.cos(_phi) * _e2

MIX = {"mode": "base_q2", "orig": None, "stats": {"lamp": 0, "all": 0}}


def radial_np(P, D):
    du = D @ _u
    t = ((_cen[None] - P) @ _u) / np.where(np.abs(du) > 1e-9, du, 1e-9)
    X = P + t[:, None] * D - _cen[None]
    U = X @ _f1; V = X @ _f2
    pos = (du > 1e-6) & (t > 0)
    return np.where(pos, np.hypot(U / _a, V / _b), np.inf), pos


def install():
    import drjit as dr
    import mitsuba as mi
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    orig = VonMisesFisherEmitter.eval
    MIX["orig"] = orig

    def ev(self, si, active=True):
        mode = MIX["mode"]
        if mode == "base_q2":
            return orig(self, si, active)
        if mode == "full_nerf":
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
        P = np.stack([np.asarray((p_c.z * 2 - 1) * s), np.asarray((p_c.x * 2 - 1) * s),
                      np.asarray((p_c.y * 2 - 1) * s)], 1).astype(np.float64)
        D = np.stack([np.asarray(d_c.z), np.asarray(d_c.x), np.asarray(d_c.y)],
                     1).astype(np.float64)
        r, pos = radial_np(P, D)
        rr = np.where(pos, r, np.inf)
        if mode == "core_nerf":
            use = pos & (rr < 0.9)
        elif mode == "edge_nerf":
            use = pos & (rr >= 0.9) & (rr < 1.3)
        elif mode == "out_nerf":
            use = pos & (rr >= 1.0) & (rr < 1.3)
        else:
            use = np.zeros(n_all, bool)
        MIX["stats"]["lamp"] += int(use.sum()); MIX["stats"]["all"] += int(n_all)
        col = dr.zeros(mi.Color3f, n_all)
        for sel, is_nerf in ((use, True), (~use, False)):
            idx = dr.compress(mi.Bool(sel))
            if dr.width(idx) == 0:
                continue
            si_s = mi.SurfaceInteraction3f()
            si_s.p = dr.gather(mi.Point3f, p_w, idx)
            si_s.wi = dr.gather(mi.Vector3f, w_w, idx)
            L = NeRFEmitter.eval(self, si_s, True) if is_nerf else orig(self, si_s, True)
            dr.scatter(col, L, idx)
        if idx_all is None:
            return col
        full = dr.zeros(mi.Color3f, full_n)
        dr.scatter(full, col, idx_all)
        return full

    VonMisesFisherEmitter.eval = ev


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_q2_eval  # noqa: F401  Q2 baseline
    install()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment()
    dm = pipeline.datamanager; rot = pipeline.rotater
    ck = torch.load(NERF_ARM, map_location="cpu", weights_only=False)["pipeline"]
    sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
    pipeline.model.load_state_dict(sd, strict=True)
    p = pipeline.params
    for k in ("vmf.position", "vmf.std", "vmf.weight"):
        if k in ck and k in p:
            cur = p[k]; t = ck[k].float()
            try:
                p[k] = mi.TensorXf(t.numpy()) if isinstance(cur, mi.TensorXf) else mi.Float(t.numpy())
            except Exception:
                pass
    p.update()
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    jmap = {files[j][:-4]: j for j in range(len(files))}
    rep = {"step": int(step), "spp": SPP, "seeds": list(SEEDS), "modes": {}}
    for stem in STEMS:
        j = jmap[stem]
        batch = dm.cached_train[j]
        obs = batch["image"].float().numpy(); H, W = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        obs_lin = obs[..., :3].astype(np.float64)
        for mode in ("base_q2", "full_nerf", "core_nerf", "edge_nerf", "out_nerf"):
            MIX["mode"] = mode
            for seed in SEEDS:
                sensor = dm.mi_train_sensor_generator(j)
                idx = int(batch.get("image_idx", j))
                rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
                img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=64,
                                       power_of_two=False, seed=seed, params=pipeline.params)
                prgb = np.asarray(img, dtype=np.float32)[..., :3]
                if prgb.shape[:2] != (H, W):
                    prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
                d = srgb(prgb)[mask] - srgb(obs_lin)[mask]
                fg_psnr = float(10 * np.log10(1 / max(float(np.mean(d * d)), 1e-12)))
                fg_mae = float(np.abs(d).mean())
                lin_d = prgb[mask] - obs_lin[mask]
                sse = float((lin_d * lin_d).sum())
                key = f"{stem}|{mode}|{seed}"
                rep["modes"][key] = {"fg_psnr": fg_psnr, "fg_mae": fg_mae,
                                     "lin_sse": sse, "fg_px": int(mask.sum())}
                print(key, round(fg_psnr, 3), round(fg_mae, 5), flush=True)
    # summary: mean over seeds/frames vs base_q2
    summ = {}
    for mode in ("base_q2", "full_nerf", "core_nerf", "edge_nerf", "out_nerf"):
        rows = [v for k, v in rep["modes"].items() if k.split("|")[1] == mode]
        summ[mode] = {"fg_psnr": float(np.mean([r["fg_psnr"] for r in rows])),
                      "fg_mae": float(np.mean([r["fg_mae"] for r in rows])),
                      "lin_sse": float(np.mean([r["lin_sse"] for r in rows]))}
    rep["summary"] = summ
    json.dump(rep, open(os.path.join(OUT, "mix.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
