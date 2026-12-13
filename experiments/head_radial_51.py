"""§5.1.1–5.1.4: radial region attribution and support-domain variants.

Loads the continuous ray sets (camera ROI r<1.6; object surfaces, both
endpoints, random disk directions r<2.0), evaluates the NeRF light on the
object rays as a diagnostic, decomposes the Q2 radiance into near / far-att /
full / shell-only, builds variants A-D over a tau grid, and writes per-region
tables, energy shares and per-ray values.

Outputs: results/head_support_51/radial.json, values_*.npz
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/tools")
from gs_env.nearfield_50 import W_LUM, load_light
from gs_env.nearfield_51 import (Decomp, G, H, load_meta, radial, region_id,
                                 variants)
from gs_env.angular import AngularIndex
from gs_env.gaussians import GaussianEnv

LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_support_51"
TAUS = (0.025, 0.05, 0.10, 0.20)
REGION_NAMES = {0: "no-positive", 1: "R1 r<0.7", 2: "R2 0.7-0.9",
                3: "R3 0.9-1.0", 4: "R4 1.0-1.1", 5: "R5 1.1-1.3",
                6: "R6 1.3-1.6", 7: "R7 1.6+"}


def make_decomp():
    light = load_light(LIGHT)
    gs = GaussianEnv(*(torch.as_tensor(light[k], device="cuda")
                       for k in ("centers", "scales", "quats", "opacities", "sh"))
                     ).to(dtype=torch.float64)
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    cand = min(ix.k_bin, max(64, ix.k_req))
    return light, Decomp(light, ix), cand, load_meta(light)


def solid_angle_weights(O, D, ell, rmax):
    """Per-ray solid angle of the uniform disk sample (object ray sets)."""
    t = ((ell["cen"][None] - O) @ ell["u"]) / np.where(
        np.abs(D @ ell["u"]) > 1e-9, D @ ell["u"], 1e-9)
    du = np.abs(D @ ell["u"])
    area = np.pi * ell["a"] * ell["b"] * rmax * rmax
    n_dir = 26  # NDIR used by head_rays_51.py
    dA = area / n_dir
    w = dA * du / np.maximum(t * t, 1e-12)
    return w


def region_table(lum, ref, r, pos, w=None, variants_l=None):
    rid = region_id(r, pos)
    rows = {}
    base_abs = None
    if variants_l is not None:
        base_abs = np.abs(variants_l["A"] - ref)
    for k in range(8):
        s = rid == k
        if not s.any():
            rows[REGION_NAMES[k]] = {"n": 0}
            continue
        ww = np.ones(int(s.sum())) if w is None else w[s]
        d = lum[s] - ref[s]
        row = {"n": int(s.sum()), "frac": float(s.mean()),
               "ref_energy": float((ref[s] * ww).sum()),
               "pred_energy": float((lum[s] * ww).sum()),
               "mae": float(np.abs(d).mean()),
               "rmse": float(np.sqrt((d * d).mean())),
               "rel_l1": float(np.abs(d).sum() / max(np.abs(ref[s]).sum(), 1e-12)),
               "energy_ratio": float((lum[s] * ww).sum() / max((ref[s] * ww).sum(), 1e-12))}
        if base_abs is not None:
            row["err_share_of_total"] = float(base_abs[s].sum() / max(base_abs.sum(), 1e-12))
        rows[REGION_NAMES[k]] = row
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    light, dc, cand, ell = make_decomp()
    rep = {"taus": list(TAUS), "regions": {}}
    # ---------------- camera set
    zc = np.load(os.path.join(OUT, "rays_cam_gs.npz"))
    Oc = np.stack([zc["ox"], zc["oy"], zc["oz"]], 1)
    Dc = np.stack([zc["dx"], zc["dy"], zc["dz"]], 1)
    obsc = zc["obs"].astype(np.float64)
    groupc = zc["group"].astype(int)
    rc, posc = radial(Oc, Dc, ell)
    compc = dc.decompose(Oc, Dc, K=2, cand_k=cand, ell=ell)
    vc = variants(compc, rc, posc, TAUS)
    vc_np = {k: t.cpu().numpy() for k, t in vc.items()}
    vc_np.update({f"comp_{k2}": t.cpu().numpy() for k2, t in compc.items()})
    rep["camera"] = {"n": int(len(obsc)), "obs_mean": float(obsc.mean()),
                     "r_quantiles": np.percentile(rc[posc], [10, 50, 90, 99]).tolist()}
    for name, key in (("A", "A"), ("B", "B")):
        rep["camera"][f"overall_{name}"] = {
            "mae": float(np.abs(vc_np[key] - obsc).mean()),
            "rmse": float(np.sqrt(((vc_np[key] - obsc) ** 2).mean())),
            "rel_l1": float(np.abs(vc_np[key] - obsc).sum() / np.abs(obsc).sum())}
    for tau in TAUS:
        for name in (f"C{tau}", f"D{tau}"):
            rep["camera"][f"overall_{name}"] = {
                "mae": float(np.abs(vc_np[name] - obsc).mean()),
                "rmse": float(np.sqrt(((vc_np[name] - obsc) ** 2).mean())),
                "rel_l1": float(np.abs(vc_np[name] - obsc).sum() / np.abs(obsc).sum())}
    rep["camera"]["regions_A"] = region_table(vc_np["A"], obsc, rc, posc)
    for tau in TAUS:
        rep["camera"][f"regions_D{tau}"] = region_table(vc_np[f"D{tau}"], obsc, rc, posc)
    np.savez_compressed(os.path.join(OUT, "values_cam.npz"),
                        r=rc.astype(np.float32), pos=posc, obs=obsc.astype(np.float32),
                        frame=zc["frame"].astype(int), group=groupc,
                        **{k: v.astype(np.float32) for k, v in vc_np.items()})

    # ---------------- object sets + NeRF diagnostic
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import yaml
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    import head_gs_bounded_q2_eval  # corrected entry for any env.eval fallback
    from emitters.nerf import NeRFEmitter
    CFG = (r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/"
           r"head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml")
    NERF_ARM = (r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/"
                r"head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt")
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment()
    rot = pipeline.rotater; dm = pipeline.datamanager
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
    s = env.gs_scale

    def nerf_eval(O, D, frame):
        out = np.zeros(len(O))
        for f in np.unique(frame):
            sel = np.nonzero(frame == f)[0]
            batch = dm.cached_train[int(f)]
            iidx = int(batch.get("image_idx", f))
            rot.apply_sdf_scene(scene, iidx)
            Ogl = O[sel]; Dgl = D[sel]
            px = (Ogl[:, 1] / s + 1) / 2; py = (Ogl[:, 2] / s + 1) / 2; pz = (Ogl[:, 0] / s + 1) / 2
            Pw = env.world_transform().transform_affine(
                mi.Point3f(px.astype(np.float32), py.astype(np.float32), pz.astype(np.float32)))
            Dw = env.world_transform().transform_affine(
                mi.Vector3f(Dgl[:, 1].astype(np.float32), Dgl[:, 2].astype(np.float32),
                            Dgl[:, 0].astype(np.float32)))
            si = mi.SurfaceInteraction3f(); si.p = Pw; si.wi = -Dw
            env.set_guiding_weight(mi.Float(np.ones(len(sel), np.float32)))
            nr = np.asarray(NeRFEmitter.eval(env, si, True), dtype=np.float64).reshape(-1, 3)
            out[sel] = nr @ W_LUM
        return out

    for host in ("gs", "nerf"):
        zo = np.load(os.path.join(OUT, f"rays_obj_{host}.npz"))
        O = np.stack([zo["ox"], zo["oy"], zo["oz"]], 1)
        D = np.stack([zo["dx"], zo["dy"], zo["dz"]], 1)
        frame = zo["frame"].astype(int)
        group = zo["group"].astype(int)
        r, pos = radial(O, D, ell)
        wgt = solid_angle_weights(O, D, ell, 2.0)
        comp = dc.decompose(O, D, K=2, cand_k=cand, ell=ell)
        vo = variants(comp, r, pos, TAUS)
        vo_np = {k: t.cpu().numpy() for k, t in vo.items()}
        vo_np.update({f"comp_{k2}": t.cpu().numpy() for k2, t in comp.items()})
        nerf = nerf_eval(O, D, frame)
        np.savez_compressed(os.path.join(OUT, f"values_obj_{host}.npz"),
                            r=r.astype(np.float32), pos=pos, frame=frame, group=group,
                            nerf=nerf.astype(np.float32), w=wgt.astype(np.float32),
                            **{k: v.astype(np.float32) for k, v in vo_np.items()})
        rep.setdefault("object", {})[host] = {
            "n": int(len(O)), "nerf_mean": float(nerf.mean()),
            "r_quantiles": np.percentile(r[pos], [10, 50, 90, 99]).tolist()}
        for name in ("A", "B") + tuple(f"C{t}" for t in TAUS) + tuple(f"D{t}" for t in TAUS):
            d = vo_np[name] - nerf
            rep["object"][host][f"overall_{name}"] = {
                "mae": float(np.abs(d).mean()),
                "mae_w": float((np.abs(d) * wgt).sum() / wgt.sum()),
                "rel_l1": float(np.abs(d).sum() / max(np.abs(nerf).sum(), 1e-12))}
        rep["object"][host]["regions_A"] = region_table(vo_np["A"], nerf, r, pos, wgt, vo_np)
        for tau in TAUS:
            rep["object"][host][f"regions_D{tau}"] = region_table(
                vo_np[f"D{tau}"], nerf, r, pos, wgt, vo_np)
        print(f"[radial] {host} done n {len(O)}", flush=True)
    json.dump(rep, open(os.path.join(OUT, "radial.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
