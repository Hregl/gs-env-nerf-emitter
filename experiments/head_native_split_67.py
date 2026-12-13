"""§4.67 zero-training native four-class radiance decomposition.

Patches the GS light query so that each render accumulates only the hits of
one class: (ray crosses the lamp ellipse) x (row in the 13 near rows or the
shell).  Transmittance, ordering and opacity are unchanged (the class split
reweights only the accumulated emission).  Four class renders plus the full
render, two frames (0016 lamp, 0004 no-lamp), two seeds; the four class
images must sum per pixel to the full render.
"""
import json, os, sys, time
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
OUT = r"D:/projPaperNew/results/head_native_split_67"
SPP = 64
SEEDS = (1, 2)
STEMS = ("0016", "0004")
MODES = ("in_near", "in_shell", "out_near", "out_shell", "all")
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
C0 = 0.28209479177387814
CLASS = {"mode": "all", "near": None}


def install_split_query():
    import importlib
    import drjit as dr
    import mitsuba as mi
    import torch
    gq = importlib.import_module("gs_env.query")
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    import head_gs_bounded_eval as bd  # §4.49 boundary constants
    B = bd.B
    cen_t = torch.tensor(B["cen"], dtype=torch.float64, device="cuda")
    u_t = torch.tensor(B["u"], dtype=torch.float64, device="cuda")
    f1t = torch.tensor(B["f1"], dtype=torch.float64, device="cuda")
    f2t = torch.tensor(B["f2"], dtype=torch.float64, device="cuda")
    a_ = float(B["a"]); b_ = float(B["b"])

    def split_query(gs, o, d, index, cfg):
        if index is None:
            return gq.__orig_query_indexed__(gs, o, d, index, cfg)
        mode = CLASS["mode"]
        near = CLASS["near"]
        dev = gs.centers.device
        o = o.to(dev).double(); d = d.to(dev).double()
        centers = gs.centers.double().to(dev); scales = gs.scales.double().to(dev)
        quats = gs.quats.double().to(dev); opac = gs.opacities.double().to(dev)
        e = torch.clamp(0.5 + C0 * gs.sh.double().to(dev), min=0)[:, 0, :]
        rotm = quat_to_matrix(quats)
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=dev)
        for st in range(0, len(o), 32768):
            en = min(st + 32768, len(o))
            oo, dd = o[st:en], d[st:en]
            idxs, mask, count, fb = index.select(oo, dd, cfg.candidate_k)
            mm, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            aa = (d_l * d_l).sum(-1); bb = (o_l * d_l).sum(-1); tp = -bb / torch.clamp(aa, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=cfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(cfg.max_depth, k)); order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1); beta = torch.ones(mm, dtype=oo.dtype, device=dev); alive = nv > 0
            du = dd @ u_t
            t = ((cen_t - oo) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
            x = oo + t[:, None] * dd; dx = x - cen_t
            X = dx @ f1t; Y = dx @ f2t
            inside = (du > 1e-6) & (t > 0) & (((X / a_) ** 2 + (Y / b_) ** 2) <= 1.0)
            acc = torch.zeros((en - st, 3), dtype=torch.float64, device=dev)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                nm = near[gcl] & (gj >= 0)
                # the validated entry: local rows have no effect outside the ellipse
                w = torch.where(nm & ~inside, torch.zeros_like(w), w)
                if mode != "all":
                    want_in = mode.startswith("in")
                    want_near = mode.endswith("near")
                    keep = ((inside == want_in) & (nm == want_near) & (gj >= 0))
                    w = torch.where(keep, w, torch.zeros_like(w))
                acc += torch.where((gj >= 0)[:, None], w[:, None] * e[gcl], torch.zeros_like(e[gcl]))
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > cfg.transmittance_cutoff)
            out[st:en] = acc
        return out.float()

    # keep the original (set by the §4.49 module) for the index=None path
    gq.query_indexed = split_query
    print("[split67] class-split query installed", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=SPP)
    ap.add_argument("--seeds", default=",".join(str(x) for x in SEEDS))
    ap.add_argument("--stems", default=",".join(STEMS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    spp = args.spp
    seeds = tuple(int(x) for x in args.seeds.split(",") if x)
    stems = tuple(x.strip() for x in args.stems.split(",") if x.strip())
    modes = tuple(x.strip() for x in args.modes.split(",") if x.strip())
    tag = args.tag
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    t0 = time.time()
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # §4.49 constants (the patch is replaced below)
    install_split_query()
    lk = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)
    rad = lk["centers"].norm(dim=1).numpy()
    near_idx = np.nonzero(rad < 1.0)[0]
    meta = lk["meta"]
    n_shell = int(meta["n_shell"]); n_local = int(meta["n_local"])
    build_rows = np.arange(n_shell, n_shell + n_local)
    print("row check: |center|<1.0 =", near_idx.tolist(),
          "| build n_shell/n_local rows =", build_rows.tolist(),
          "| equal =", bool(np.array_equal(near_idx, build_rows)), flush=True)
    if not np.array_equal(near_idx, build_rows):
        raise SystemExit("row-set check failed")
    CLASS["near"] = torch.zeros(int(len(rad)), dtype=torch.bool, device="cuda")
    CLASS["near"][torch.tensor(build_rows.astype(np.int64), device="cuda")] = True
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    print(f"[split67] step {step}", flush=True)
    rep = {"step": int(step), "spp": spp, "seeds": list(seeds), "stems": list(stems),
           "modes": list(modes), "frames": {}}
    arrays = {}
    for stem in stems:
        j = next(j for j in range(len(files)) if files[j][:-4] == stem)
        print("frame", stem, "index", j, "rotation", float(rot.unique_rotations[int(rot.map_rotation_ids(j))]), flush=True)
        rec = {"index": j, "modes": {}}
        sensor_base = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        p = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(p.parent.parent / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        mask = m > 127
        lum = {}
        for mode in modes:
            CLASS["mode"] = mode
            lum[mode] = {}
            for s in seeds:
                sensor = dm.mi_train_sensor_generator(j)
                if rot is not None:
                    rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
                img = render_aggregate(scene, sensor=sensor, spp=spp, spp_per_batch=64,
                                       power_of_two=False, seed=s, params=pipeline.params)
                rgb = np.asarray(img, dtype=np.float32)[..., :3]
                if rgb.shape[:2] != (H, W):
                    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
                L = rgb.astype(np.float64) @ W_LUM
                lum[mode][s] = L
                arrays[f"{stem}_{mode}_s{s}"] = L[mask].astype(np.float32)
                rec["modes"].setdefault(mode, {})[str(s)] = {"fg_mean": float(L[mask].mean())}
                print(f"  {mode} s{s} fg mean {L[mask].mean():.5f}", flush=True)
        for s in seeds:
            tot = lum["all"][s][mask].mean()
            share = {m_: float(lum[m_][s][mask].mean() / tot) if tot else None for m_ in modes[:-1]}
            rec["shares"] = rec.get("shares", {})
            rec["shares"][str(s)] = share
            parts = sum(lum[m_][s] for m_ in modes[:-1])
            res = (parts - lum["all"][s])[mask]
            rec.setdefault("sum_check", {})[str(s)] = {
                "max_abs": float(np.abs(res).max()), "rms": float(np.sqrt(np.mean(res ** 2))),
                "fg_mean": float(tot), "rel_rms": float(np.sqrt(np.mean(res ** 2)) / max(abs(tot), 1e-12))}
            print("  shares s%d" % s, {k: round(v, 5) for k, v in share.items()},
                  "sum check rel_rms %.2e" % rec["sum_check"][str(s)]["rel_rms"], flush=True)
        if len(seeds) >= 2:
            corrs = []
            for i in range(len(seeds)):
                for j in range(i + 1, len(seeds)):
                    a = lum["in_near"][seeds[i]][mask]; b = lum["in_near"][seeds[j]][mask]
                    if np.std(a) > 0 and np.std(b) > 0:
                        corrs.append(float(np.corrcoef(a, b)[0, 1]))
            rec["in_near_seed_corrs"] = corrs
            shares_ = [rec["shares"][str(s)]["in_near"] for s in seeds]
            rec["in_near_share_range"] = float(max(shares_) - min(shares_))
            print("  in_near seed corrs", rec.get("in_near_seed_corrs"), "share range", rec.get("in_near_share_range"), flush=True)
        rep["frames"][stem] = rec
    np.savez_compressed(os.path.join(OUT, f"linear_classes{('_' + tag) if tag else ''}.npz"), **arrays)
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(OUT, f"report{('_' + tag) if tag else ''}.json"), "w"), indent=2)
    print("wall %.1f s" % rep["wall_s"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
