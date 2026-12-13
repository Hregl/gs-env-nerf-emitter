"""§4.44: paired forward comparison, disk vs ellipse, frozen Head object.

Same 16 validation frames, same observed masks and aggregation for both arms
and for the observations.  The boundary rule of each arm is applied inside
the object-shading query (patched for this process).
"""
import json, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
DISK = r"D:/projPaperNew/results/head_geom_split_43/head_split_light.pt"
ELL = r"D:/projPaperNew/results/head_ellipse_light_44/head_ellipse_light.pt"
INFO = r"D:/projPaperNew/results/head_geom_split_43/split.json"
OUT = r"D:/projPaperNew/results/head_ellipse_forward_44"
SPP = 64
C0 = 0.28209479177387814
B = {"mode": "disk"}


def srgb(x):
    lim = 0.0031308
    return np.clip(np.where(x > lim, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055, 12.92 * x), 0, 1)


def psnr(a, b, m):
    se = ((a[m] - b[m]) ** 2).mean()
    return float(10 * np.log10(1 / max(se, 1e-12)))


def make_bounded_query(gq):
    orig = gq.query_indexed
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface

    def bounded(gs, o, d, index, cfg):
        if index is None:
            return orig(gs, o, d, index, cfg)
        dev = gs.centers.device
        o = o.to(dev).double(); d = d.to(dev).double()
        centers = gs.centers.double().to(dev); scales = gs.scales.double().to(dev)
        quats = gs.quats.double().to(dev); opac = gs.opacities.double().to(dev)
        e = torch.clamp(0.5 + C0 * gs.sh.double().to(dev), min=0)[:, 0, :]
        rotm = quat_to_matrix(quats)
        rad = centers.norm(dim=1); local = rad < 1.0
        cen = torch.tensor(B["cen"], dtype=torch.float64, device=dev)
        u = torch.tensor(B["u"], dtype=torch.float64, device=dev)
        if B["mode"] == "ellipse":
            f1 = torch.tensor(B["f1"], dtype=torch.float64, device=dev)
            f2 = torch.tensor(B["f2"], dtype=torch.float64, device=dev)
            a_, b_ = B["a"], B["b"]
        else:
            rm = B["r"]
        out = torch.zeros((len(o), 3), dtype=torch.float64, device=dev)
        for st in range(0, len(o), 32768):
            en = min(st + 32768, len(o))
            oo, dd = o[st:en], d[st:en]
            idxs, mask, count, fb = index.select(oo, dd, cfg.candidate_k)
            m, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1); tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=cfg.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(cfg.max_depth, k)); order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1); beta = torch.ones(m, dtype=oo.dtype, device=dev); alive = nv > 0
            du = dd @ u; t = ((cen - oo) @ u) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
            x = oo + t[:, None] * dd
            if B["mode"] == "ellipse":
                dx = x - cen
                X = dx @ f1; Y = dx @ f2
                outside = (du > 1e-6) & (t > 0) & (((X / a_) ** 2 + (Y / b_) ** 2) > 1.0)
            else:
                outside = (du > 1e-6) & (t > 0) & ((x - cen).norm(dim=1) > rm)
            acc = torch.zeros((en - st, 3), dtype=torch.float64, device=dev)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                loc = local[torch.where(gj >= 0, gj, torch.zeros_like(gj))]
                w = torch.where(loc & outside, torch.zeros_like(w), w)
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                acc += torch.where((gj >= 0)[:, None], w[:, None] * e[gcl], torch.zeros_like(e[gcl]))
                beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > cfg.transmittance_cutoff)
            out[st:en] = acc
        return out.float()
    gq.query_indexed = bounded
    return orig


def main():
    os.makedirs(OUT, exist_ok=True)
    import importlib
    gq = importlib.import_module("gs_env.query")
    orig_q = make_bounded_query(gq)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    info = json.load(open(INFO)); val = info["val_frames"]
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    # boundary params
    B["cen"] = cen.tolist(); B["u"] = u.tolist(); B["r"] = float(info["r_bound"])
    ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    phi = ge["phi"]
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    B["f1"] = (np.cos(phi) * e1 + np.sin(phi) * e2).tolist()
    B["f2"] = (-np.sin(phi) * e1 + np.cos(phi) * e2).tolist()
    B["a"] = ge["a"]; B["b"] = ge["b"]
    arms = {"disk": DISK, "ellipse": ELL}
    rep = {"val": val, "spp": SPP, "frames": {k: [] for k in arms}}
    for arm, path in arms.items():
        B["mode"] = arm
        ck = torch.load(path, map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        env.set_gs(gs, qc, s, ix)
        for j in val:
            img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            y = img.mean(-1); bgmask = ~m
            M = c2w[j]; R, C = M[:3, :3], M[:3, 3]
            pc = (cen - C) @ R
            u0 = 256 * pc[0] / (-pc[2]) + 256; v0 = -256 * pc[1] / (-pc[2]) + 256
            b = ((bgmask) & (y > 20.0)).astype(np.uint8)
            n, lab, st, cn = cv2.connectedComponentsWithStats(b, 8)
            obs = np.zeros_like(b)
            for i in range(1, n):
                x, yy, w, h, a = st[i]
                if a < 50 or x <= 2 or yy <= 2 or x + w >= 510 or yy + h >= 510:
                    continue
                if np.hypot(cn[i][0] - u0, cn[i][1] - v0) < 25:
                    obs |= (lab == i).astype(np.uint8)
            core = obs > 0
            ring = (cv2.dilate(obs, np.ones((11, 11), np.uint8)) > 0) & (obs == 0) & bgmask
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32)
            a_, b_ = srgb(pred), srgb(img)
            row = {"j": j, "fg_psnr": psnr(a_, b_, m), "fg_mae": float(np.abs(pred[m] - img[m]).mean()),
                   "fg_obs": float(img[m].mean()), "fg_pred": float(pred[m].mean()),
                   "core_obs": float(img[core].sum()), "core_pred": float(pred[core].sum()),
                   "ring_obs": float(img[ring].sum()), "ring_pred": float(pred[ring].sum()),
                   "ring_obs_mean": float(img[ring].mean()) if ring.any() else None,
                   "ring_pred_mean": float(pred[ring].mean()) if ring.any() else None,
                   "core_n": int(core.sum()), "ring_n": int(ring.sum())}
            rep["frames"][arm].append(row)
            print(arm, json.dumps(row, default=float), flush=True)
    env.set_gs(None, None, s, None)
    gq.query_indexed = orig_q
    # paired summary
    keys = ["fg_psnr", "fg_mae", "fg_pred", "fg_obs", "core_obs", "core_pred", "ring_pred", "ring_pred_mean"]
    summary = {}
    for arm in arms:
        rows = rep["frames"][arm]
        summary[arm] = {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in keys}
        summary[arm]["core_ratio"] = summary[arm]["core_pred"] / max(summary[arm]["core_obs"], 1e-9)
    pairs = []
    for rd, re_ in zip(rep["frames"]["disk"], rep["frames"]["ellipse"]):
        pairs.append({"j": rd["j"], "d_fg_psnr": re_["fg_psnr"] - rd["fg_psnr"],
                      "d_fg_pred": re_["fg_pred"] - rd["fg_pred"],
                      "d_ring": re_["ring_pred"] - rd["ring_pred"],
                      "d_core_ratio": (re_["core_pred"] / max(re_["core_obs"], 1e-9)) -
                                      (rd["core_pred"] / max(rd["core_obs"], 1e-9))})
    rep["summary"] = summary
    rep["pairs"] = pairs
    rep["n_views_fg_better"] = int(sum(1 for p in pairs if p["d_fg_psnr"] > 0))
    rep["n_views_ring_lower"] = int(sum(1 for p in pairs if p["d_ring"] < 0))
    ratios = []
    for rd, re_ in zip(rep["frames"]["disk"], rep["frames"]["ellipse"]):
        r_d = rd["core_pred"] / max(rd["core_obs"], 1e-9)
        r_e = re_["core_pred"] / max(re_["core_obs"], 1e-9)
        ratios.append((r_d, r_e))
    rep["n_views_core_closer"] = int(sum(1 for r_d, r_e in ratios if abs(1 - r_e) < abs(1 - r_d)))
    rep["core_ratio_disk"] = float(np.mean([a for a, b in ratios]))
    rep["core_ratio_ellipse"] = float(np.mean([b for a, b in ratios]))
    json.dump(rep, open(os.path.join(OUT, "forward.json"), "w"), indent=2)
    print(json.dumps({"summary": summary, "core_ratio_disk": rep["core_ratio_disk"], "core_ratio_ellipse": rep["core_ratio_ellipse"], "n_core_closer": rep["n_views_core_closer"], "d_fg_psnr": [p["d_fg_psnr"] for p in pairs],
                      "d_ring": [p["d_ring"] for p in pairs],
                      "n_fg_better": rep["n_views_fg_better"], "n_ring_lower": rep["n_views_ring_lower"]},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
