"""§4.42: forward acceptance of the bounded local-lamp light.

The same boundary rule used in the fit is applied inside the object-shading
query by patching the GS query for the duration of this process.  Reports
foreground/background PSNR, lamp core/ring means, 10-90% edge width and lamp
area on the 16 analysis frames and 8 additional training frames.
"""
import json, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_bounded_lamp_42/head_bounded_light.pt"
FIT = r"D:/projPaperNew/results/head_bounded_lamp_42/fit.json"
OUT = r"D:/projPaperNew/results/head_bounded_lamp_42"
FRAMES = [0, 10, 18, 27, 36, 44, 55, 64, 73, 82, 90, 99, 108, 117, 135, 152]
EXTRA = [4, 22, 40, 58, 76, 94, 112, 130]
SPP = 64
C0 = 0.28209479177387814
B = json.load(open(FIT))
CEN = np.array(B["boundary_center"]); U = np.array(B["boundary_u"])
R = float(B["boundary_radius"])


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
        u = torch.tensor(U, dtype=torch.float64, device=dev)
        cen = torch.tensor(CEN, dtype=torch.float64, device=dev)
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
            outside = (du > 1e-6) & (t > 0) & ((x - cen).norm(dim=1) > R)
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


def width_along_contour(pimg, obs, blob, bgmask):
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = cnts[0][::4, 0, :].astype(np.float64)
    dt = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    gy, gx = np.gradient(dt)
    ws = []
    for (px, py) in pts:
        nx, ny = -gx[int(py), int(px)], -gy[int(py), int(px)]
        nl = np.hypot(nx, ny)
        if nl < 1e-6:
            continue
        nx, ny = nx / nl, ny / nl
        ss = np.arange(-6, 6.01, 0.25)
        prof = cv2.remap(pimg.astype(np.float32), (px + ss * nx).astype(np.float32)[None, :],
                         (py + ss * ny).astype(np.float32)[None, :], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
        inside = np.median(prof[ss <= -3]); outside = np.median(prof[ss >= 3])
        if inside - outside < 1e-3:
            continue
        vals = (prof - outside) / (inside - outside)
        i90 = np.where(vals >= 0.9)[0]
        if len(i90) == 0:
            continue
        i90 = i90[-1]
        i10 = np.where((vals <= 0.1) & (np.arange(len(ss)) > i90))[0]
        if len(i10) == 0:
            continue
        ws.append(abs(ss[i10[0]] - ss[i90]))
    return float(np.median(ws)) if ws else None


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    import importlib
    gq = importlib.import_module("gs_env.query")
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    orig = make_bounded_query(gq)
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    rep = {"frames": FRAMES, "extra": EXTRA, "spp": SPP, "per_frame": [], "extra_rows": []}
    for fr_list, key in ((FRAMES, "per_frame"), (EXTRA, "extra_rows")):
        for j in fr_list:
            img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            y = img.mean(-1); bgmask = ~m
            bright = (bgmask & (y > 20.0)).astype(np.uint8)
            n, lab, st, cen = cv2.connectedComponentsWithStats(bright, 8)
            best, besta = None, -1
            for i in range(1, n):
                x0, y0, w, h, a = st[i]
                if x0 <= 2 or y0 <= 2 or x0 + w >= 510 or y0 + h >= 510:
                    continue
                if a > besta:
                    best, besta = i, a
            blob = (lab == best).astype(np.uint8) if best is not None else np.zeros_like(bright)
            core = blob > 0
            ring = (cv2.dilate(blob, np.ones((11, 11), np.uint8)) > 0) & (blob == 0) & bgmask
            bg = bgmask & (~core) & (~ring)
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            env.set_gs(gs, qc, s, ix)
            pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32)
            a, b = srgb(pred), srgb(img)
            yp = pred.mean(-1)
            row = {"j": j, "fg_psnr": psnr(a, b, m), "bg_psnr": psnr(a, b, ~m),
                   "obs_fg": float(img[m].mean()), "pred_fg": float(pred[m].mean()),
                   "obs_core": float(img[core].mean()) if core.any() else None,
                   "pred_core": float(pred[core].mean()) if core.any() else None,
                   "obs_ring": float(img[ring].mean()) if ring.any() else None,
                   "pred_ring": float(pred[ring].mean()) if ring.any() else None,
                   "obs_bg": float(img[bg].mean()), "pred_bg": float(pred[bg].mean()),
                   "width": width_along_contour(yp, y, blob, bgmask) if blob.sum() else None,
                   "pred_area20": int((yp > 20.0)[bgmask].sum()), "obs_area20": int(core.sum())}
            rep[key].append(row)
            print(json.dumps(row, default=float), flush=True)
    for key in ("per_frame", "extra_rows"):
        rows = rep[key]
        rep[key + "_means"] = {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                               for k in ("obs_fg", "pred_fg", "obs_core", "pred_core", "obs_ring",
                                         "pred_ring", "obs_bg", "pred_bg", "width", "obs_area20",
                                         "pred_area20", "fg_psnr", "bg_psnr")}
    env.set_gs(None, None, s, None)
    gq.query_indexed = orig
    json.dump(rep, open(os.path.join(OUT, "forward.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("per_frame_means", "extra_rows_means")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
