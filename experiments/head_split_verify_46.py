"""§4.46 step 1: verify the full = near + shell split per arm.

Renders full, near-only and shell-only for the disk and ellipse arms on four
validation frames with the same sampling, masks and boundary query, and
checks per-pixel closure, absolute core/ring integrals, and the match with
the forward's full ring sums.
"""
import json, math, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
INFO = r"D:/projPaperNew/results/head_geom_split_43/split.json"
DISK = r"D:/projPaperNew/results/head_geom_split_43/head_split_light.pt"
ELL = r"D:/projPaperNew/results/head_ellipse_light_44/head_ellipse_light.pt"
FWD = r"D:/projPaperNew/results/head_ellipse_forward_44/forward.json"
OUT = r"D:/projPaperNew/results/head_split_verify_46"
FRAMES = [16, 35, 79, 161]
SPP = 64
C0 = 0.28209479177387814
B = {"mode": "disk"}


def make_query(gq):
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
                dx = x - cen; X = dx @ f1; Y = dx @ f2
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


def variant(ck, mode):
    centers = ck["centers"].double().cuda(); scales = ck["scales"].double().cuda()
    quats = ck["quats"].double().cuda(); opac = ck["opacities"].double().cuda()
    sh = ck["sh"].double().cuda().clone(); rad = centers.norm(dim=1)
    if mode == "near":
        sh[rad >= 1.0] = -0.5 / C0
    elif mode == "shell":
        sh[rad < 1.0] = -0.5 / C0
    return centers, scales, quats, opac, sh


def main():
    os.makedirs(OUT, exist_ok=True)
    import importlib
    gq = importlib.import_module("gs_env.query"); orig_q = make_query(gq)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    info = json.load(open(INFO)); cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    r0 = float(info["r_bound"]); ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    a_e, b_e, phi = ge["a"], ge["b"], ge["phi"]
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2; f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    B.update({"cen": cen.tolist(), "u": u.tolist(), "r": r0, "f1": f1.tolist(), "f2": f2.tolist(), "a": a_e, "b": b_e})
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    fwd = json.load(open(FWD))
    fwd_rows = {arm: {r["j"]: r for r in fwd["frames"][arm]} for arm in ("disk", "ellipse")}
    cks = {"disk": torch.load(DISK, map_location="cpu", weights_only=False),
           "ellipse": torch.load(ELL, map_location="cpu", weights_only=False)}
    rep = {"frames": FRAMES, "spp": SPP, "rows": []}
    for j in FRAMES:
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = img.mean(-1); bgmask = ~m
        M = c2w[j]; R, C = M[:3, :3], M[:3, 3]
        pc = (cen - C) @ R
        u0 = 256 * pc[0] / (-pc[2]) + 256; v0 = -256 * pc[1] / (-pc[2]) + 256
        b = (bgmask & (y > 20.0)).astype(np.uint8)
        n, lab, st, cn = cv2.connectedComponentsWithStats(b, 8)
        obs = np.zeros_like(b)
        for i in range(1, n):
            x, yy, w, h, aa = st[i]
            if aa < 50 or x <= 2 or yy <= 2 or x + w >= 510 or yy + h >= 510:
                continue
            if np.hypot(cn[i][0] - u0, cn[i][1] - v0) < 25:
                obs |= (lab == i).astype(np.uint8)
        core = obs > 0
        ring = (cv2.dilate(obs, np.ones((11, 11), np.uint8)) > 0) & (obs == 0) & bgmask
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        for arm in ("disk", "ellipse"):
            B["mode"] = arm
            imgs = {}
            for mode in ("full", "near", "shell"):
                cs, ss, qs, os_, sh = variant(cks[arm], mode)
                gs = GaussianEnv(cs, ss, qs, os_, sh)
                ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
                qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                                 candidate_k=min(ix.k_bin, max(64, ix.k_req)))
                env.set_gs(gs, qc, s, ix)
                imgs[mode] = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32).mean(-1)
            clo = np.abs(imgs["full"] - (imgs["near"] + imgs["shell"]))
            row = {"j": j, "arm": arm,
                   "closure_mean": float(clo.mean()), "closure_max": float(clo.max()),
                   "full_ring": float(imgs["full"][ring].sum()),
                   "near_ring": float(imgs["near"][ring].sum()),
                   "shell_ring": float(imgs["shell"][ring].sum()),
                   "full_core": float(imgs["full"][core].sum()),
                   "near_core": float(imgs["near"][core].sum()),
                   "shell_core": float(imgs["shell"][core].sum()),
                   "ring_n": int(ring.sum()),
                   "fwd_ring": fwd_rows[arm][j]["ring_pred"],
                   "fwd_core": fwd_rows[arm][j]["core_pred"]}
            rep["rows"].append(row)
            print(json.dumps(row, default=float), flush=True)
    env.set_gs(None, None, s, None); gq.query_indexed = orig_q
    json.dump(rep, open(os.path.join(OUT, "verify.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
