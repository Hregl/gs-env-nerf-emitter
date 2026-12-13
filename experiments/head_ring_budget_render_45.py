"""§4.45 (rendered): ring budget from near-only and shell-only renders.

For both arms and the 16 validation frames, render the near-lamp-only and
shell-only images with the same sampling and boundary query as the forward,
partition the observed 5-px ring into disk-only / both / ellipse-only /
neither (subpixel projections), and sum the rendered near and shell integrals
per class.  Per-frame means close to the forward's +204 ring difference.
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
OUT = r"D:/projPaperNew/results/head_ring_budget_45"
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


def load_variant(ck, mode):
    centers = ck["centers"].double().cuda(); scales = ck["scales"].double().cuda()
    quats = ck["quats"].double().cuda(); opac = ck["opacities"].double().cuda()
    sh = ck["sh"].double().cuda().clone()
    rad = centers.norm(dim=1)
    if mode == "near":
        sh[rad >= 1.0] = -0.5 / C0
    elif mode == "shell":
        sh[rad < 1.0] = -0.5 / C0
    return centers, scales, quats, opac, sh


def main():
    os.makedirs(OUT, exist_ok=True)
    import importlib
    gq = importlib.import_module("gs_env.query")
    orig_q = make_query(gq)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    info = json.load(open(INFO)); val = info["val_frames"]
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    r0 = float(info["r_bound"]); depth = float(info["depth"])
    ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    a_e, b_e, phi = ge["a"], ge["b"], ge["phi"]
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2; f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    B["cen"] = cen.tolist(); B["u"] = u.tolist(); B["r"] = r0
    B["f1"] = f1.tolist(); B["f2"] = f2.tolist(); B["a"] = a_e; B["b"] = b_e
    ck = {"disk": torch.load(DISK, map_location="cpu", weights_only=False),
          "ellipse": torch.load(ELL, map_location="cpu", weights_only=False)}
    classes = ["disk_only", "both", "ellipse_only", "neither"]
    acc = {c: {"n": 0, "nearD": 0.0, "nearE": 0.0, "shellD": 0.0, "shellE": 0.0, "obs": 0.0}
           for c in classes}
    for arm in ("disk", "ellipse"):
        B["mode"] = arm
        for j in val:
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
            ring = (cv2.dilate(obs, np.ones((11, 11), np.uint8)) > 0) & (obs == 0) & bgmask
            if not ring.any():
                continue
            th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
            Xd = cen[None, :] + r0 * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
            Xe = cen[None, :] + a_e * np.cos(th)[:, None] * f1[None, :] + b_e * np.sin(th)[:, None] * f2[None, :]
            S = 4
            def proj_soft(X3):
                pc2 = (X3 - C) @ R
                us = 256 * pc2[:, 0] / (-pc2[:, 2]) + 256; vs = -256 * pc2[:, 1] / (-pc2[:, 2]) + 256
                mm = np.zeros((512 * S, 512 * S), np.uint8)
                cv2.fillPoly(mm, [np.stack([us * S, vs * S], 1).astype(np.int32)], 1)
                return cv2.resize(mm.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)
            din = proj_soft(Xd) > 0.5; ein = proj_soft(Xe) > 0.5
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            for mode in ("near", "shell"):
                cs, ss, qs, os_, sh = load_variant(ck[arm], mode)
                gs = GaussianEnv(cs, ss, qs, os_, sh)
                ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
                qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                                 candidate_k=min(ix.k_bin, max(64, ix.k_req)))
                env.set_gs(gs, qc, s, ix)
                pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32).mean(-1)
                cls = np.where(din & ein, "both", np.where(din, "disk_only",
                            np.where(ein, "ellipse_only", "neither")))
                for c in classes:
                    sel = ring & (cls == c)
                    if not sel.any():
                        continue
                    if arm == "disk":
                        acc[c]["nearD" if mode == "near" else "shellD"] += float(pred[sel].sum())
                        if mode == "near":
                            acc[c]["n"] += int(sel.sum()) // 2
                            acc[c]["obs"] += float(y[sel].sum()) / 2
                    else:
                        acc[c]["nearE" if mode == "near" else "shellE"] += float(pred[sel].sum())
    n_frames = len(val)
    rows = {}
    for c in classes:
        a = acc[c]
        rows[c] = {"n_px": a["n"], "share": a["n"] / max(sum(acc[x]["n"] for x in classes), 1),
                   "near_disk_mean": a["nearD"] / n_frames, "near_ellipse_mean": a["nearE"] / n_frames,
                   "d_near_mean": (a["nearE"] - a["nearD"]) / n_frames,
                   "shell_disk_mean": a["shellD"] / n_frames, "shell_ellipse_mean": a["shellE"] / n_frames,
                   "d_shell_mean": (a["shellE"] - a["shellD"]) / n_frames,
                   "d_total_mean": ((a["nearE"] + a["shellE"]) - (a["nearD"] + a["shellD"])) / n_frames,
                   "obs_mean": a["obs"] / n_frames}
    total = {k: float(sum(rows[c][k] for c in classes)) for k in
             ("near_disk_mean", "near_ellipse_mean", "d_near_mean", "shell_disk_mean",
              "shell_ellipse_mean", "d_shell_mean", "d_total_mean", "obs_mean")}
    rep = {"rows": rows, "total": total, "n_frames": n_frames, "forward_ring_delta_reference": 204.4039306640625}
    json.dump(rep, open(os.path.join(OUT, "budget_render.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
