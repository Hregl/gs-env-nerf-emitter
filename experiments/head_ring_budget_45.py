"""§4.45: ring energy budget for the disk vs ellipse fit.

On the 16 validation frames' camera rays inside the fixed observed 5-px ring,
classify each pixel by the disk/ellipse projection (subpixel masks) into
disk-only, both, ellipse-only, neither, and sum the near-lamp and shell
radiance of both lights.  The four class increments should close to the +204
pixel-summed ring change.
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
C0 = 0.28209479177387814


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    info = json.load(open(INFO)); val = info["val_frames"]
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    depth = float(info["depth"]); r0 = float(info["r_bound"])
    ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    a_e, b_e, phi = ge["a"], ge["b"], ge["phi"]
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2; f2 = -np.sin(phi) * e1 + np.cos(phi) * e2

    def build(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        return gs, ix, qc
    lights = {"disk": build(DISK), "ellipse": build(ELL)}

    def rays_for(j, xs, ys):
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        pos = mi.Point2f(((xs + 0.5) / 512).astype(np.float32), ((ys + 0.5) / 512).astype(np.float32))
        r, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        o = np.asarray(r.o).reshape(-1, 3).astype(np.float32); d = np.asarray(r.d).reshape(-1, 3).astype(np.float32)
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[o[:, c] for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[d[:, c] for c in range(3)]))
        p_gl = np.stack([np.asarray(p.z), np.asarray(p.x), np.asarray(p.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        return p_gl, d_gl

    def split_radiance(light, o, d, mode):
        gs, ix, qc = light
        centers = gs.centers.double(); scales = gs.scales.double()
        quats = gs.quats.double(); opac = gs.opacities.double(); rotm = quat_to_matrix(quats)
        e = torch.clamp(0.5 + C0 * gs.sh.double(), min=0)[:, 0, :]
        rad = centers.norm(dim=1); local = rad < 1.0
        u_t = torch.tensor(u, dtype=torch.float64, device=centers.device)
        cen_t = torch.tensor(cen, dtype=torch.float64, device=centers.device)
        f1t = torch.tensor(f1, dtype=torch.float64, device=centers.device)
        f2t = torch.tensor(f2, dtype=torch.float64, device=centers.device)
        ot = torch.tensor(o).double().cuda(); dt = torch.tensor(d).double().cuda()
        near = torch.zeros(len(ot), dtype=torch.float64, device=centers.device)
        shell = torch.zeros(len(ot), dtype=torch.float64, device=centers.device)
        for st in range(0, len(ot), 16384):
            en = min(st + 16384, len(ot)); oo, dd = ot[st:en], dt[st:en]
            idxs, mask, count, fb = ix.select(oo, dd, qc.candidate_k)
            m, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype); th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1); tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=qc.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(qc.max_depth, k)); order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1); beta = torch.ones(m, dtype=oo.dtype, device=centers.device); alive = nv > 0
            du = dd @ u_t; t = ((cen_t - oo) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
            x = oo + t[:, None] * dd
            if mode == "ellipse":
                dx = x - cen_t; X = dx @ f1t; Y = dx @ f2t
                outside = (du > 1e-6) & (t > 0) & (((X / a_e) ** 2 + (Y / b_e) ** 2) > 1.0)
            else:
                outside = (du > 1e-6) & (t > 0) & ((x - cen_t).norm(dim=1) > r0)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                loc = local[torch.where(gj >= 0, gj, torch.zeros_like(gj))]
                w = torch.where(loc & outside, torch.zeros_like(w), w)
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                contrib = torch.where((gj >= 0)[:, None], w[:, None] * e[gcl], torch.zeros_like(e[gcl])).mean(-1)
                near[st:en] += torch.where(local[gcl], contrib, torch.zeros_like(contrib))
                shell[st:en] += torch.where(local[gcl], torch.zeros_like(contrib), contrib)
                beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > qc.transmittance_cutoff)
        return near.cpu().numpy(), shell.cpu().numpy()

    classes = ["disk_only", "both", "ellipse_only", "neither"]
    acc = {c: {"n": 0, "near_D": 0.0, "near_E": 0.0, "shell_D": 0.0, "shell_E": 0.0,
               "obs": 0.0} for c in classes}
    for j in val:
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = img.mean(-1); bgmask = ~m
        M = c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()[j]
        R, C = M[:3, :3], M[:3, 3]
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
        ys, xs = np.nonzero(ring)
        if len(xs) == 0:
            continue
        o_gl, d_gl = rays_for(j, xs, ys)
        nearD, shellD = split_radiance(lights["disk"], o_gl, d_gl, "disk")
        nearE, shellE = split_radiance(lights["ellipse"], o_gl, d_gl, "ellipse")
        # projected masks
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
        sd = proj_soft(Xd); se = proj_soft(Xe)
        d_in = sd[ys, xs] > 0.5; e_in = se[ys, xs] > 0.5
        cls = np.where(d_in & e_in, "both", np.where(d_in, "disk_only",
                    np.where(e_in, "ellipse_only", "neither")))
        for c in classes:
            sel = cls == c
            if not sel.any():
                continue
            acc[c]["n"] += int(sel.sum())
            acc[c]["near_D"] += float(nearD[sel].sum())
            acc[c]["near_E"] += float(nearE[sel].sum())
            acc[c]["shell_D"] += float(shellD[sel].sum())
            acc[c]["shell_E"] += float(shellE[sel].sum())
            acc[c]["obs"] += float(y[ys[sel], xs[sel]].sum())
    tot_n = sum(acc[c]["n"] for c in classes)
    rows = {}
    for c in classes:
        a = acc[c]
        rows[c] = {"n_px": a["n"], "share": a["n"] / max(tot_n, 1),
                   "near_disk": a["near_D"], "near_ellipse": a["near_E"], "d_near": a["near_E"] - a["near_D"],
                   "shell_disk": a["shell_D"], "shell_ellipse": a["shell_E"], "d_shell": a["shell_E"] - a["shell_D"],
                   "d_total": (a["near_E"] + a["shell_E"]) - (a["near_D"] + a["shell_D"]),
                   "obs": a["obs"]}
    total = {k: float(sum(rows[c][k] for c in classes)) for k in
             ("near_disk", "near_ellipse", "d_near", "shell_disk", "shell_ellipse", "d_shell", "d_total", "obs")}
    rep = {"rows": rows, "total": total, "n_ring_px": tot_n,
           "forward_ring_delta_reference": 204.4039306640625}
    json.dump(rep, open(os.path.join(OUT, "budget.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
