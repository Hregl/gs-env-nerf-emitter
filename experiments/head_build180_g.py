"""§4.46 step 2: fixed-shape near-lamp gain g, training-side interval.

On the 164 fit views (only the 16 validation views excluded), for the fixed
ellipse shape and internal layout, the core and ring integrals are linear in
the near-lamp gain: P(g) = P_shell + g P_near.  For each rotation group find
the g interval where the ellipse's core integral is closer to the observation
than the disk's AND the ring leakage is below the disk's.  A common interval
across the four groups is the precondition for one validation run.
"""
import json, math, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
INFO = r"D:/projPaperNew/results/head_build_180/split180.json"
DISK = r"D:/projPaperNew/results/head_bounded_lamp_42/head_bounded_light.pt"
ELL = r"D:/projPaperNew/results/head_build_180/ellipse_light/head_ellipse_light.pt"
OUT = r"D:/projPaperNew/results/head_build_180/gain"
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
    info = json.load(open(INFO)); val = set(info["val_frames"])
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    r0 = float(info["r_bound"])
    ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    a_e, b_e, phi = ge["a"], ge["b"], ge["phi"]
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2; f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(c2w))]

    def build(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        return gs, ix, qc
    lights = {"disk": build(DISK), "ellipse": build(ELL)}

    def split_vals(light, o, d, mode):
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

    # accumulate per group, per arm, core/ring integrals
    acc = {g: {arm: {"core_near": 0.0, "core_shell": 0.0, "ring_near": 0.0, "ring_shell": 0.0,
                     "obs_core": 0.0} for arm in ("disk", "ellipse")} for g in sorted(set(rots))}
    n_frames = {g: 0 for g in sorted(set(rots))}
    for j in range(len(c2w)):
        if j in val:
            continue
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = img.mean(-1); bgmask = ~m
        M = c2w[j]; R, C = M[:3, :3], M[:3, 3]
        pc = (cen - C) @ R
        if pc[2] >= -1e-6:
            continue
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
        if obs.sum() == 0:
            continue
        core = obs > 0
        ring = (cv2.dilate(obs, np.ones((11, 11), np.uint8)) > 0) & (obs == 0) & bgmask
        ys, xs = np.nonzero(core | ring)
        # one ray per selected pixel
        sel_core = core[ys, xs]; sel_ring = ring[ys, xs]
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
        g_ = rots[j]
        for arm in ("disk", "ellipse"):
            near, shell = split_vals(lights[arm], p_gl, d_gl, arm)
            acc[g_][arm]["core_near"] += float(near[sel_core].sum())
            acc[g_][arm]["core_shell"] += float(shell[sel_core].sum())
            acc[g_][arm]["ring_near"] += float(near[sel_ring].sum())
            acc[g_][arm]["ring_shell"] += float(shell[sel_ring].sum())
            acc[g_][arm]["obs_core"] += float(y[ys, xs][sel_core].sum())
        n_frames[g_] += 1
    # intervals
    groups = {}
    for g_ in sorted(acc):
        d = acc[g_]["disk"]; e = acc[g_]["ellipse"]
        if e["ring_near"] <= 0 or e["core_near"] <= 0:
            continue
        # ellipse core ratio at gain gg: (core_shell_E + gg*core_near_E)/obs > disk ratio
        disk_ratio = (d["core_shell"] + d["core_near"]) / max(d["obs_core"], 1e-9)
        lo = (disk_ratio * d["obs_core"] - e["core_shell"]) / e["core_near"]
        disk_ring = d["ring_shell"] + d["ring_near"]
        hi = (disk_ring - e["ring_shell"]) / e["ring_near"]
        groups[str(g_)] = {"n_frames": n_frames[g_], "disk_core_ratio": disk_ratio,
                           "disk_ring": disk_ring, "g_low_core_better": lo, "g_high_ring_lower": hi,
                           "interval": [lo, hi]}
    los = [v["g_low_core_better"] for v in groups.values()]
    his = [v["g_high_ring_lower"] for v in groups.values()]
    common = [max(los), min(his)] if los and his else [None, None]
    g_sel = None
    if los and his and common[0] < common[1]:
        g_sel = round(0.5 * (common[0] + common[1]), 2)
    rep = {"groups": groups, "common_interval": common, "g_selected_midpoint": g_sel,
           "rule": "midpoint of the intersection of the four groups' intervals, rounded to 0.01"}
    json.dump(rep, open(os.path.join(OUT, "interval.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
