"""§4.43 step 2: project the shared 3D disk onto the 16 validation views.

For each validation frame: observed lamp blob (fully visible components near
the projection), the projected 3D disk (subpixel coverage), and the near-only
emission of the 164-frame disk light.  Splits the ring energy into
(inside the disk projection, outside the observed blob) and (outside the disk
projection), with a unified mask for all quantities.
"""
import json, math, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_geom_split_43/head_split_light.pt"
INFO = r"D:/projPaperNew/results/head_geom_split_43/split.json"
OUT = r"D:/projPaperNew/results/head_disk_projection_43"
SPP = 64
C0 = 0.28209479177387814
CEN = None; U = None; RB = None


def make_bounded_query(gq):
    orig = gq.query_indexed
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    cen = torch.tensor(CEN, dtype=torch.float64, device="cuda")
    u = torch.tensor(U, dtype=torch.float64, device="cuda")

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
            outside = (du > 1e-6) & (t > 0) & ((x - cen).norm(dim=1) > RB)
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
    global CEN, U, RB
    os.makedirs(OUT, exist_ok=True)
    info = json.load(open(INFO))
    CEN = np.array(info["boundary_center"]); U = np.array(info["boundary_u"]); RB = float(info["r_bound"])
    val = info["val_frames"]
    import importlib
    gq = importlib.import_module("gs_env.query")
    orig_q = make_bounded_query(gq)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    r = float(info["r_bound"]); depth = float(info["depth"])
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    c2w = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    centers = ck["centers"].numpy(); rad = np.linalg.norm(centers, axis=1)
    local_mask = rad < 1.0
    sh = ck["sh"].double().cuda().clone(); sh[torch.from_numpy(~local_mask).cuda()] = -0.5 / C0
    gs = GaussianEnv(ck["centers"].double().cuda(), ck["scales"].double().cuda(),
                     ck["quats"].double().cuda(), ck["opacities"].double().cuda(), sh)
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    env.set_gs(gs, qc, s, ix)
    # disk polygon in 3D
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    ring3 = cen[None, :] + r * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
    rep = {"val": val, "spp": SPP, "per_frame": []}
    for j in val:
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = img.mean(-1)
        M = c2w[j]; R, C = M[:3, :3], M[:3, 3]
        pc = (cen - C) @ R
        if pc[2] >= -1e-6:
            continue
        u0 = 256 * pc[0] / (-pc[2]) + 256; v0 = -256 * pc[1] / (-pc[2]) + 256
        # observed blob: all fully visible components >20 near the projection
        b = ((~m) & (y > 20.0)).astype(np.uint8)
        n, lab, st, cn = cv2.connectedComponentsWithStats(b, 8)
        obs = np.zeros_like(b)
        for i in range(1, n):
            x, yy, w, h, a = st[i]
            if a < 50 or x <= 2 or yy <= 2 or x + w >= 510 or yy + h >= 510:
                continue
            if np.hypot(cn[i][0] - u0, cn[i][1] - v0) < 25:
                obs |= (lab == i).astype(np.uint8)
        if obs.sum() == 0:
            continue
        ring = (cv2.dilate(obs, np.ones((11, 11), np.uint8)) > 0) & (obs == 0) & (~m)
        # disk projection with 4x supersampling
        pc2 = (ring3 - C) @ R
        if np.any(pc2[:, 2] >= -1e-6):
            continue
        us = 256 * pc2[:, 0] / (-pc2[:, 2]) + 256; vs = -256 * pc2[:, 1] / (-pc2[:, 2]) + 256
        S = 4
        poly = np.stack([us * S, vs * S], 1).astype(np.int32)
        m4 = np.zeros((512 * S, 512 * S), np.uint8)
        cv2.fillPoly(m4, [poly], 1)
        soft = cv2.resize(m4.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)
        vis = (~m).astype(np.float32)
        disk_vis = soft * vis
        diskA = float(disk_vis.sum()); obsA = float(obs.sum())
        inter = float((soft * obs).sum())
        iou = inter / max(diskA + obsA - inter, 1e-9)
        missed = float((obs * (1 - soft)).sum() / max(obsA, 1e-9))
        over = float((disk_vis * (1 - obs)).sum() / max(diskA, 1e-9))
        occl = float((soft * m).sum() / max(float(soft.sum()), 1e-9))
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32).mean(-1)
        np.savez_compressed(os.path.join(OUT, f"near_{j:03d}.npz"), img=pred.astype(np.float32))
        ring_in = float((pred * soft * ring).sum())
        ring_out = float((pred * (1 - soft) * ring).sum())
        core_pred = float(pred[obs > 0].mean()); core_obs = float(y[obs > 0].mean())
        row = {"j": j, "obs_area": int(obsA), "disk_area": diskA, "disk_occluded_frac": occl,
               "iou": iou,
               "missed_frac": missed, "over_frac": over,
               "ring_inside": ring_in, "ring_outside": ring_out,
               "ring_inside_share": ring_in / max(ring_in + ring_out, 1e-9),
               "core_pred": core_pred, "core_obs": core_obs,
               "obs_ring_mean": float(y[ring].mean()) if ring.any() else None,
               "pred_ring_mean": float(pred[ring].mean()) if ring.any() else None}
        rep["per_frame"].append(row)
        print(json.dumps(row, default=float), flush=True)
    if rep["per_frame"]:
        keys = ["iou", "missed_frac", "over_frac", "disk_occluded_frac", "ring_inside", "ring_outside",
                "ring_inside_share", "core_pred", "core_obs"]
        rep["means"] = {k: float(np.mean([r[k] for r in rep["per_frame"]])) for k in keys}
        rep["means"]["obs_area"] = float(np.mean([r["obs_area"] for r in rep["per_frame"]]))
        rep["means"]["disk_area"] = float(np.mean([r["disk_area"] for r in rep["per_frame"]]))
    env.set_gs(None, None, s, None)
    gq.query_indexed = orig_q
    json.dump(rep, open(os.path.join(OUT, "disk_projection.json"), "w"), indent=2)
    print(json.dumps(rep.get("means", {}), indent=1), flush=True)


if __name__ == "__main__":
    main()
