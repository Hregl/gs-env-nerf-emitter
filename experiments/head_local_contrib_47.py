"""§4.47: per-local-Gaussian contributions to camera core, camera ring and
the frozen-object foreground, on the 164 training side.

Uses the verified linear split: the g=0.91 ellipse light, its boundary, the
13 local Gaussians and the shell.  Camera core/ring contributions come from
the observed bright-region rays; foreground contributions come from the
frozen Head object's real shading paths (1-spp dumps), re-queried with the
ellipse light per Gaussian.  Shell contributions are kept separate.
"""
import json, math, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
INFO = r"D:/projPaperNew/results/head_geom_split_43/split.json"
LIGHT = r"D:/projPaperNew/results/head_near_gain_46/head_ellipse_g091.pt"
OUT = r"D:/projPaperNew/results/head_local_contrib_47"
FRAMES = [44, 0, 55, 89, 105, 95, 160, 170]
C0 = 0.28209479177387814


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    info = json.load(open(INFO)); val = set(info["val_frames"])
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    depth = float(info["depth"])
    ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    a_e, b_e, phi = ge["a"], ge["b"], ge["phi"]
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2; f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    centers = ck["centers"].double().cuda(); scales = ck["scales"].double().cuda()
    quats = ck["quats"].double().cuda(); opac = ck["opacities"].double().cuda()
    sh = ck["sh"].double().cuda()
    e_all = torch.clamp(0.5 + C0 * sh, min=0)[:, 0, :]
    rad = centers.norm(dim=1)
    local_idx = torch.nonzero(rad < 1.0).flatten()
    n_local = int(len(local_idx))
    print("local", n_local, "shell", int((rad >= 1.0).sum()), flush=True)
    rotm = quat_to_matrix(quats)
    ix = AngularIndex(GaussianEnv(centers, scales, quats, opac, sh), (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    cen_t = torch.tensor(cen, dtype=torch.float64, device="cuda")
    u_t = torch.tensor(u, dtype=torch.float64, device="cuda")
    f1t = torch.tensor(f1, dtype=torch.float64, device="cuda"); f2t = torch.tensor(f2, dtype=torch.float64, device="cuda")

    def contribs(o, d):
        """per-local-Gaussian and shell contributions (luminance) for rays o,d (GL)."""
        ot = torch.tensor(o).double().cuda(); dt = torch.tensor(d).double().cuda()
        n = len(ot)
        loc = torch.zeros((n, n_local), dtype=torch.float64, device="cuda")
        shell = torch.zeros(n, dtype=torch.float64, device="cuda")
        for st in range(0, n, 16384):
            en = min(st + 16384, n); oo, dd = ot[st:en], dt[st:en]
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
            nv = valid.sum(1); beta = torch.ones(m, dtype=oo.dtype, device="cuda"); alive = nv > 0
            du = dd @ u_t; t = ((cen_t - oo) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
            x = oo + t[:, None] * dd; dx = x - cen_t; X = dx @ f1t; Y = dx @ f2t
            outside = (du > 1e-6) & (t > 0) & (((X / a_e) ** 2 + (Y / b_e) ** 2) > 1.0)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv); ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                isloc = (rad[torch.where(gj >= 0, gj, torch.zeros_like(gj))] < 1.0)
                w = torch.where(isloc & outside, torch.zeros_like(w), w)
                gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                contrib = torch.where((gj >= 0)[:, None], w[:, None] * e_all[gcl], torch.zeros_like(e_all[gcl])).mean(-1)
                # local rows: accumulate per local index; shell: sum
                for li in range(n_local):
                    gi = int(local_idx[li])
                    msk = (gcl == gi) & isloc
                    loc[st:en, li] += torch.where(msk, contrib, torch.zeros_like(contrib))
                shell[st:en] += torch.where(isloc, torch.zeros_like(contrib), contrib)
                beta = torch.where(sa, beta * (1 - ak), beta); alive = sa & (beta > qc.transmittance_cutoff)
        return loc.cpu().numpy(), shell.cpu().numpy()

    rep = {"frames": FRAMES, "n_local": n_local, "per_gaussian": None}
    loc_emis = e_all[local_idx, 0].cpu().numpy()
    C = np.zeros(n_local); R = np.zeros(n_local); F = np.zeros(n_local)
    Cs = Rs = Fs = 0.0
    n_fg_paths = 0
    for j in FRAMES:
        if j in val:
            print("skip val", j); continue
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = img.mean(-1); bgmask = ~m
        M = dm.mi_train_dataset.cameras.camera_to_worlds.numpy()[j]; Rm, Cm = M[:3, :3], M[:3, 3]
        pc = (cen - Cm) @ Rm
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
        # camera core/ring rays
        for msk, arr in ((core, "C"), (ring, "R")):
            ys, xs = np.nonzero(msk)
            if len(xs) == 0:
                continue
            pos = mi.Point2f(((xs + .5) / 512).astype(np.float32), ((ys + .5) / 512).astype(np.float32))
            r, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
            o = np.asarray(r.o).reshape(-1, 3).astype(np.float32); d = np.asarray(r.d).reshape(-1, 3).astype(np.float32)
            inv = env.world_transform().inverse()
            p = inv.transform_affine(mi.Point3f(*[o[:, c] for c in range(3)]))
            dv = inv.transform_affine(mi.Vector3f(*[d[:, c] for c in range(3)]))
            p_gl = np.stack([np.asarray(p.z), np.asarray(p.x), np.asarray(p.y)], 1).astype(np.float64)
            p_gl = (p_gl * 2 - 1) * s
            d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
            d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
            L, S = contribs(p_gl, d_gl)
            if arr == "C":
                C += L.sum(0); Cs += float(S.sum())
            else:
                R += L.sum(0); Rs += float(S.sum())
        # foreground paths
        pre = os.path.join(OUT, f"dump_{j:03d}_")
        for f in os.listdir(OUT):
            if f.startswith(f"dump_{j:03d}_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        os.environ.pop("HL_DUMP", None)
        P, W, WT, PX, PY = [], [], [], [], []
        for f in sorted(os.listdir(OUT)):
            if f.startswith(f"dump_{j:03d}_") and f.endswith(".npz"):
                with np.load(os.path.join(OUT, f)) as z:
                    P.append(z["p"]); W.append(z["wi"]); WT.append(z["w"]); PX.append(z["px"]); PY.append(z["py"])
        P = np.concatenate(P); W = np.concatenate(W); WT = np.concatenate(WT); PX = np.concatenate(PX); PY = np.concatenate(PY)
        ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
        fg = np.zeros(len(P), bool)
        fg[ok] = m[PY[ok], PX[ok]]
        P, W, WT, PX, PY = P[fg], W[fg], WT[fg], PX[fg], PY[fg]
        n_fg_paths += len(P)
        q = env.world_transform().inverse().transform_affine(mi.Point3f(*[P[:, c].astype(np.float32) for c in range(3)]))
        dv = env.world_transform().inverse().transform_affine(mi.Vector3f(*[(-W[:, c]).astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(q.z), np.asarray(q.x), np.asarray(q.y)], 1).astype(np.float64); p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        wlum = WT.mean(-1)
        L, S = contribs(p_gl, d_gl)
        F += (L * wlum[:, None]).sum(0); Fs += float((S * wlum).sum())
        print("frame", j, "fg paths", len(P), "core/ring done", flush=True)
    rows = []
    for li in range(n_local):
        rows.append({"local_index": li, "global_row": int(local_idx[li]),
                     "emission": float(loc_emis[li]),
                     "core": float(C[li]), "ring": float(R[li]), "foreground": float(F[li]),
                     "core_per_emission": float(C[li] / max(loc_emis[li], 1e-12)),
                     "ring_per_emission": float(R[li] / max(loc_emis[li], 1e-12)),
                     "fg_per_emission": float(F[li] / max(loc_emis[li], 1e-12))})
    tot = {"emission": float(loc_emis.sum()), "core": float(C.sum()), "ring": float(R.sum()),
           "foreground": float(F.sum()), "shell_core": Cs, "shell_ring": Rs, "shell_foreground": Fs,
           "n_fg_paths": int(n_fg_paths)}
    # proportionality / exchange opportunity
    if tot["core"] > 0 and tot["foreground"] > 0:
        for r in rows:
            r["core_share"] = r["core"] / tot["core"]
            r["fg_share"] = r["foreground"] / max(tot["foreground"], 1e-12)
            r["ring_share"] = r["ring"] / max(tot["ring"], 1e-12)
            r["emission_share"] = r["emission"] / max(tot["emission"], 1e-12)
            r["selectivity_fg_per_core"] = (r["fg_share"] / max(r["core_share"], 1e-12))
            r["selectivity_ring_per_core"] = (r["ring_share"] / max(r["core_share"], 1e-12))
    rep["per_gaussian"] = rows; rep["totals"] = tot
    json.dump(rep, open(os.path.join(OUT, "contrib.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
