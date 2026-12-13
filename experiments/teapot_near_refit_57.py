"""§4.57 freeze the original shell and re-estimate only the 63 near lamps.

Geometry: the candidate's 4,620 Gaussians (4,557 shell + 63 local).
Shell emission: the original-rule control's values (the §4.56 swap).
Near emission: solved here, non-negative, on the same 164 build views, the
same 2,507,584 rays and weights as the light builds.

For every ray the query is evaluated with the full geometry (the near lamps'
opacity, occlusion and order preserved) but with the near emission zero:
b = the shell's emitted radiance along the ray (with the frozen shell
emission).  The near weights w_j (beta * alpha) are accumulated and the
non-negative least squares

    Y - b = sum_j w_j e_j,   e_j >= 0

is solved with the same FISTA scheme and ridge (per channel).  Negative
residuals are kept; the non-negativity is on the near emission only.
"""
import json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/"
       "sdf-nerfacto/v1/config.yml")
ORIG = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_original.pt"
CAND = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_bounded.pt"
OUT = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_nearrefit.pt"
REPORT = r"D:/projPaperNew/results/teapot_bounded_light_54/nearrefit_report.json"
C0 = 0.28209479177387814
BLOCK, STRIDE = 64, 16
POSITIONS = [4, 15, 26, 37]
FISTA = 20000


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    t0 = time.time()
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"; cfg.load_step = 1999
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); s = float(pipeline.scene_scale)
    dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    build = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        build += [j for j in js if j not in val]
    print("build views", len(build), flush=True)
    o = torch.load(ORIG, map_location="cpu", weights_only=False)
    c = torch.load(CAND, map_location="cpu", weights_only=False)
    near_o = o["centers"].norm(dim=1) < 1.2
    n_shell = int(c["meta"]["n_shell"])
    n_local = int(c["centers"].shape[0] - n_shell)
    assert (o["centers"][~near_o] - c["centers"][:n_shell]).abs().max() == 0
    geom = {k: c[k].double().cuda() for k in ("centers", "scales", "quats", "opacities")}
    sh0 = torch.zeros((int(c["centers"].shape[0]), 1, 3), dtype=torch.float64, device="cuda")
    gs = GaussianEnv(geom["centers"], geom["scales"], geom["quats"], geom["opacities"], sh0)
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    print("N", gs.centers.shape[0], "k", qcfg.candidate_k, flush=True)
    centers = gs.centers.double(); scales = gs.scales.double(); quats = gs.quats.double()
    opac = gs.opacities.double(); rotm = quat_to_matrix(quats)
    e_shell = torch.clamp(0.5 + C0 * o["sh"][~near_o, 0, :].double(), min=0).cuda()
    A = torch.zeros(n_local * n_local, dtype=torch.float64, device="cuda")
    bb = torch.zeros(n_local, 3, dtype=torch.float64, device="cuda")
    n_rays = n_lamp = 0
    t_obs = t_w = 0.0

    def process(o_gl, d_gl, y, wt):
        nonlocal n_rays
        for st in range(0, len(o_gl), 4096):
            en = min(st + 4096, len(o_gl))
            oo, dd = o_gl[st:en], d_gl[st:en]
            idxs, mask, count, fb = ix.select(oo, dd, qcfg.candidate_k)
            if bool(fb.any()):
                raise RuntimeError("index fallback")
            m, k = idxs.shape
            cg = centers[idxs]; sg = scales[idxs]; rg = rotm[idxs]; og = opac[idxs]
            o_l = torch.einsum("mkj,mkji->mki", oo[:, None, :] - cg, rg) / sg
            d_l = torch.einsum("mj,mkji->mki", dd, rg) / sg
            sup = SupportSurface("sigma3", dtype=oo.dtype)
            th, valid = sup.hit(o_l, d_l); valid = valid & mask
            th = torch.where(valid, th, torch.full_like(th, float("inf")))
            a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
            tp = -b / torch.clamp(a, min=1e-30)
            pl = o_l + tp[..., None] * d_l; dens = torch.exp(-0.5 * (pl * pl).sum(-1))
            al = torch.clamp(og * dens, max=qcfg.alpha_clamp)
            al = torch.where(valid, al, torch.zeros_like(al))
            steps = max(1, min(qcfg.max_depth, k))
            order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
            nv = valid.sum(1)
            beta = torch.ones(m, dtype=oo.dtype, device=oo.device); alive = nv > 0
            shell_acc = torch.zeros((m, 3), dtype=oo.dtype, device=oo.device)
            near_list = []  # (step, local_ids, w)
            for kk in range(steps):
                ok = order[:, kk]; sa = alive & (kk < nv)
                ak = al.gather(1, ok[:, None]).squeeze(1)
                w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                gj = idxs.gather(1, ok[:, None]).squeeze(1)
                shellm = (gj >= 0) & (gj < n_shell)
                shell_acc += torch.where(shellm[:, None],
                                         w[:, None] * e_shell[torch.where(shellm, gj, torch.zeros_like(gj))],
                                         torch.zeros_like(shell_acc))
                nm = gj >= n_shell
                if bool(nm.any()):
                    near_list.append((torch.where(nm, gj - n_shell, torch.full_like(gj, -1)),
                                      torch.where(nm, w, torch.zeros_like(w))))
                beta = torch.where(sa, beta * (1 - ak), beta)
                alive = sa & (beta > qcfg.transmittance_cutoff)
            residual = y[st:en] - shell_acc
            ww = wt[st:en]
            for lid, w in near_list:
                validn = lid >= 0
                gl = torch.where(validn, lid, torch.zeros_like(lid))
                A.index_add_(0, gl * n_local + gl, ww * w * w * validn)
                bb.index_add_(0, gl, (ww * w * validn)[:, None] * residual)
            if len(near_list) >= 2:
                l1, w1 = near_list[0]; l2, w2 = near_list[1]
                v = (l1 >= 0) & (l2 >= 0)
                g1 = torch.where(v, l1, torch.zeros_like(l1)); g2 = torch.where(v, l2, torch.zeros_like(l2))
                cross = ww * w1 * w2 * v
                A.index_add_(0, g1 * n_local + g2, cross)
                A.index_add_(0, g2 * n_local + g1, cross)
            n_rays += int(len(oo))

    for j in build:
        td = time.time()
        img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")), cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[..., 0]
        mask = mask > 128
        obs = img.mean(-1); bg = ~mask
        lamp = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg)
        is_lamp = lamp[rows, cols]
        keep = is_lamp.copy(); w = np.ones(len(rows), np.float64)
        by = (rows // BLOCK) * (512 // BLOCK) + (cols // BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb) == 0:
                continue
            keep[idxb[::STRIDE]] = True
        w[~is_lamp] = STRIDE
        rows, cols = rows[keep], cols[keep]; w = w[keep]
        y = torch.from_numpy(img[rows, cols].astype(np.float64)).cuda()
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        pos = mi.Point2f(((cols + 0.5) / 512.0).astype(np.float32), ((rows + 0.5) / 512.0).astype(np.float32))
        rays, _ = sensor.sample_ray(0.0, 0.0, pos, mi.Point2f(0.5, 0.5))
        oo = np.asarray(rays.o).reshape(-1, 3).astype(np.float32)
        dd = np.asarray(rays.d).reshape(-1, 3).astype(np.float32)
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[oo[:, c] for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[dd[:, c] for c in range(3)]))
        p_gl = torch.stack([torch.from_numpy(np.asarray(p.z)).double(),
                            torch.from_numpy(np.asarray(p.x)).double(),
                            torch.from_numpy(np.asarray(p.y)).double()], 1).cuda()
        p_gl = (p_gl * 2 - 1) * s
        d_gl = torch.stack([torch.from_numpy(np.asarray(dv.z)).double(),
                            torch.from_numpy(np.asarray(dv.x)).double(),
                            torch.from_numpy(np.asarray(dv.y)).double()], 1).cuda()
        d_gl = d_gl / d_gl.norm(dim=1, keepdim=True)
        wt = torch.from_numpy(w).double().cuda()
        t_obs += time.time() - td
        tw = time.time()
        process(p_gl, d_gl, y, wt)
        t_w += time.time() - tw
        n_lamp += int(is_lamp.sum())
        if j % 20 == 0:
            print(f"view {j}: rays {len(p_gl)} lamp {int(is_lamp.sum())} cum {n_rays} ({time.time()-t0:.0f}s)", flush=True)
    print(f"rays {n_rays} lamp {n_lamp}; obs {t_obs:.0f}s weights {t_w:.0f}s", flush=True)
    diag = torch.diagonal(A.reshape(n_local, n_local)).clone()
    ridge = 1e-8 * float(diag.mean())
    A = A.reshape(n_local, n_local) + torch.eye(n_local, dtype=torch.float64, device="cuda") * ridge
    A = 0.5 * (A + A.T)
    x = torch.zeros(n_local, 3, dtype=torch.float64, device="cuda")
    yv = x.clone(); t = 1.0
    v = torch.randn(n_local, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = A @ v; L = float(v.norm()); v /= v.norm()
    L = max(L, 1e-12)
    tsolve = time.time()
    for it in range(FISTA):
        grad = A @ yv - bb
        xn = torch.clamp(yv - grad / L, min=0.0)
        tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        yv = xn + ((t - 1.0) / tn) * (xn - x)
        x = xn; t = tn
    tsolve = time.time() - tsolve
    e_fit = x.clamp(min=0)
    print("near emission mean/max", float(e_fit.mean()), float(e_fit.max()),
          "solve", round(tsolve, 1), flush=True)
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in c.items()}
    sh = c["sh"].clone()
    sh[:n_shell] = o["sh"][~near_o]
    sh[n_shell:] = ((e_fit - 0.5) / C0).float().unsqueeze(1)
    out["sh"] = sh
    meta = dict(c["meta"])
    meta.update({"rule": "nearrefit", "radius": 1.5,
                 "shell_source": "teapot_light_original.pt (frozen)",
                 "near_emission": "non-negative refit on Y-b, same 164 views/rays/weights",
                 "near_emission_mean": float(e_fit.mean()), "near_emission_max": float(e_fit.max()),
                 "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp),
                 "ridge": float(ridge), "fista_iters": FISTA, "solve_s": float(tsolve),
                 "obs_s": float(t_obs), "weights_s": float(t_w),
                 "build_wall_s": float(time.time() - t0)})
    out["meta"] = meta
    torch.save(out, OUT)
    rep = {k: meta[k] for k in ("near_emission_mean", "near_emission_max", "n_rays",
                                "n_lamp_rays", "ridge", "fista_iters", "solve_s",
                                "obs_s", "weights_s", "build_wall_s")}
    json.dump(rep, open(REPORT, "w"), indent=2)
    print(json.dumps(rep, indent=1))
    print("wrote", OUT, "DONE", flush=True)


if __name__ == "__main__":
    main()
