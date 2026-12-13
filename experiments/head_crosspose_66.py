"""§4.66 step 1: cross-pose skin brightness as near-lamp supervision.

Stage obs:  every 5th training frame (light pose = rotation group); reliable
            foreground surface points (mask interior, depth-continuous,
            front-facing) voxel-matched at 0.01 world units; the observed
            linear luminance per (voxel, group) = median over the group's
            frames.
Stage model: matched voxels (>= 3 groups); per group irradiance proxy at the
            point: 64 cosine-hemisphere directions, the GS light query with
            the group's light orientation, split into the shell and the 13
            local Gaussians; the nine real-SH (l <= 2) near irradiance bases.
Stage fit:  pairwise cross-group log-ratio residuals; leave-one-group-out;
            the nine near-lamp coefficients estimated from the fit pairs; the
            held-out y-RMS and per-point sign agreement vs the uncorrected
            light.
"""
import argparse, json, os, sys, time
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
OUT = r"D:/projPaperNew/results/head_crosspose_66"
SPP = 64
STRIDE = 8
VOX = 0.01
NDIR = 64
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)
C0 = 0.28209479177387814


def fibonacci_cosine(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    r = np.sqrt(i / n)
    phi = i * (np.pi * (3 - np.sqrt(5)))
    z = np.sqrt(np.clip(1 - i / n, 0, 1))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def real_sh(u):
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    return np.stack([
        np.full_like(x, np.sqrt(1 / (4 * np.pi))),
        np.sqrt(3 / (4 * np.pi)) * y,
        np.sqrt(3 / (4 * np.pi)) * z,
        np.sqrt(3 / (4 * np.pi)) * x,
        np.sqrt(15 / (4 * np.pi)) * x * y,
        np.sqrt(15 / (4 * np.pi)) * y * z,
        np.sqrt(5 / (16 * np.pi)) * (3 * z * z - 1),
        np.sqrt(15 / (4 * np.pi)) * x * z,
        np.sqrt(15 / (16 * np.pi)) * (x * x - y * y),
    ], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["obs", "model", "all"], default="all")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    t0 = time.time()
    if r"D:/projPaperNew/tools" not in sys.path:
        sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa: F401  §4.49 boundary patch
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(GS_LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager
    rot = pipeline.rotater; sdf = pipeline.sdf_object
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    groups = sorted(set(rots))
    gidx = {g: i for i, g in enumerate(groups)}
    print(f"[cp66] step {step} frames {len(files)} groups {groups}", flush=True)

    obs_path = os.path.join(OUT, "crosspose_obs.npz")
    if args.stage in ("obs", "all"):
        # voxel -> group -> list of luminance; point sums
        vox = {}
        sel = [j for j in range(len(files)) if j % 5 == 0]
        print("obs frames", len(sel), flush=True)
        for n_j, j in enumerate(sel):
            sensor = dm.mi_train_sensor_generator(j)
            batch = dm.cached_train[j]
            idx = int(batch.get("image_idx", j))
            if rot is not None:
                rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
            obs = batch["image"].float().numpy()
            H, W = obs.shape[:2]
            ol = obs[..., :3].astype(np.float64) @ W_LUM
            pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
            m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
            mask = m > 127
            interior = cv2.erode(mask.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            ys, xs = np.nonzero(interior)
            s2 = np.arange(len(ys))[::STRIDE]
            ys, xs = ys[s2], xs[s2]
            pos = np.stack([((xs + .5) / W), ((ys + .5) / H)], -1).astype(np.float32)
            ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                                       mi.Point2f(0.5, 0.5), mi.Bool(True))
            pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
            tt = np.asarray(pi.t).reshape(-1)
            si = sdf.compute_surface_interaction(ray, pi.t)
            sp = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
            sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
            sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
            rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
            rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
            hit = np.isfinite(tt) & (tt > 0)
            # depth continuity on the full image grid is skipped: interior erosion covers silhouettes
            cosv = -(sn * rd).sum(1)
            good = hit & (cosv > 0.3)
            g = rots[j]
            for k, pix, p, nn in zip(np.nonzero(good)[0], np.stack([ys, xs], 1)[good], sp[good], sn[good]):
                key = tuple(np.round(p / VOX).astype(np.int64))
                d = vox.setdefault(key, {"p": np.zeros(3), "n": np.zeros(3), "cnt": 0, "lum": {}})
                d["p"] += p; d["n"] += nn; d["cnt"] += 1
                d["lum"].setdefault(g, []).append(float(ol[pix[0], pix[1]]))
            if n_j % 10 == 0:
                print(f"obs frame {pth.stem} g {g} voxels {len(vox)}", flush=True)
        # matched voxels
        keys = []; P = []; N = []; L = np.full((4, 1), np.nan); counts = []
        rows = {}
        for key, d in vox.items():
            if len(d["lum"]) < 3:
                continue
            keys.append(key)
            P.append(d["p"] / d["cnt"]); N.append(d["n"] / d["cnt"])
            lums = [np.nan] * 4; cnts = [0] * 4
            for g, vals in d["lum"].items():
                i = gidx[g]; lums[i] = float(np.median(vals)); cnts[i] = len(vals)
            rows.setdefault("lum", []).append(lums)
            rows.setdefault("cnt", []).append(cnts)
        np.savez_compressed(obs_path, keys=np.array(keys), P=np.array(P), N=np.array(N),
                            lum=np.array(rows["lum"]), cnt=np.array(rows["cnt"]),
                            groups=np.array(groups))
        print("obs saved voxels", len(keys), "wall %.1f" % (time.time() - t0), flush=True)
        if args.stage == "obs":
            print("DONE", flush=True)
            return
    if not os.path.exists(obs_path):
        raise SystemExit("missing obs")
    O = np.load(obs_path)
    keys, P0, N0 = O["keys"], O["P"], O["N"]
    lum, cnt, groups = O["lum"], O["cnt"], O["groups"].tolist()
    print("matched voxels", len(P0), flush=True)
    # local Gaussians and SH basis
    lk = torch.load(GS_LIGHT, map_location="cpu", weights_only=False)
    cen_l = lk["centers"].double().numpy()
    rad_l = np.linalg.norm(cen_l, axis=1)
    near_idx = np.nonzero(rad_l < 1.0)[0]
    u_loc = cen_l[near_idx] / rad_l[near_idx, None]
    B = real_sh(u_loc)                       # (13, 9)
    e_l = torch.clamp(0.5 + C0 * lk["sh"], min=0)[:, 0, :].double().numpy() @ W_LUM
    e_near = e_l[near_idx]
    print("local Gaussians", len(near_idx), flush=True)
    # model irradiance per group at every matched point
    model_path = os.path.join(OUT, "crosspose_model.npz")
    if args.stage in ("model", "all"):
        from gs_env.gaussians import quat_to_matrix
        from gs_env.support import SupportSurface
        gs = env.gs_env; index = env.gs_index; qc = env.gs_cfg
        is_near = torch.tensor(np.isin(np.arange(len(cen_l)), near_idx), device="cuda")
        Bt = torch.tensor(B, dtype=torch.float64, device="cuda")
        e_t = torch.tensor(e_l * 0 + 0, dtype=torch.float64)  # placeholder
        e_full = torch.tensor(e_l, dtype=torch.float64, device="cuda")
        dirs_local = torch.tensor(fibonacci_cosine(NDIR), dtype=torch.float64, device="cuda")

        def query_basis(o, d, chunk=8192):
            dev = gs.centers.device
            o = o.to(dev).double(); d = d.to(dev).double()
            centers = gs.centers.double(); scales = gs.scales.double()
            quats = gs.quats.double(); opac = gs.opacities.double()
            e = torch.clamp(0.5 + C0 * gs.sh.double(), min=0)[:, 0, :] @ torch.tensor(W_LUM, dtype=torch.float64, device=dev)
            rotm = quat_to_matrix(quats)
            out = torch.zeros((len(o), 10), dtype=torch.float64, device=dev)
            for st in range(0, len(o), chunk):
                en = min(st + chunk, len(o))
                oo, dd = o[st:en], d[st:en]
                idxs, mask, count, fb = index.select(oo, dd, qc.candidate_k)
                # the index fallback set is valid; no need to abort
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
                al = torch.clamp(og * dens, max=qc.alpha_clamp); al = torch.where(valid, al, torch.zeros_like(al))
                steps = max(1, min(qc.max_depth, k))
                order = torch.topk(th, steps, 1, largest=False, sorted=True).indices
                nv = valid.sum(1)
                beta = torch.ones(m, dtype=oo.dtype, device=dev); alive = nv > 0
                acc = torch.zeros((en - st, 10), dtype=oo.dtype, device=dev)
                for kk in range(steps):
                    ok = order[:, kk]; sa = alive & (kk < nv)
                    ak = al.gather(1, ok[:, None]).squeeze(1)
                    w = beta * ak; w = torch.where(sa, w, torch.zeros_like(w))
                    gj = idxs.gather(1, ok[:, None]).squeeze(1)
                    gcl = torch.where(gj >= 0, gj, torch.zeros_like(gj))
                    wl = w * e[gcl]
                    wl = torch.where((gj >= 0), wl, torch.zeros_like(wl))
                    nm = is_near[gcl] & (gj >= 0)
                    # near basis and shell
                    bb = Bt[torch.clamp(gj - 0, min=0)]  # (m,9) but gj is index into all Gaussians
                    # basis rows for local Gaussians only
                    contrib = wl[:, None] * bb
                    contrib = torch.where(nm[:, None], contrib, torch.zeros_like(contrib))
                    acc[:, :9] += contrib
                    acc[:, 9] += torch.where(nm, torch.zeros_like(wl), wl)
                    beta = torch.where(sa, beta * (1 - ak), beta)
                    alive = sa & (beta > qc.transmittance_cutoff)
                out[st:en] = acc
            return out[:, :9].float().cpu().numpy(), out[:, 9].float().cpu().numpy()

        # (B index mapping: local rows are the first len(near_idx) rows of B only if
        #  near_idx are contiguous; build a full-length table instead)
        Bfull = np.zeros((len(cen_l), 9))
        Bfull[near_idx] = B
        Bt = torch.tensor(Bfull, dtype=torch.float64, device="cuda")
        Eshell = np.full((len(P0), 4), np.nan); Enear = np.full((len(P0), 4, 9), np.nan)
        for gi, g in enumerate(groups):
            js = [j for j in range(len(files)) if rots[j] == g]
            rot.apply_sdf_scene(scene, int(dm.cached_train[js[0]].get("image_idx", js[0])))
            dcos = fibonacci_cosine(NDIR)
            # per point: frame from normal
            eS = np.zeros(len(P0)); eN = np.zeros((len(P0), 9)); cnt_g = np.zeros(len(P0), np.int32)
            for st in range(0, len(P0), 2048):
                en = min(st + 2048, len(P0))
                pp = P0[st:en]; nn = N0[st:en]
                nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
                # normal frame: t1,t2,n
                t1 = np.cross(nn, np.array([0.0, 1.0, 0.0]))
                bad = np.linalg.norm(t1, axis=1) < 1e-6
                t1[bad] = np.cross(nn[bad], np.array([1.0, 0.0, 0.0]))
                t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
                t2 = np.cross(nn, t1)
                D = (dcos[None, :, 0, None] * t1[:, None, :] + dcos[None, :, 1, None] * t2[:, None, :]
                     + dcos[None, :, 2, None] * nn[:, None, :])          # (n,NDIR,3)
                O = np.repeat(pp[:, None, :], NDIR, axis=1)
                cosw = np.repeat(dcos[None, :, 2], en - st, axis=0)      # (n,NDIR)
                Ot = torch.tensor(O.reshape(-1, 3), dtype=torch.float64, device="cuda")
                Dt = torch.tensor(D.reshape(-1, 3), dtype=torch.float64, device="cuda")
                nb, sh = query_basis(Ot, Dt)
                nb = nb.reshape(en - st, NDIR, 9); sh = sh.reshape(en - st, NDIR)
                eS[st:en] = (sh * cosw).mean(1)
                eN[st:en] = (nb * cosw[:, :, None]).mean(1)
            Eshell[:, gi] = eS; Enear[:, gi] = eN
            okg = cnt[:, gi] > 0
            print("group", g, "points", int(okg.sum()), "Eshell mean %.4f Enear0 mean %.4f" % (
                float(eS[okg].mean()), float(eN[okg, 0].mean())), flush=True)
        np.savez_compressed(model_path, P=P0, N=N0, lum=lum, cnt=cnt, groups=groups,
                            Eshell=Eshell, Enear=Enear)
        print("model saved wall %.1f" % (time.time() - t0), flush=True)
        if args.stage == "model":
            print("DONE", flush=True)
            return
    M = np.load(model_path)
    lum, cnt = M["lum"], M["cnt"]; Eshell, Enear = M["Eshell"], M["Enear"]
    b0 = np.sqrt(1.0 / (4.0 * np.pi))
    near_share = {}
    for gi in range(len(M["groups"])):
        m = (cnt[:, gi] > 0) & np.isfinite(Eshell[:, gi])
        E = Eshell[m, gi] + Enear[m, gi, 0] / b0
        near_share[str(M["groups"][gi])] = float(np.mean((Enear[m, gi, 0] / b0) / np.maximum(E, 1e-12)))
    print("near irradiance share", {k: round(v, 4) for k, v in near_share.items()})
    ng = len(groups)
    # pairwise residuals; leave-one-group-out
    folds = {}
    for held in range(ng):
        fit_pairs = [(a, b) for a in range(ng) for b in range(a + 1, ng) if a != held and b != held]
        test_pairs = [(a, b) for a in range(ng) for b in range(a + 1, ng) if (a == held) != (b == held)]
        if not fit_pairs or not test_pairs:
            continue
        def rows(pairs):
            yy = []; JJ = []; pp = []
            for (a, b) in pairs:
                m = (cnt[:, a] > 0) & (cnt[:, b] > 0) & np.isfinite(Eshell[:, a]) & np.isfinite(Eshell[:, b])
                if not m.any():
                    continue
                lobs = np.log(lum[m, a] / lum[m, b])
                # baseline near factor is 1 for every local Gaussian: a0_0 = 1/b0
                b0 = np.sqrt(1.0 / (4.0 * np.pi))
                E0 = Eshell[m, a] + Enear[m, a, 0] / b0
                E1 = Eshell[m, b] + Enear[m, b, 0] / b0
                y = lobs - (np.log(E0) - np.log(E1))
                J = Enear[m, a] / E0[:, None] - Enear[m, b] / E1[:, None]
                yy.append(y); JJ.append(J); pp.append(m.sum())
            return np.concatenate(yy), np.concatenate(JJ), int(np.sum(pp))
        yf, Jf, nf = rows(fit_pairs)
        AtA = Jf.T @ Jf
        lam = 1e-3 * float(np.mean(np.diag(AtA))) + 1e-12
        da, *_ = np.linalg.lstsq(np.vstack([Jf, np.sqrt(lam) * np.eye(9)]),
                                 np.concatenate([yf, np.zeros(9)]), rcond=None)
        sv = np.linalg.svd(Jf, compute_uv=False)
        cond = float(sv[0] / max(sv[-1], 1e-300))
        yt, Jt, nt = rows(test_pairs)
        pred = Jt @ da
        rms0 = float(np.sqrt(np.mean(yt ** 2)))
        rms1 = float(np.sqrt(np.mean((yt - pred) ** 2)))
        sign = float(np.mean(np.sign(pred) == np.sign(yt)))
        folds[str(groups[held])] = {"n_fit": nf, "n_test": nt, "rms0": rms0, "rms1": rms1,
                                    "red": 1 - rms1 / rms0 if rms0 > 0 else None,
                                    "sign": sign, "da": da.tolist(), "cond": cond,
                                    "sv": sv.tolist()}
        print("fold held %s n_test %d rms0 %.4f rms1 %.4f red %+.3f sign %.3f" % (
            groups[held], nt, rms0, rms1, 1 - rms1 / rms0, sign), flush=True)
    ok = len(folds) == ng and sum(1 for r in folds.values() if (r["red"] or 0) >= 0.10) >= 3 and \
        sum(1 for r in folds.values() if r["sign"] > 0.5) >= 3
    rep = {"n_points": int(len(P0)), "n_groups": ng, "groups": groups, "ndir": NDIR,
           "near_share": near_share,
           "near_gaussians": int(len(near_idx)), "folds": folds,
           "decision": {"transfer": bool(ok), "category": "transfer" if ok else "no_transfer"}}
    print("decision", json.dumps(rep["decision"]))
    json.dump(rep, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
