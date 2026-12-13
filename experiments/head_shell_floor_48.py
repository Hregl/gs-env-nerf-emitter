"""§4.48 step 1: fixed-shell error floor against the observation.

For the 8 training diagnostic frames and the 16 internal-validation frames:
render shell-only (S) and near-only (N) for the g=0.91 ellipse light, and
report per frame Y (observed linear luminance), S, S+N, the shell-only
positive excess mean[max(S-Y,0)], the full positive excess, and the S>Y pixel
fraction - all on the same foreground mask and linear-luminance aggregation.
"""
import json, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
INFO = r"D:/projPaperNew/results/head_geom_split_43/split.json"
LIGHT = r"D:/projPaperNew/results/head_near_gain_46/head_ellipse_g091.pt"
OUT = r"D:/projPaperNew/results/head_shell_floor_48"
TRAIN = [44, 0, 55, 89, 105, 95, 160, 170]
SPP = 64
C0 = 0.28209479177387814
B = {"mode": "ellipse"}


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
        f1 = torch.tensor(B["f1"], dtype=torch.float64, device=dev)
        f2 = torch.tensor(B["f2"], dtype=torch.float64, device=dev)
        a_, b_ = B["a"], B["b"]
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
            x = oo + t[:, None] * dd; dx = x - cen; X = dx @ f1; Yc = dx @ f2
            outside = (du > 1e-6) & (t > 0) & (((X / a_) ** 2 + (Yc / b_) ** 2) > 1.0)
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
    info = json.load(open(INFO)); val = info["val_frames"]
    cen = np.array(info["boundary_center"]); u = np.array(info["boundary_u"])
    ge = json.load(open(r"D:/projPaperNew/results/head_ellipse_geometry_43/geometry.json"))["ellipse_params"]
    a_e, b_e, phi = ge["a"], ge["b"], ge["phi"]
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    B.update({"cen": cen.tolist(), "u": u.tolist(),
              "f1": (np.cos(phi) * e1 + np.sin(phi) * e2).tolist(),
              "f2": (-np.sin(phi) * e1 + np.cos(phi) * e2).tolist(), "a": a_e, "b": b_e})
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    rep = {"train_frames": TRAIN, "val_frames": val, "spp": SPP, "rows": {"train": [], "val": []}}
    for seed_frames, key in ((TRAIN, "train"), (val, "val")):
        for j in seed_frames:
            img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            Y_obs = img.mean(-1)
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            imgs = {}
            for mode in ("near", "shell"):
                cs, ss, qs, os_, sh = variant(ck, mode)
                gs = GaussianEnv(cs, ss, qs, os_, sh)
                ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
                qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                                 candidate_k=min(ix.k_bin, max(64, ix.k_req)))
                env.set_gs(gs, qc, s, ix)
                imgs[mode] = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32).mean(-1)
            S = imgs["shell"]; N = imgs["near"]; F = S + N
            msk = m
            row = {"j": j, "Y": float(Y_obs[msk].mean()), "S": float(S[msk].mean()), "F": float(F[msk].mean()),
                   "N": float(N[msk].mean()),
                   "floor_mean": float(np.maximum(S - Y_obs, 0)[msk].mean()),
                   "full_excess_mean": float(np.maximum(F - Y_obs, 0)[msk].mean()),
                   "signed_full": float((F - Y_obs)[msk].mean()),
                   "S_gt_Y_frac": float((S > Y_obs)[msk].mean())}
            rep["rows"][key].append(row)
            print(key, json.dumps(row, default=float), flush=True)
    for key in ("train", "val"):
        rows = rep["rows"][key]
        rep[key + "_means"] = {k: float(np.mean([r[k] for r in rows])) for k in
                               ("Y", "S", "F", "N", "floor_mean", "full_excess_mean", "signed_full", "S_gt_Y_frac")}
    json.dump(rep, open(os.path.join(OUT, "floor.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("train_means", "val_means")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
