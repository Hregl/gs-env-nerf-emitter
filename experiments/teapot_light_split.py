"""§4.12: is the opposite base-colour update in region 2 driven by the near lamp?

For matched ordinary points in regions 2 and 5, take the real 90/180 path dumps
and split the environment emission into the 51 near-lamp Gaussians and the
remaining 4,557 shell Gaussians.  The split keeps the full geometry (same
centres, scales, opacities, ordering, transmittance and index); only the SH of
the other group is zeroed (emission clamp -> 0).  Reports, per region:
  - per-observation sum(w*Le) for full / near / far and the closure error;
  - the 90->180 change carried by each part;
  - the same with a second dump seed (seed 1).

Outputs: results/teapot_light_split/summary.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DUMPDIR = os.environ.get("LIGHT_SPLIT_DUMP", r"D:/projPaperNew/results/teapot_bc_regions")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
NEAR = r"D:/projPaperNew/results/teapot_light_near_rows.npy"
PAIRS = r"D:/projPaperNew/results/teapot_matched/pairs.npz"
CENT = r"D:/projPaperNew/results/teapot_bc_regions/region_points.npz"
OUT = r"D:/projPaperNew/results/teapot_light_split"
N_PAIRS = 1000
C0 = 0.28209479177387814
SEED = int(os.environ.get("LIGHT_SPLIT_SEED", "0"))


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def main():
    os.makedirs(OUT, exist_ok=True)
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed

    cfg = yaml_load()
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    rot = pipeline.rotater
    dm = pipeline.datamanager

    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    sh = ck["sh"].double()
    near = np.load(NEAR)
    mask = np.zeros(sh.shape[0], bool); mask[near] = True
    sh_near = sh.clone(); sh_near[~torch.from_numpy(mask)] = -0.5 / C0
    sh_far = sh.clone(); sh_far[torch.from_numpy(mask)] = -0.5 / C0
    def build(shv):
        return GaussianEnv(*(ck[k].double().to("cuda") if k != "sh" else shv.to("cuda")
                             for k in ("centers", "scales", "quats", "opacities", "sh")))
    gs_full = build(sh)
    gs_near = build(sh_near)
    gs_far = build(sh_far)
    ix = AngularIndex(gs_full, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def query_many(gs, p_gl, d_gl):
        outs = []
        for st in range(0, len(p_gl), 20000):
            en = min(st + 20000, len(p_gl))
            with torch.no_grad():
                outs.append(query_indexed(gs, torch.tensor(p_gl[st:en]).double().cuda(),
                                          torch.tensor(d_gl[st:en]).double().cuda(),
                                          ix, cfg=qcfg).cpu().numpy())
        return np.concatenate(outs, 0)

    def to_gl(o, d):
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[o[:, c].astype(np.float32) for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[d[:, c].astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(p.z), np.asarray(p.x), np.asarray(p.y)], 1).astype(np.float64)
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        return p_gl, d_gl

    # pixel -> path rows per frame, from the seed-0 dumps
    dump_index = {}
    for f in os.listdir(DUMPDIR):
        if f.startswith("dump_") and f.endswith(".npz"):
            j = int(f.split("_")[1])
            dump_index.setdefault(j, []).append(os.path.join(DUMPDIR, f))
    pixmap = {}
    for j, fs in dump_index.items():
        P, W, WT, PX, PY = [], [], [], [], []
        for f in sorted(fs):
            with np.load(f) as z:
                P.append(z["p"]); W.append(z["wi"]); WT.append(z["w"])
                PX.append(z["px"]); PY.append(z["py"])
        P = np.concatenate(P); W = np.concatenate(W); WT = np.concatenate(WT)
        PX = np.concatenate(PX); PY = np.concatenate(PY)
        ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
        d = {}
        for i in np.nonzero(ok)[0]:
            d.setdefault((int(PY[i]), int(PX[i])), []).append(i)
        pixmap[j] = (P, W, WT, d)

    d = np.load(PAIRS)
    p90, p180 = d["p90"], d["p180"]
    hi90, hi180 = d["hi90"], d["hi180"]
    j90, j180 = d["j90"], d["j180"]
    y90, x90, y180, x180 = d["y90"], d["x90"], d["y180"], d["x180"]
    cent = np.load(CENT)["centroids"]
    reg = ((p90[:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
    reg180 = ((p180[:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
    ordinary = (~hi90) & (~hi180) & (reg == reg180)
    rng = np.random.default_rng(SEED)

    results = {"n_pairs": N_PAIRS, "seed": SEED, "regions": {}}
    for r in (2, 5):
        sel = np.nonzero(ordinary & (reg == r))[0]
        if len(sel) > N_PAIRS:
            sel = rng.choice(sel, N_PAIRS, replace=False)
        rows = []
        # group observations by frame so the rotation is applied once per frame
        by_frame = {}
        for i in sel:
            by_frame.setdefault(int(j90[i]), []).append(("90", i, int(y90[i]), int(x90[i])))
            by_frame.setdefault(int(j180[i]), []).append(("180", i, int(y180[i]), int(x180[i])))
        per_obs = {}
        for j, obs_list in by_frame.items():
            P, W, WT, pmap = pixmap[j]
            if rot is not None:
                rot.apply_sdf_scene(scene, j)
            # collect rows for the needed pixels
            row_list = []
            for tag, i, y, x in obs_list:
                rr = pmap.get((y, x), [])
                row_list.append((tag, i, rr))
            allrows = np.concatenate([np.array(rr, int) for _, _, rr in row_list if len(rr)]) if any(len(rr) for _, _, rr in row_list) else np.array([], int)
            if len(allrows) == 0:
                continue
            p_gl, d_gl = to_gl(P[allrows], W[allrows])
            Lf = query_many(gs_full, p_gl, d_gl)
            Ln = query_many(gs_near, p_gl, d_gl)
            Lr = query_many(gs_far, p_gl, d_gl)
            # split emission sums per observation
            start = 0
            for tag, i, rr in row_list:
                if not len(rr):
                    continue
                rows_here = np.arange(start, start + len(rr)); start += len(rr)
                w = lum(WT[allrows[rows_here]])
                val = {"full": float((w[:, None] * Lf[rows_here]).sum()),
                       "near": float((w[:, None] * Ln[rows_here]).sum()),
                       "far": float((w[:, None] * Lr[rows_here]).sum())}
                per_obs[(tag, int(i))] = val
        def agg(tag):
            v = [per_obs[(tag, int(i))] for i in sel if (tag, int(i)) in per_obs]
            if not v:
                return None
            return {k: float(np.mean([x[k] for x in v])) for k in ("full", "near", "far")}
        a90, a180 = agg("90"), agg("180")
        if a90 and a180:
            results["regions"][str(r)] = {
                "n": len(sel), "obs90": a90, "obs180": a180,
                "closure_90": (a90["near"] + a90["far"]) / max(a90["full"], 1e-12),
                "closure_180": (a180["near"] + a180["far"]) / max(a180["full"], 1e-12),
                "change_full": a90["full"] - a180["full"],
                "change_near": a90["near"] - a180["near"],
                "change_far": a90["far"] - a180["far"],
            }
            print(r, json.dumps(results["regions"][str(r)], indent=1), flush=True)
    json.dump(results, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("wrote", OUT)


def yaml_load():
    import yaml
    from pathlib import Path
    cfgp = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
            "/sdf-nerfacto/v1/eval_config.yml")
    cfg = yaml.load(open(cfgp, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(cfgp)) / "nerfstudio_models"
    return cfg


if __name__ == "__main__":
    main()
