"""§4.11 step 2: four-cell forward on matched surfaces (light pose x view).

For matched ordinary points in regions 2 and 5 (from §4.11 step 1), fix the
hit point, normal, base colour and roughness and compute, with cosine-weighted
hemisphere sampling (M directions, same directions for both light poses):

  E(theta)             view-independent irradiance under light pose theta;
  Lo(theta, wo)        full-material outgoing radiance at view wo.

Poses: theta in {90, 180}; wo from the two matched observations (wo90, wo180).
Reports the light effect at fixed view, the view effect at fixed light, the
real-cell residuals against the observed pixels, and the sign of pred-obs.

Outputs: results/teapot_fourcell/summary.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
MATCH = r"D:/projPaperNew/results/teapot_matched/pairs.npz"
CENT = r"D:/projPaperNew/results/teapot_bc_regions/region_points.npz"
OUT = r"D:/projPaperNew/results/teapot_fourcell"
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
N_PTS = 150
M = 256
SEED = 0


def read_ply_vertices(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if line.strip() == b"end_header":
                break
        h = hdr.decode("ascii", errors="ignore").splitlines()
        nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4"}
        props = []
        for l in h:
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                p = l.split()
                props.append((p[-2], p[-1]))
        sizes = [np.dtype(dt[t]).itemsize for t, _ in props]
        buf = np.frombuffer(f.read(nv * sum(sizes)), dtype=np.uint8).reshape(nv, sum(sizes))
        V = np.zeros((nv, 3))
        names = [n for _, n in props]
        for j, nm in enumerate(("x", "y", "z")):
            k = names.index(nm)
            off = sum(sizes[:k])
            V[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
    return V


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    from scipy.spatial import cKDTree

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    shape = scene.shapes()[0]
    b = shape.bsdf()
    ctx = mi.BSDFContext()
    rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    T = {90: rot.get_mi_transform(rot.id_mapping[90.0]),
         180: rot.get_mi_transform(rot.id_mapping[180.0])}

    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def light_query(theta, p, wi):
        inv = T[theta].inverse()
        p_l = inv.transform_affine(mi.Point3f(*[p[:, c].astype(np.float32) for c in range(3)]))
        w = -wi  # propagation direction from the light to the surface
        d_l = inv.transform_affine(mi.Vector3f(*[w[:, c].astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(p_l.z), np.asarray(p_l.x), np.asarray(p_l.y)], 1)
        d_gl = np.stack([np.asarray(d_l.z), np.asarray(d_l.x), np.asarray(d_l.y)], 1)
        p_gl = (p_gl * 2 - 1) * s
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        with torch.no_grad():
            return query_indexed(gs, torch.tensor(p_gl).double().cuda(),
                                 torch.tensor(d_gl).double().cuda(),
                                 ix, cfg=qcfg).cpu().numpy()

    V = read_ply_vertices(GT_MESH)
    tree = cKDTree(V)
    d = np.load(MATCH)
    p90, p180 = d["p90"], d["p180"]
    c90, c180 = d["c90"], d["c180"]
    hi90, hi180 = d["hi90"], d["hi180"]
    j90, j180 = d["j90"], d["j180"]
    y90, x90, y180, x180 = d["y90"], d["x90"], d["y180"], d["x180"]
    cent = np.load(CENT)["centroids"]
    reg = ((p90[:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
    reg180 = ((p180[:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
    ordinary = (~hi90) & (~hi180) & (reg == reg180)
    rng = np.random.default_rng(SEED)
    frames = {}
    def wo_pix(j, y, x):
        if j not in frames:
            pre = os.path.join(r"../..", "")  # placeholder, filled below
        key = int(j)
        if key not in frames:
            dumps = [f for f in os.listdir(r"D:/projPaperNew/results/teapot_bc_regions")
                     if f.startswith(f"dump_{key:03d}_") and f.endswith(".npz")]
            W = []
            for f in sorted(dumps):
                with np.load(os.path.join(r"D:/projPaperNew/results/teapot_bc_regions", f)) as z:
                    W.append(z["wi"])
            frames[key] = np.concatenate(W, 0)
        return key

    # camera directions are needed per pair; the dump's wi is the direction
    # toward the camera.  Build per-frame maps lazily from the dumps.
    maps = {}
    def wo_at(j, y, x):
        j = int(j)
        if j not in maps:
            dumps = [f for f in os.listdir(r"D:/projPaperNew/results/teapot_bc_regions")
                     if f.startswith(f"dump_{j:03d}_") and f.endswith(".npz")]
            W = []; PX = []; PY = []
            for f in sorted(dumps):
                with np.load(os.path.join(r"D:/projPaperNew/results/teapot_bc_regions", f)) as z:
                    W.append(z["wi"]); PX.append(z["px"]); PY.append(z["py"])
            W = np.concatenate(W); PX = np.concatenate(PX); PY = np.concatenate(PY)
            m = {}
            ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
            for i in np.nonzero(ok)[0]:
                m[(int(PY[i]), int(PX[i]))] = W[i]
            maps[j] = m
        return maps[j].get((int(y), int(x)))

    def obs_at(j, y, x):
        fname = [f for f in os.listdir(DATA) if False]
        return None

    # load observed images once
    train_files = [os.path.basename(str(x))
                   for x in pipeline.datamanager.mi_train_dataset._dataparser_outputs.image_filenames]
    imgs = {}
    def obs_rgb(j, y, x):
        j = int(j)
        if j not in imgs:
            im = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                            cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            imgs[j] = im
        return imgs[j][int(y), int(x)]

    results = {"M": M, "n_points_target": N_PTS, "regions": {}}
    for r in (2, 5):
        sel = np.nonzero(ordinary & (reg == r))[0]
        if len(sel) == 0:
            continue
        if len(sel) > N_PTS:
            sel = rng.choice(sel, N_PTS, replace=False)
        rows = []
        for i in sel:
            p = 0.5 * (p90[i] + p180[i])
            w90 = wo_at(j90[i], y90[i], x90[i])
            w180 = wo_at(j180[i], y180[i], x180[i])
            if w90 is None or w180 is None:
                continue
            w90 = np.asarray(w90, float); w180 = np.asarray(w180, float)
            w90 /= max(np.linalg.norm(w90), 1e-12); w180 /= max(np.linalg.norm(w180), 1e-12)
            n = V[tree.query(p)[1]].astype(np.float64)
            if np.dot(n, w90) < 0:
                n = -n
            up = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([0, 1.0, 0])
            sv = np.cross(up, n); sv /= max(np.linalg.norm(sv), 1e-12)
            tv = np.cross(n, sv)
            u1 = rng.random(M); u2 = rng.random(M)
            r_ = np.sqrt(u1)
            loc = np.stack([r_ * np.cos(2 * np.pi * u2), r_ * np.sin(2 * np.pi * u2), np.sqrt(1 - u1)], 1)
            wi = loc[:, 0:1] * sv + loc[:, 1:2] * tv + loc[:, 2:3] * n   # (M,3)
            pc = np.repeat(p[None, :], M, 0)
            si = mi.SurfaceInteraction3f()
            si.p = mi.Point3f(float(p[0]), float(p[1]), float(p[2]))
            si.n = mi.Vector3f(*[float(v) for v in n])
            si.sh_frame = mi.Frame3f(si.n)
            f_cache = {}
            Ls = {th: light_query(th, pc, wi) for th in (90, 180)}
            E = {th: float(np.pi * Ls[th].mean()) for th in (90, 180)}
            for tag, wo in (("wo90", w90), ("wo180", w180)):
                si.wi = mi.Vector3f(*[float(v) for v in wo])
                f = np.array(b.eval(ctx, si, mi.Vector3f(*[wi[:, c] for c in range(3)]))).astype(np.float64)
                for th in (90, 180):
                    L_o = float(np.pi * (f * Ls[th]).mean())
                    f_cache[(tag, th)] = L_o
            o90 = obs_rgb(j90[i], y90[i], x90[i]).mean()
            o180 = obs_rgb(j180[i], y180[i], x180[i]).mean()
            rows.append({"pair": int(i), "region": int(r),
                         "E90": E[90], "E180": E[180],
                         "Lo_90_wo90": f_cache[("wo90", 90)], "Lo_180_wo90": f_cache[("wo90", 180)],
                         "Lo_90_wo180": f_cache[("wo180", 90)], "Lo_180_wo180": f_cache[("wo180", 180)],
                         "obs90": float(o90), "obs180": float(o180)})
        arr = {k: np.array([x[k] for x in rows]) for k in rows[0]} if rows else {}
        if not rows:
            continue
        res = {"n": len(rows)}
        res["E_ratio_90_180"] = float(np.median(arr["E90"] / np.maximum(arr["E180"], 1e-12)))
        res["light_effect_fixed_wo90"] = float(np.median((arr["Lo_90_wo90"] - arr["Lo_180_wo90"]) /
                                                        np.maximum(arr["Lo_180_wo90"], 1e-12)))
        res["light_effect_fixed_wo180"] = float(np.median((arr["Lo_90_wo180"] - arr["Lo_180_wo180"]) /
                                                         np.maximum(arr["Lo_180_wo180"], 1e-12)))
        res["view_effect_fixed_90"] = float(np.median((arr["Lo_90_wo90"] - arr["Lo_90_wo180"]) /
                                                     np.maximum(arr["Lo_90_wo180"], 1e-12)))
        res["view_effect_fixed_180"] = float(np.median((arr["Lo_180_wo90"] - arr["Lo_180_wo180"]) /
                                                      np.maximum(arr["Lo_180_wo180"], 1e-12)))
        res["real_resid_90"] = float(np.median(arr["Lo_90_wo90"] - arr["obs90"]))
        res["real_resid_180"] = float(np.median(arr["Lo_180_wo180"] - arr["obs180"]))
        res["frac_pred_gt_obs_90"] = float(np.mean(arr["Lo_90_wo90"] > arr["obs90"]))
        res["frac_pred_gt_obs_180"] = float(np.mean(arr["Lo_180_wo180"] > arr["obs180"]))
        results["regions"][str(r)] = res
        print(r, json.dumps(res, indent=1), flush=True)
    json.dump(results, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
