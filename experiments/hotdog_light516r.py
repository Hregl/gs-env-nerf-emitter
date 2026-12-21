"""§5.16R Hotdog light construction: A0, HJ direction fit, HU shell fit.

Reuses the original Hotdog multi-lamp CPU reference (Hotdog_5_16/bedroom516.py),
the deployed ShellCuda with explicit shell_mask / keep-all boundary, and the
Head_5_12 response/fit solver via bedroom516.bind512.

Stages:
  a0  training-image stratified background fit of 4608 DC emissions (float64
      shell/local top-2 kernel weights, FISTA 20000, ridge 1e-8*diag mean,
      power-iteration init RNG 516)
  hj  32 CALIB frames x response seeds 2001/3001 x 4 batches x 64 spp capture
      on the frozen seed-42 calibration object (A0, no direction), then
      bedroom516.block/combine/fit_near for the 4 nonnegative direction
      coefficients per local lamp row
  hu  same calibration object with A0 + HJ direction: 32 frames x 2001/3001 x
      4x64 spp shell response via R.pick/response/save_block, solved per RGB
      channel by Head_5_12 fit512.solve(...,'SU'), written with encode_sh

No test pixel, test mask, NeRF output, Head/Teapot light is read or used.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse as sp

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import hotdog_common516r as C

N = 4608
NB = 4
SPP_BATCH = 64
HW = 512 * 512
A0_STRIDE = 16
A0_BLOCK = 64
A0_FISTA = 20000
A0_RNG = 516
CHUNK = 131072
HEAD_DKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"


def rel_l1(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def mig(x, dtype=np.float32):
    import drjit as dr
    return np.asarray(dr.migrate(dr.detach(x), dr.AllocType.Host), dtype=dtype).reshape(-1).copy()


def mig2(v, dtype=np.float32):
    return np.stack([mig(v.x, dtype), mig(v.y, dtype)], 1)


def vec2(v):
    return mig2(v, np.float32)


def vec3(v):
    return np.stack([mig(v.x), mig(v.y), mig(v.z)], 1)


def col3(c):
    return np.stack([mig(c.x), mig(c.y), mig(c.z)], 1)


def gl_bundle(P_w, W_w, Wmat, s):
    """world p/wi -> canonical GL P and D (D = -wi canonical direction).

    Same formula as Head build59 and vMF.eval: inverse world transform,
    (2p-1)*scene_scale and (z,x,y) axis permutation, with directional sign -wi.
    """
    inv = np.linalg.inv(Wmat)
    ph = np.concatenate([P_w, np.ones((len(P_w), 1))], 1) @ inv.T
    dh = -np.concatenate([W_w, np.zeros((len(W_w), 1))], 1) @ inv.T
    pc, dc = ph[:, :3], dh[:, :3]
    P = np.stack([(pc[:, 2] * 2 - 1) * s, (pc[:, 0] * 2 - 1) * s,
                  (pc[:, 1] * 2 - 1) * s], 1)
    D = np.stack([dc[:, 2], dc[:, 0], dc[:, 1]], 1)
    return P, D


def load_analysis_pipeline(config_path, step, light_path=None, direction_path=None,
                           expected_light_sha=None, expected_dir_key=None,
                           geom_t=None, guard_mode="train"):
    C.setup_runtime()
    import yaml, torch
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.scripts import train as _train  # noqa: F401
    import hotdog_guard516r as G
    if guard_mode == "train":
        G.install("train")
    config_path = Path(config_path).resolve()
    cfg = yaml.load(config_path.read_text(encoding="utf8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = config_path.parent / "nerfstudio_models"
    cfg.load_step = int(step)
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    cfg.pipeline.datamanager.dataparser.test_data = None
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    cfg.pipeline.datamanager.train_num_images_to_sample_from = -1
    cfg.pipeline.datamanager.train_num_times_to_repeat_images = -1
    C.register_hotdog_boundary()
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, ckpt, loaded = eval_setup(None, _config=cfg, test_mode="test")
    if int(loaded) != int(step):
        raise RuntimeError(("analysis load step", loaded, step))
    dm = pipeline.datamanager
    if len(getattr(dm, "cached_train", [])) != 180:
        raise RuntimeError(("train cache not 180", len(getattr(dm, "cached_train", []))))
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stems = [os.path.splitext(f)[0] for f in files]
    if len(stems) != 180 or len(set(stems)) != 180 or set(stems) & set(C.TEST):
        raise RuntimeError("training frame whitelist mismatch")
    qc = None; lrec = None
    if light_path is not None:
        qc, lrec = C.install_gs_binding(
            pipeline, light_path, direction_path=direction_path,
            expected_light_sha=expected_light_sha,
            expected_dir_key=expected_dir_key, geom_t=geom_t, strict=True)
    return {"config": config, "pipeline": pipeline, "scene": pipeline.sdf_scene,
            "dm": dm, "rot": pipeline.rotater,
            "env": pipeline.sdf_scene.environment(), "qc": qc,
            "ckpt": Path(ckpt), "step": int(loaded),
            "light_witness": lrec, "stems": stems, "files": files}


def geometry_env(geom_t):
    import torch
    from gs_env.gaussians import GaussianEnv
    from gs_env.shell_cuda import get_shell
    dev = "cuda"
    cen = geom_t["centers"].float().to(dev).contiguous()
    sca = geom_t["scales"].float().to(dev).contiguous()
    quat = geom_t["quats"].float().to(dev).contiguous()
    opac = geom_t["opacities"].float().to(dev).contiguous()
    sh = torch.zeros((cen.shape[0], 1, 3), dtype=torch.float32, device=dev)
    gs = GaussianEnv(cen, sca, quat, opac, sh)
    ns = int(geom_t["n_shell"])
    mask = torch.zeros(cen.shape[0], dtype=torch.bool, device=dev)
    mask[:ns] = True
    gs._shell_mask = mask
    B = C.register_hotdog_boundary()
    qc = get_shell(gs, B, radius=1.5, origin_bound=0.6, shell_mask=mask)
    if not torch.equal(qc.ix.shell_global.long(), torch.arange(ns, device=dev)):
        raise RuntimeError("geometry env shell order")
    return gs, qc, B


def sensor_setup(entry):
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    dm = entry["dm"]; pipeline = entry["pipeline"]
    return MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        float(dm.train_dataparser_outputs.dataparser_scale),
        dm.train_camera_optimizer, filter_type="box")


def train_frame_index(entry, stem):
    dm = entry["dm"]
    files = entry["files"]
    stems = entry["stems"]
    if stem not in stems or stem not in C.TRAIN:
        raise RuntimeError(("not a training frame", stem))
    j = stems.index(stem)
    idx_img = int(dm.cached_train[j].get("image_idx", j))
    return j, idx_img, files[j]


def read_train_image_mask(stem):
    import cv2
    if stem not in C.TRAIN:
        raise RuntimeError(("not training frame", stem))
    img = cv2.imread(str(C.DATA / "images" / (stem + ".exr")), cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[:2] != (512, 512):
        raise RuntimeError(("train image", stem))
    img = img[..., :3][..., ::-1].astype(np.float64)
    msk = cv2.imread(str(C.DATA / "masks" / (stem + ".png")), cv2.IMREAD_UNCHANGED)
    if msk is None or msk.shape[:2] != (512, 512):
        raise RuntimeError(("train mask", stem))
    if msk.ndim == 3:
        msk = msk[:, :, 0]
    return img, (msk > 127)


# ---------------------------------------------------------------------------
# A0: stratified background normal equations with the deployed top-2 kernel
# ---------------------------------------------------------------------------
def build_a0(args):
    C.setup_runtime()
    import torch
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from gs_env.query import QueryConfig
    geom_t, geom_meta = C.load_geometry_meta()
    ns = int(geom_t["n_shell"]); nl = int(geom_t["n_local"])
    gs, qc, B = geometry_env(geom_t)
    qcfg = QueryConfig(max_depth=2)
    u0_dir = Path(args.u0_dir).resolve()
    t_load = time.time()
    entry = load_analysis_pipeline(u0_dir / "config.yml", 1999, light_path=None)
    load_s = time.time() - t_load
    pipeline, scene, dm, rot, env = (entry["pipeline"], entry["scene"],
                                     entry["dm"], entry["rot"], entry["env"])
    sensor_gen = sensor_setup(entry)
    s = float(pipeline.scene_scale)
    clamp = float(qcfg.alpha_clamp); cutoff = float(qcfg.transmittance_cutoff)
    bf = qc.bf
    A = torch.zeros(N * N, dtype=torch.float64, device="cuda")
    bb = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    cnt = torch.zeros(N, dtype=torch.long, device="cuda")
    touched = torch.zeros(N, dtype=torch.long, device="cuda")
    t_obs = t_w = 0.0
    n_rays = n_fb = 0
    per_view = []
    t_start = time.time()
    for j, stem in enumerate(C.TRAIN):
        jj, idx_img, fname = train_frame_index(entry, stem)
        td = time.time()
        img, mask = read_train_image_mask(stem)
        obs = img.mean(-1)
        bg = ~mask
        lamp = bg & (obs > 20.0)
        rows, cols = np.nonzero(bg)
        is_lamp = lamp[rows, cols]
        keep = is_lamp.copy()
        w = np.ones(len(rows), np.float64)
        by = (rows // A0_BLOCK) * (512 // A0_BLOCK) + (cols // A0_BLOCK)
        for blk in np.unique(by[~is_lamp]):
            idxb = np.nonzero((~is_lamp) & (by == blk))[0]
            if len(idxb) == 0:
                continue
            keep[idxb[::A0_STRIDE]] = True
        w[~is_lamp] = float(A0_STRIDE)
        rows, cols, w = rows[keep], cols[keep], w[keep]
        if len(rows) == 0:
            continue
        rot.apply_sdf_scene(scene, idx_img)
        sensor = sensor_gen(jj)
        rot.apply_mi_sensor(sensor, idx_img)
        pos = mi.Point2f(((cols + 0.5) / 512.0).astype(np.float32),
                         ((rows + 0.5) / 512.0).astype(np.float32))
        rays, _ = sensor.sample_ray(0.0, 0.0, pos, mi.Point2f(0.5, 0.5))
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float32)
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float32)
        if o.shape != (len(rows), 3):
            raise RuntimeError(("sample_ray shape", o.shape, len(rows)))
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[o[:, c] for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[d[:, c] for c in range(3)]))
        p_gl = torch.stack([torch.from_numpy(np.asarray(p.z)).double(),
                            torch.from_numpy(np.asarray(p.x)).double(),
                            torch.from_numpy(np.asarray(p.y)).double()], 1).cuda()
        p_gl = (p_gl * 2.0 - 1.0) * s
        d_gl = torch.stack([torch.from_numpy(np.asarray(dv.z)).double(),
                            torch.from_numpy(np.asarray(dv.x)).double(),
                            torch.from_numpy(np.asarray(dv.y)).double()], 1).cuda()
        y = torch.from_numpy(img[rows, cols].astype(np.float64)).cuda()
        wt = torch.from_numpy(w).double().cuda()
        t_obs += time.time() - td
        tw = time.time()
        seen = set()
        for st in range(0, len(rows), 16384):
            en = min(st + 16384, len(rows))
            pc, dc = p_gl[st:en].contiguous(), d_gl[st:en].contiguous()
            out, aux = qc.forward(pc, dc, qcfg)
            ids = aux["ids"].long()
            valid = aux["valid"].bool()
            n_fb += int(aux["fb"].sum().item())
            safe = ids.clamp_min(0)
            alpha = bf._density_alpha(pc, dc, bf.centers[safe], bf.sigma2[safe],
                                      bf.opac[safe], clamp)
            alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
            a0, a1 = alpha[:, 0], alpha[:, 1]
            v0, v1 = valid[:, 0], valid[:, 1]
            w0 = torch.where(v0, a0, torch.zeros_like(a0))
            beta1 = 1.0 - torch.where(v0, a0, torch.zeros_like(a0))
            alive1 = v0 & (beta1 > cutoff)
            w1 = torch.where(alive1 & v1, beta1 * a1, torch.zeros_like(a1))
            j0 = torch.where(v0, ids[:, 0], torch.zeros_like(ids[:, 0]))
            j1 = torch.where(alive1 & v1, ids[:, 1], torch.zeros_like(ids[:, 1]))
            yc, wc = y[st:en], wt[st:en]
            for jj_, ww in ((j0, w0), (j1, w1)):
                mk = ww > 0
                if bool(mk.any()):
                    g = jj_[mk]; a = ww[mk]; mu = wc[mk]
                    A.index_add_(0, g * N + g, mu * a * a)
                    bb.index_add_(0, g, (mu * a)[:, None] * yc[mk])
                    cnt.index_add_(0, g, torch.ones_like(g))
                    seen.update(g.detach().cpu().tolist())
            both = (w0 > 0) & (w1 > 0)
            if bool(both.any()):
                g1 = j0[both]; g2 = j1[both]; mu = wc[both]
                cross = mu * w0[both] * w1[both]
                A.index_add_(0, g1 * N + g2, cross)
                A.index_add_(0, g2 * N + g1, cross)
        if seen:
            idxs = torch.tensor(sorted(seen), dtype=torch.long, device="cuda")
            touched[idxs] += 1
        n_rays += len(rows)
        t_w += time.time() - tw
        per_view.append({"frame": stem, "j": int(jj), "idx_img": int(idx_img),
                         "n_selected": int(len(rows)),
                         "n_lamp_selected": int(is_lamp[keep].sum()),
                         "n_nonlamp_selected": int((~is_lamp[keep]).sum())})
        if j % 20 == 0:
            print(f"[a0] view {j} {stem} rays {len(rows)} fb {n_fb} "
                  f"cum {n_rays} wall {time.time()-t_start:.0f}s", flush=True)
    n_lamp = sum(r["n_lamp_selected"] for r in per_view)
    A = A.reshape(N, N)
    diag = torch.diagonal(A).clone()
    ridge = 1e-8 * float(diag.mean())
    A = A + torch.eye(N, dtype=torch.float64, device="cuda") * ridge
    A = 0.5 * (A + A.T)
    torch.manual_seed(A0_RNG)
    torch.cuda.manual_seed_all(A0_RNG)
    v = torch.randn(N, dtype=torch.float64, device="cuda"); v /= v.norm()
    for _ in range(50):
        v = A @ v; L = float(v.norm()); v /= v.norm()
    L = max(L, 1e-12)
    x = torch.zeros(N, 3, dtype=torch.float64, device="cuda")
    yv = x.clone(); t = 1.0
    tsolve = time.time()
    for it in range(A0_FISTA):
        grad = A @ yv - bb
        xn = torch.clamp(yv - grad / L, min=0.0)
        tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        yv = xn + ((t - 1.0) / tn) * (xn - x)
        x = xn; t = tn
    tsolve = time.time() - tsolve
    obj = 0.5 * float((x * (A @ x)).sum()) - float((bb * x).sum())
    e_est = x.clamp(min=0).detach().cpu().numpy().astype(np.float64)
    sh = ((e_est - 0.5) / C.C0).astype(np.float32)
    C.LIGHT_DIR.mkdir(parents=True, exist_ok=True)
    geom_sha = C.sha256_file(C.GEOM_DIR / "geometry.pt")
    meta = {"source": "Hotdog §5.16R A0 training-background stratified fit",
            "n_far": ns, "n_near": nl, "radius": 1.5,
            "n_shell": ns, "n_local": nl, "width": C.WIDTH,
            "geometry_sha256": geom_sha, "stride": A0_STRIDE, "block": A0_BLOCK,
            "fista_iters": A0_FISTA, "init_rng": A0_RNG, "scene_scale": s,
            "fit_seed": 42}
    ck = {
        "centers": geom_t["centers"].float().cpu(),
        "scales": geom_t["scales"].float().cpu(),
        "quats": geom_t["quats"].float().cpu(),
        "opacities": geom_t["opacities"].float().cpu(),
        "sh": torch.from_numpy(sh).unsqueeze(1).contiguous(),
        "meta": meta,
    }
    pt = C.LIGHT_DIR / "A0.pt"
    torch.save(ck, str(pt))
    a0_sha = C.sha256_file(pt)
    np.save(str(C.LIGHT_DIR / "A0_e.npy"), e_est, allow_pickle=False)
    back = torch.load(str(pt), map_location="cpu", weights_only=False)
    e_back = np.maximum(0.5 + C.C0 * back["sh"].double()[:, 0, :].numpy(), 0.0)
    enc_diff = float(np.abs(e_back - e_est).max())
    if enc_diff > 2e-5 * max(1.0, float(np.abs(e_est).max())):
        raise RuntimeError(("A0 encode/reload mismatch", enc_diff))
    rep = {
        "stage": "A0", "plan_sha256": C.sha256_file(C.R / "plan516r.json"),
        "fit_seed": 42, "u0_config": str(u0_dir / "config.yml"),
        "u0_checkpoint": str(entry["ckpt"]),
        "u0_checkpoint_sha256": C.sha256_file(entry["ckpt"]),
        "n_shell": ns, "n_local": nl,
        "geometry_pt_sha256": geom_sha,
        "geometry_meta_sha256": C.sha256_file(C.GEOM_DIR / "geometry_meta.json"),
        "sampling": {"lamp_weight": 1, "nonlamp_weight": A0_STRIDE,
                     "block": A0_BLOCK, "stride": A0_STRIDE},
        "n_views": len(per_view), "n_rays": int(n_rays), "n_lamp_rays": int(n_lamp),
        "fallback_rays": int(n_fb), "ridge": float(ridge), "L": L,
        "fista_iters": A0_FISTA, "init_rng": A0_RNG, "objective": obj,
        "observed_fraction": float((cnt > 0).float().mean().item()),
        "view_count_median": float(touched.float().median().item()),
        "view_count_p10": float(torch.quantile(touched.float(), 0.1).item()),
        "view_count_p90": float(torch.quantile(touched.float(), 0.9).item()),
        "e_stats": {"median": np.median(e_est, 0).tolist(),
                    "p90": np.percentile(e_est, 90, axis=0).tolist(),
                    "max": e_est.max(0).tolist(),
                    "nonzero_rows": int((e_est.sum(1) > 0).sum())},
        "timing_s": {"load": float(load_s), "observations": float(t_obs),
                     "weights": float(t_w), "solve": float(tsolve),
                     "total": float(time.time() - t_start)},
        "per_view": per_view,
        "A0_path": str(pt), "A0_sha256": a0_sha,
        "A0_e_path": str(C.LIGHT_DIR / "A0_e.npy"),
        "A0_e_sha256": C.sha256_file(C.LIGHT_DIR / "A0_e.npy"),
        "encode_reload_maxabs": enc_diff,
        "written_utc": C.now_utc(),
    }
    C.dump(C.jsonify(rep), C.LIGHT_DIR / "A0_build.json")
    print(f"[a0] DONE sha {a0_sha[:16]} rays {n_rays} lamp {n_lamp} "
          f"solve {tsolve:.1f}s nonzero {rep['e_stats']['nonzero_rows']}", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Render capture: pre-light T, actual film deposit uv, canonical world p/wi
# ---------------------------------------------------------------------------
class RenderCapture:
    """Installs the Head-build59 style hooks on ReparamSplitLightIntegrator."""

    def __init__(self, entry):
        import mitsuba as mi
        import drjit as dr
        from integrators.reparam_split_light import ReparamSplitLightIntegrator
        self.mi, self.dr = mi, dr
        self.env = entry["env"]
        self.scale = float(entry["pipeline"].scene_scale)
        self.cls = ReparamSplitLightIntegrator
        self.orig_el = self.cls.evaluate_light
        self.orig_e2 = self.cls.eval_sample_two
        self.ctx = None
        self.uv = None
        self.el_calls = 0
        self.e2_calls = 0
        cap = self

        def el(self_, scene_, var_dict):
            cap.ctx = {
                "pre": col3(var_dict["rgb"]),
                "p": vec3(var_dict["p"]),
                "wi": vec3(var_dict["wi"]),
                "active": mig(var_dict["active_s"], np.bool_),
                "n_all": int(dr.width(var_dict["p"])),
                "W": np.asarray(cap.env.world_transform().matrix, np.float64).reshape(4, 4),
                "scale": float(cap.scale),
            }
            cap.el_calls += 1
            return cap.orig_el(self_, scene_, var_dict)

        def e2(self_, sensor, block, _aovs, rgb, valid_ray, det, aovs_,
               aperture_sample, ray, active=mi.Bool(True)):
            it = dr.zeros(mi.Interaction3f)
            it.p = ray.o + ray.d
            ds, ray_weight = sensor.sample_direction(it, aperture_sample)
            ray_weight = dr.select(ray_weight > 0.0,
                                   ray_weight / dr.detach(ray_weight), 1.0)
            ray_weight = dr.replace_grad(type(ray_weight)(1.0), ray_weight)
            position_sample = ds.uv
            rgb = ray_weight * rgb
            cap.uv = vec2(ds.uv)
            cap.e2_calls += 1
            has_alpha_channel = block.channel_count() == 5 + len(aovs_)
            aovs = [None] * 3
            aovs[0] = rgb.x; aovs[1] = rgb.y; aovs[2] = rgb.z
            if has_alpha_channel:
                aovs.append(valid_ray)
            aovs.append(dr.replace_grad(mi.Float(1.0), det * ray_weight[0]))
            aovs = aovs + aovs_
            block.put(position_sample, aovs, active)
            return None

        self.cls.evaluate_light = el
        self.cls.eval_sample_two = e2

    def reset(self):
        self.ctx = None; self.uv = None

    def restore(self):
        self.cls.evaluate_light = self.orig_el
        self.cls.eval_sample_two = self.orig_e2


def capture_render(entry, sensor_gen, cap, frame, seed_base, need_pix, qc, qcfg,
                   axes, ns, kind, progress_tag=""):
    import torch
    import bedroom516 as B16
    pipeline, scene, dm, rot = (entry["pipeline"], entry["scene"],
                                entry["dm"], entry["rot"])
    j, idx_img, fname = train_frame_index(entry, frame)
    rot.apply_sdf_scene(scene, idx_img)
    sensor = sensor_gen(j)
    rot.apply_mi_sensor(sensor, idx_img)
    need_pix = np.asarray(need_pix, np.int64)
    if len(np.unique(need_pix)) != len(need_pix) or (need_pix < 0).any() or (need_pix >= HW).any():
        raise RuntimeError("need_pix invalid")
    nrow = len(need_pix)
    need_flag = np.zeros(HW, bool); need_flag[need_pix] = True
    local_of = np.full(HW, -1, np.int64); local_of[need_pix] = np.arange(nrow)
    bf = qc.bf
    clamp = float(qcfg.alpha_clamp); cutoff = float(qcfg.transmittance_cutoff)
    raw_sum = None
    M_acc = None
    hasher = hashlib.sha256()
    batches = []
    t0 = time.time()
    fallback_total = 0
    zero_denom_total = 0
    dim = (4 * (N - ns)) if kind == "near" else ns
    axes_np = np.asarray(axes, np.float64)
    for b in range(NB):
        cap.reset()
        img = mi_render(pipeline, scene, sensor, int(seed_base) + b,
                        int(seed_base) + NB + b)
        torch.cuda.synchronize()
        raw = np.asarray(img, np.float32)[..., :3].astype(np.float64)
        if raw.shape != (512, 512, 3):
            raise RuntimeError(("raw shape", raw.shape))
        raw_sum = raw if raw_sum is None else raw_sum + raw
        ctx = cap.ctx
        uv = cap.uv
        cap.ctx = None; cap.uv = None
        if ctx is None or uv is None:
            raise RuntimeError(("capture hooks missing", frame, seed_base, b))
        n_all = ctx["n_all"]
        if uv.shape != (n_all, 2) or ctx["pre"].shape != (n_all, 3) \
                or ctx["p"].shape != (n_all, 3) or ctx["wi"].shape != (n_all, 3) \
                or ctx["active"].shape != (n_all,):
            raise RuntimeError(("capture shapes", frame, b, uv.shape,
                                ctx["pre"].shape, ctx["active"].shape, n_all))
        us = np.floor(uv[:, 0]).astype(np.int64)
        vs = np.floor(uv[:, 1]).astype(np.int64)
        inr = (us >= 0) & (us < 512) & (vs >= 0) & (vs < 512)
        pix = np.clip(us, 0, 511) + np.clip(vs, 0, 511) * 512
        counts = np.bincount(pix[inr], minlength=HW).astype(np.int64)
        act = ctx["active"].astype(bool)
        selmask = inr & act & need_flag[pix]
        sel = np.flatnonzero(selmask)
        n_sel = len(sel)
        if n_sel:
            pix_sel = pix[sel].astype(np.int64)
            local_sel = local_of[pix_sel]
            if (local_sel < 0).any():
                raise RuntimeError("local mapping")
            p_sel = ctx["p"][sel].astype(np.float64)
            wi_sel = ctx["wi"][sel].astype(np.float64)
            T_sel = ctx["pre"][sel].astype(np.float64)
            W = ctx["W"]; scale = ctx["scale"]
        del ctx, uv
        batch = {"b": b, "n_all": int(n_all), "n_active": int(act.sum()),
                 "n_selected": int(n_sel),
                 "counts_min": int(counts.min()), "counts_max": int(counts.max()),
                 "counts_sum": int(counts.sum()),
                 "n_zero_selected_pixels": int((counts[need_pix] == 0).sum())}
        if n_sel:
            P, D = gl_bundle(p_sel, wi_sel, W, scale)
            D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-30)
            hasher.update(P.astype(np.float32).tobytes())
            hasher.update(D.astype(np.float32).tobytes())
            hasher.update(T_sel.astype(np.float32).tobytes())
            hasher.update(pix_sel.astype(np.int64).tobytes())
            fb_n = 0; zero_n = 0
            n_valid0 = n_valid1 = n_keep_false = 0
            a_min = None; a_max = None
            for st in range(0, n_sel, CHUNK):
                en = min(st + CHUNK, n_sel)
                Pc = torch.as_tensor(P[st:en], dtype=torch.float64, device="cuda").contiguous()
                Dc = torch.as_tensor(D[st:en], dtype=torch.float64, device="cuda").contiguous()
                out, aux = qc.forward(Pc, Dc, qcfg)
                fb_n += int(aux["fb"].sum().item())
                ids = aux["ids"].long()
                valid = aux["valid"].bool()
                keep = aux["keep"].bool()
                safe = ids.clamp_min(0)
                alpha = bf._density_alpha(Pc, Dc, bf.centers[safe], bf.sigma2[safe],
                                          bf.opac[safe], clamp)
                a_np = np.where(valid.detach().cpu().numpy(),
                                alpha.detach().cpu().numpy(), 0.0).astype(np.float64)
                i_np = ids.detach().cpu().numpy().astype(np.int64)
                v_np = valid.detach().cpu().numpy().astype(bool)
                keep_np = keep.detach().cpu().numpy().astype(bool)
                hasher.update(i_np.tobytes()); hasher.update(v_np.astype(np.uint8).tobytes())
                hasher.update(a_np.tobytes()); hasher.update(keep_np.astype(np.uint8).tobytes())
                n_valid0 += int(v_np[:, 0].sum()); n_valid1 += int(v_np[:, 1].sum())
                n_keep_false += int((~keep_np).sum())
                if v_np.any():
                    av = a_np[v_np]
                    a_min = float(av.min()) if a_min is None else min(a_min, float(av.min()))
                    a_max = float(av.max()) if a_max is None else max(a_max, float(av.max()))
                loc_c = local_sel[st:en]
                pix_c = pix_sel[st:en]
                z = counts[pix_c]
                good = z > 0
                zero_n += int((~good).sum())
                if not good.any():
                    continue
                if good.all():
                    loc_g, z_g = loc_c, z
                    i_g, v_g, a_g, T_g, D_g = i_np, v_np, a_np, T_sel[st:en], D[st:en]
                else:
                    loc_g, z_g = loc_c[good], z[good]
                    i_g, v_g, a_g = i_np[good], v_np[good], a_np[good]
                    T_g, D_g = T_sel[st:en][good], D[st:en][good]
                mats = B16.response(nrow, loc_g, i_g, v_g, a_g, cutoff,
                                    T_g, z_g, ns, kind, d=D_g, axes=axes_np, nb=NB)
                for c in range(3):
                    if mats[c].nnz:
                        if M_acc is None:
                            M_acc = [sp.csr_matrix((nrow, dim), dtype=float) for _ in range(3)]
                        M_acc[c] = M_acc[c] + mats[c]
            fallback_total += fb_n
            zero_denom_total += zero_n
            batch.update({"fallback_rays": int(fb_n), "zero_denom_samples": int(zero_n),
                          "top1_valid": int(n_valid0), "top2_valid": int(n_valid1),
                          "keep_false": int(n_keep_false),
                          "alpha_min": a_min, "alpha_max": a_max})
            del P, D, p_sel, wi_sel, T_sel
        else:
            batch.update({"fallback_rays": 0, "zero_denom_samples": 0,
                          "top1_valid": 0, "top2_valid": 0, "keep_false": 0,
                          "alpha_min": None, "alpha_max": None})
        batches.append(batch)
        del img, raw, counts, pix, inr, us, vs, act
        gc.collect(); torch.cuda.empty_cache()
    raw_mean = raw_sum / float(NB)
    if M_acc is None:
        # A calibration frame/region can have zero near-basis weight (e.g. all
        # captured direct-light samples occluded -> pre-light throughput 0);
        # represent this as an explicit zero response rather than aborting the
        # combined fit over the other frames.
        M_csr = [sp.csr_matrix((nrow, dim), dtype=float) for _ in range(3)]
    else:
        M_csr = []
        for m in M_acc:
            m = m.tocsr(); m.sum_duplicates(); m.eliminate_zeros(); m.sort_indices()
            M_csr.append(m)
    summary = {
        "frame": frame, "seed": int(seed_base), "kind": kind, "nrow": int(nrow),
        "dim": int(dim), "n_needed_pixels": int(nrow),
        "batches": batches, "fallback_rays_total": int(fallback_total),
        "zero_denom_samples_total": int(zero_denom_total),
        "capture_sha256": hasher.hexdigest(),
        "wall_s": float(time.time() - t0), "nb": NB, "spp_batch": SPP_BATCH,
        "axes": axes_np.tolist(),
        "nnz": None if M_csr is None else [int(m.nnz) for m in M_csr],
        "M_sha256": None if M_csr is None else [C.sha256_arr(m.data) for m in M_csr],
    }
    if progress_tag:
        print(f"[{progress_tag}] {frame} seed {seed_base} need {nrow} "
              f"sel {summary['batches'][0]['n_selected']}x{NB} nnz {summary['nnz']} "
              f"fb {fallback_total} zero {zero_denom_total} wall {summary['wall_s']:.1f}s",
              flush=True)
    return {"raw": raw_mean, "M": M_csr, "summary": summary}


def mi_render(pipeline, scene, sensor, seed, seed_grad):
    import mitsuba as mi
    return mi.render(scene, sensor=sensor, params=pipeline.params,
                     spp=SPP_BATCH, spp_grad=SPP_BATCH,
                     seed=int(seed), seed_grad=int(seed_grad))


def region_pixels(img, fg):
    import cv2
    Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
    fg_er = cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    lum = img @ Y
    core = (~fg) & (lum > 20.0)
    ring15 = cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ring15 = ring15 & ~core & ~fg
    regs = {"fg": fg_er, "core": core, "ring15": ring15}
    return regs, {k: np.flatnonzero(v.reshape(-1)).astype(np.int64) for k, v in regs.items()}


# ---------------------------------------------------------------------------
# HJ
# ---------------------------------------------------------------------------
def build_hj(args):
    C.setup_runtime()
    import torch
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import bedroom516 as B16
    from gs_env.query import QueryConfig
    geom_t, geom_meta = C.load_geometry_meta()
    ns = int(geom_t["n_shell"]); nl = int(geom_t["n_local"])
    axes = np.asarray(geom_t["axes"], np.float64)
    a0_path = C.LIGHT_DIR / "A0.pt"
    a0_sha = C.sha256_file(a0_path)
    if args.expect_a0_sha and a0_sha != args.expect_a0_sha:
        raise RuntimeError("A0 sha mismatch")
    a0ck = torch.load(str(a0_path), map_location="cpu", weights_only=False)
    shA = a0ck["sh"].detach().cpu().numpy().astype(np.float64)
    e_all = np.maximum(0.5 + C.C0 * shA[:, 0, :], 0.0)
    e_near = e_all[ns:].astype(np.float64)
    cal_cfg = Path(args.cal_config).resolve()
    t_load = time.time(); t_all = time.time()
    entry = load_analysis_pipeline(cal_cfg, 2319, light_path=a0_path,
                                   expected_light_sha=a0_sha, geom_t=geom_t)
    load_s = time.time() - t_load
    qc = entry["qc"]; pipeline = entry["pipeline"]
    if qc._dir is not None:
        raise RuntimeError("CAL pipeline must be DC (no direction)")
    qcfg = QueryConfig(max_depth=2)
    sensor_gen = sensor_setup(entry)
    cap = RenderCapture(entry)
    out_work = Path(args.blocks_root).resolve(); out_work.mkdir(parents=True, exist_ok=True)
    blocks = {}
    block_recs = []
    try:
        for fi, frame in enumerate(C.CALIB):
            img, fg = read_train_image_mask(frame)
            regs, pxs_reg = region_pixels(img, fg)
            need = np.unique(np.concatenate([pxs_reg[k] for k in ("fg", "core", "ring15")]))
            local_of = np.full(HW, -1, np.int64); local_of[need] = np.arange(len(need))
            for seed in (2001, 3001):
                res = capture_render(entry, sensor_gen, cap, frame, seed, need, qc,
                                     qcfg, axes, ns, "near", progress_tag="hj")
                raw = res["raw"]; M = res["M"]
                if M is None:
                    raise RuntimeError(("no near response", frame, seed))
                rec = {"frame": frame, "seed": seed, "capture": res["summary"],
                       "regions": {}}
                for kind in ("fg", "core", "ring15"):
                    px = pxs_reg[kind]
                    if len(px) == 0:
                        if kind == "fg":
                            raise RuntimeError("empty fg")
                        blocks[(frame, seed, kind)] = None
                        rec["regions"][kind] = {"n_pixels": 0, "missing": True}
                        continue
                    lc = local_of[px]
                    if (lc < 0).any():
                        raise RuntimeError("region pixel missing from local map")
                    Ar = raw.reshape(-1, 3)[px]
                    yr = img.reshape(-1, 3)[px]
                    Xr = [m[lc, :].tocsr() for m in M]
                    for c in range(3):
                        if not np.isfinite(Xr[c].data).all():
                            raise RuntimeError("non-finite near response")
                    blk = B16.block(Ar, yr, Xr, e_near, kind=kind)
                    blocks[(frame, seed, kind)] = blk
                    rec["regions"][kind] = {
                        "n_pixels": int(len(px)),
                        "M_sha256": C.sha256_arr(blk[0].astype(np.float64)),
                        "Q_sha256": C.sha256_arr(blk[1].astype(np.float64))}
                block_recs.append(rec)
                del res, raw, M
                gc.collect(); torch.cuda.empty_cache()
    finally:
        cap.restore()
    Mcomb, Qcomb = B16.combine(blocks)
    coeff, diag = B16.fit_near(Mcomb, Qcomb, e_near)
    if coeff.shape != (nl, 4, 3) or not np.isfinite(coeff).all() or coeff.min() < 0:
        raise RuntimeError(("HJ coeff", coeff.shape))
    f1 = axes[0].astype(np.float64); f2 = axes[1].astype(np.float64)
    width = float(C.WIDTH)
    Cdir = np.ascontiguousarray(coeff, dtype=np.float64)
    key = C.direction_key(Cdir, f1, f2, width)
    if key == HEAD_DKEY:
        raise RuntimeError("Head direction key reused")
    jpath = C.LIGHT_DIR / "J.npz"
    np.savez(str(jpath), C=Cdir, f1=f1, f2=f2, width=np.array(width, np.float64),
             kind=np.array("J"), light_sha256=np.array(a0_sha),
             near_first=np.array(ns, np.int64), near_n=np.array(nl, np.int64),
             geometry_sha256=np.array(C.sha256_file(C.GEOM_DIR / "geometry.pt")))
    jsha = C.sha256_file(jpath)
    heavy = out_work / "HJ_fit.npz"
    np.savez(str(heavy), M=Mcomb, Q=Qcomb, e_near=e_near, coeff=Cdir,
             f1=f1, f2=f2, width=np.array(width), key=np.array(key))
    rep = {
        "stage": "HJ", "plan_sha256": C.sha256_file(C.R / "plan516r.json"),
        "fit_seed": 42, "cal_config": str(cal_cfg),
        "cal_checkpoint": str(entry["ckpt"]),
        "cal_checkpoint_sha256": C.sha256_file(entry["ckpt"]),
        "n_shell": ns, "n_local": nl,
        "A0_sha256": a0_sha,
        "geometry_pt_sha256": C.sha256_file(C.GEOM_DIR / "geometry.pt"),
        "axes": axes.tolist(), "width": width, "key": key,
        "direction_path": str(jpath), "direction_file_sha256": jsha,
        "e_near_sha256": C.sha256_arr(e_near),
        "coeff_sha256": C.sha256_arr(Cdir),
        "coeff_min": float(coeff.min()), "coeff_max": float(coeff.max()),
        "diag": diag,
        "blocks": block_recs,
        "combined_M_sha256": C.sha256_arr(Mcomb.astype(np.float64)),
        "combined_Q_sha256": C.sha256_arr(Qcomb.astype(np.float64)),
        "heavy_fit_npz": str(heavy), "heavy_fit_npz_sha256": C.sha256_file(heavy),
        "response_seeds": [2001, 3001], "nb": NB, "spp_batch": SPP_BATCH,
        "timing_s": {"load": float(load_s), "total": float(time.time() - t_all)},
        "written_utc": C.now_utc(),
    }
    C.dump(C.jsonify(rep), C.LIGHT_DIR / "HJ_build.json")
    print(f"[hj] DONE key {key[:16]} sha {jsha[:16]} coeff_max {coeff.max():.4g} "
          f"wall {rep['timing_s']['total']:.0f}s", flush=True)
    return rep


# ---------------------------------------------------------------------------
# HU
# ---------------------------------------------------------------------------
def build_hu(args):
    C.setup_runtime()
    import torch
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import bedroom516 as B16
    from gs_env.query import QueryConfig
    geom_t, geom_meta = C.load_geometry_meta()
    ns = int(geom_t["n_shell"]); nl = int(geom_t["n_local"])
    axes = np.asarray(geom_t["axes"], np.float64)
    a0_path = C.LIGHT_DIR / "A0.pt"; jpath = C.LIGHT_DIR / "J.npz"
    a0_sha = C.sha256_file(a0_path)
    if args.expect_a0_sha and a0_sha != args.expect_a0_sha:
        raise RuntimeError("A0 sha mismatch")
    jz = np.load(str(jpath), allow_pickle=False)
    key = C.direction_key(jz["C"], jz["f1"], jz["f2"], float(jz["width"]))
    cal_cfg = Path(args.cal_config).resolve()
    t_load = time.time(); t_all = time.time()
    entry = load_analysis_pipeline(cal_cfg, 2319, light_path=a0_path,
                                   direction_path=jpath, expected_light_sha=a0_sha,
                                   expected_dir_key=key, geom_t=geom_t)
    load_s = time.time() - t_load
    qc = entry["qc"]
    if qc._dir is None or qc.dir_key != key:
        raise RuntimeError("HJ direction not bound for shell response")
    qcfg = QueryConfig(max_depth=2)
    sensor_gen = sensor_setup(entry)
    R512, F512 = B16.bind512(str(C.ROOT), ns)
    if R512.N != N or R512.NS != ns:
        raise RuntimeError(("response512 dims", R512.N, R512.NS, ns))
    blocks_dir = Path(args.shell_blocks_root).resolve() / f"ns{ns}"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    a0ck = torch.load(str(a0_path), map_location="cpu", weights_only=False)
    shA = a0ck["sh"].detach().cpu().numpy().astype(np.float64)
    e0 = np.maximum(0.5 + C.C0 * shA[:ns, 0, :], 0.0).astype(np.float64)
    np.save(str(blocks_dir / "e0.npy"), e0, allow_pickle=False)
    build_recs = []
    cap = RenderCapture(entry)
    try:
        for frame in C.CALIB:
            img, fg = read_train_image_mask(frame)
            pix, grp = R512.pick(frame, fg)
            if len(np.unique(pix)) != len(pix):
                raise RuntimeError("pick unique")
            for seed in (2001, 3001):
                res = capture_render(entry, sensor_gen, cap, frame, seed, pix, qc,
                                     qcfg, axes, ns, "shell", progress_tag="hu")
                raw = res["raw"]; M = res["M"]
                if M is None:
                    raise RuntimeError(("no shell response", frame, seed))
                for c in range(3):
                    if not np.isfinite(M[c].data).all():
                        raise RuntimeError("non-finite shell response")
                R512.save_block(blocks_dir, frame, seed, fg, raw, img, M)
                rec = {"frame": frame, "seed": seed, "n_pixels": int(len(pix)),
                       "layers": np.bincount(grp, minlength=4).tolist(),
                       "capture": res["summary"]}
                build_recs.append(rec)
                del res, raw, M
                gc.collect(); torch.cuda.empty_cache()
    finally:
        cap.restore()
    e_su = np.empty((ns, 3), dtype=np.float64)
    infos = []
    tsolve = time.time()
    for c in range(3):
        W, j, y, group, frame = F512.read_channel(blocks_dir, c)
        sol, info = F512.solve(W, j, y, e0[:, c], group, frame, "SU")
        e_su[:, c] = sol
        infos.append(info)
        print(f"[hu] solve c={c} rows={info['rows']} active={info['active']} "
              f"changed={info['changed']} max_abs={info['max_abs']:.4f} "
              f"iters={info['iters']} pg={info['pg']:.2e}", flush=True)
        del W
    tsolve = time.time() - tsolve
    sh0 = a0ck["sh"].cpu().numpy()
    new_sh = R512.encode_sh(sh0, e_su)
    if not np.array_equal(new_sh[ns:], sh0[ns:]):
        raise RuntimeError("HU changed near rows")
    if new_sh.shape[1] > 1 and not np.array_equal(new_sh[:ns, 1:], sh0[:ns, 1:]):
        raise RuntimeError("HU changed higher SH")
    ck2 = dict(a0ck)
    ck2["sh"] = torch.from_numpy(np.ascontiguousarray(new_sh.astype(sh0.dtype, copy=False)))
    meta = dict(a0ck.get("meta", {}))
    meta.update({"source": "Hotdog §5.16R HU: A0 + HJ direction + shared-shell SU fit",
                 "shell_fit": "Head_5_12 fit512 SU with NS=%d" % ns,
                 "direction_key": key, "n_shell": ns, "n_local": nl})
    ck2["meta"] = meta
    HU = C.LIGHT_DIR / "HU.pt"
    torch.save(ck2, str(HU))
    hu_sha = C.sha256_file(HU)
    back = torch.load(str(HU), map_location="cpu", weights_only=False)
    fixed_ok = {}
    for k in a0ck:
        if k in ("sh", "meta"):
            continue
        a, b = a0ck[k], back[k]
        fixed_ok[k] = bool(torch.equal(a.cpu(), b.cpu())) if torch.is_tensor(a) else bool(a == b)
    if not all(fixed_ok.values()):
        raise RuntimeError(("HU fixed tensors changed", fixed_ok))
    fixed_ok["meta_updated"] = bool(back["meta"].get("source") != a0ck["meta"].get("source"))
    sh2 = back["sh"].cpu().numpy()
    if not np.array_equal(sh2[ns:], sh0[ns:]):
        raise RuntimeError("HU reload changed near rows")
    if sh2.shape[1] > 1 and not np.array_equal(sh2[:ns, 1:], sh0[:ns, 1:]):
        raise RuntimeError("HU reload changed higher SH")
    e_back = np.maximum(0.5 + C.C0 * sh2[:ns, 0, :].astype(np.float64), 0.0)
    enc_diff = float(np.abs(e_back - e_su).max())
    if enc_diff > 2e-6 * max(1.0, float(np.abs(e_su).max())):
        raise RuntimeError(("HU encode/reload mismatch", enc_diff))
    np.save(str(C.LIGHT_DIR / "HU_e.npy"), e_su, allow_pickle=False)
    rep = {
        "stage": "HU", "plan_sha256": C.sha256_file(C.R / "plan516r.json"),
        "fit_seed": 42, "cal_config": str(cal_cfg),
        "cal_checkpoint": str(entry["ckpt"]),
        "cal_checkpoint_sha256": C.sha256_file(entry["ckpt"]),
        "n_shell": ns, "n_local": nl,
        "A0_sha256": a0_sha, "direction_key": key,
        "direction_file_sha256": C.sha256_file(jpath),
        "geometry_pt_sha256": C.sha256_file(C.GEOM_DIR / "geometry.pt"),
        "e0_shell_sha256": C.sha256_arr(e0),
        "e_su_sha256": C.sha256_arr(e_su),
        "HU_path": str(HU), "HU_sha256": hu_sha,
        "HU_e_path": str(C.LIGHT_DIR / "HU_e.npy"),
        "HU_e_sha256": C.sha256_file(C.LIGHT_DIR / "HU_e.npy"),
        "fixed_identical": fixed_ok, "near_higher_identical": True,
        "encode_reload_maxabs": enc_diff,
        "fit_solve": infos,
        "fit_solver": "Head_5_12/fit512.py solve(...,'SU') per channel",
        "blocks_dir": str(blocks_dir),
        "blocks": build_recs,
        "n_frames": len(C.CALIB), "response_seeds": [2001, 3001],
        "timing_s": {"load": float(load_s), "solve": float(tsolve),
                     "total": float(time.time() - t_all)},
        "written_utc": C.now_utc(),
    }
    C.dump(C.jsonify(rep), C.LIGHT_DIR / "HU_build.json")
    print(f"[hu] DONE hu sha {hu_sha[:16]} wall {rep['timing_s']['total']:.0f}s", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["a0", "hj", "hu"])
    ap.add_argument("--u0-dir", default=str(C.CALIB_ROOT / "u0" / "sdf-nerfacto" / "v1"))
    ap.add_argument("--cal-config", default=str(C.CALIB_ROOT / "CAL" / "sdf-nerfacto" / "v1" / "config.yml"))
    ap.add_argument("--blocks-root", default=str(C.WORK / "blocks59"))
    ap.add_argument("--shell-blocks-root", default=str(C.WORK / "blocks"))
    ap.add_argument("--expect-a0-sha", default=None)
    args = ap.parse_args()
    if args.stage == "a0":
        build_a0(args)
    elif args.stage == "hj":
        build_hj(args)
    elif args.stage == "hu":
        build_hu(args)


if __name__ == "__main__":
    main()
