"""§4.49 preflight: the training entry uses the validated ellipse-boundary query.

Loads the final 180-frame light through the pipeline, patches the GS query
with the same boundary rule used in the validated forward, and checks:
 1. env.eval(si) (training entry) == the standalone validated query on the
    same training background rays and object-shading paths (RGB);
 2. outside the support boundary, the origin/direction gradients of the local
    rows vanish: the wrapper's autograd equals the shell-only gradient.
"""
import importlib, json, os, sys
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ["GS_MAX_DEPTH"]="2"; os.environ["GS_CANDIDATE_K"]="64"; os.environ["GS_QUERY_CHUNK"]="8192"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_entry_preflight_49"
C0 = 0.28209479177387814
B = {}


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


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    m = ck["meta"]; cen = np.array(m["boundary_center"]); u = np.array(m["boundary_u"])
    a_, b_, phi = float(m["a"]), float(m["b"]), float(m["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    B.update({"cen": cen.tolist(), "u": u.tolist(),
              "f1": (np.cos(phi) * e1 + np.sin(phi) * e2).tolist(),
              "f2": (-np.sin(phi) * e1 + np.cos(phi) * e2).tolist(), "a": a_, "b": b_})
    import importlib as il
    gq = il.import_module("gs_env.query"); orig = make_query(gq)
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    gs = env.gs_env; ix = env.gs_index; qc = env.gs_cfg
    rep = {}
    # training background rays from a few frames
    maxdiff = 0.0; md = 0.0; n = 0
    for j in (0, 55, 90, 170):
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        yy, xx = np.mgrid[0:512:64, 0:512:64]; yy = yy.ravel(); xx = xx.ravel()
        pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
        r, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
        si = mi.SurfaceInteraction3f(); si.p = r.o; si.wi = -r.d
        ev = np.asarray(env.eval(si)).reshape(-1, 3)
        inv = env.world_transform().inverse()
        p = inv.transform_affine(r.o); dv = inv.transform_affine(r.d)
        p_gl = np.stack([np.asarray(p.z), np.asarray(p.x), np.asarray(p.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        q = gq.query_indexed(gs, torch.tensor(p_gl), torch.tensor(d_gl), ix, qc).cpu().numpy()
        diff = np.abs(ev - q)
        maxdiff = max(maxdiff, float(diff.max())); md += float(diff.mean()); n += len(ev)
    rep["entry_vs_query"] = {"max_abs": maxdiff, "mean_abs": md / max(n, 1), "n": n}
    # object-shading paths from the §4.47 dump (frame 0)
    dump = None
    ddir = r"D:/projPaperNew/results/head_local_contrib_47"
    for f in sorted(os.listdir(ddir)):
        if f.startswith("dump_000_") and f.endswith(".npz"):
            with np.load(os.path.join(ddir, f)) as z:
                dump = {k: z[k] for k in ("p", "wi", "w", "px", "py")}
            break
    if dump is not None:
        P, W = dump["p"], dump["wi"]
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[P[:, c].astype(np.float32) for c in range(3)])
        si.wi = mi.Vector3f(*[W[:, c].astype(np.float32) for c in range(3)])
        ev = np.asarray(env.eval(si)).reshape(-1, 3)
        inv = env.world_transform().inverse()
        q = inv.transform_affine(mi.Point3f(*[P[:, c].astype(np.float32) for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[(-W[:, c]).astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(q.z), np.asarray(q.x), np.asarray(q.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        qq = gq.query_indexed(gs, torch.tensor(p_gl), torch.tensor(d_gl), ix, qc).cpu().numpy()
        diff = np.abs(ev - qq)
        rep["paths_vs_query"] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()), "n": len(ev)}
    # gradient check outside the boundary: wrapper vs shell-only
    cen_t = torch.tensor(cen, dtype=torch.float64, device="cuda")
    u_t = torch.tensor(u, dtype=torch.float64, device="cuda")
    f1t = torch.tensor(B["f1"], dtype=torch.float64, device="cuda")
    f2t = torch.tensor(B["f2"], dtype=torch.float64, device="cuda")
    torch.manual_seed(0)
    o = (torch.randn(64, 3, dtype=torch.float64, device="cuda") * 0.1).requires_grad_(True)
    d = torch.randn(64, 3, dtype=torch.float64, device="cuda"); d /= d.norm(dim=1, keepdim=True); d.requires_grad_(True)
    val = gq.query_indexed(gs, o, d, ix, qc)
    go = torch.autograd.grad(val.sum(), o, retain_graph=True)[0]
    gd = torch.autograd.grad(val.sum(), d, retain_graph=True)[0]
    # shell-only gradient
    sh0 = gs.sh.clone()
    # build a shell-only gs clone
    cond = (gs.centers.norm(dim=1) < 1.0)[:, None, None]
    gs2 = type(gs)(gs.centers, gs.scales, gs.quats, gs.opacities,
                   torch.where(cond, torch.full_like(gs.sh, -0.5 / C0), gs.sh))
    from gs_env import QueryConfig
    from gs_env.angular import AngularIndex
    ix2 = AngularIndex(gs2, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qc2 = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                      candidate_k=min(ix2.k_bin, max(64, ix2.k_req)))
    o2 = o.detach().clone().requires_grad_(True); d2 = d.detach().clone().requires_grad_(True)
    val2 = gq.query_indexed(gs2, o2, d2, ix2, qc2)
    go2 = torch.autograd.grad(val2.sum(), o2, retain_graph=True)[0]
    gd2 = torch.autograd.grad(val2.sum(), d2, retain_graph=True)[0]
    # boundary mask for the rays: outside if the plane intersection is outside the ellipse
    du = d.detach() @ u_t; t = ((cen_t - o.detach()) @ u_t) / torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
    x = o.detach() + t[:, None] * d.detach(); dx = x - cen_t; X = dx @ f1t; Yc = dx @ f2t
    outside = (du > 1e-6) & (t > 0) & (((X / a_) ** 2 + (Yc / b_) ** 2) > 1.0)
    rep["gradient_outside"] = {
        "n_outside": int(outside.sum()),
        "max_abs_go_diff": float((go - go2)[outside].abs().max()) if bool(outside.any()) else None,
        "max_abs_gd_diff": float((gd - gd2)[outside].abs().max()) if bool(outside.any()) else None,
        "max_abs_go_local": float(go[outside].abs().max()) if bool(outside.any()) else None,
        "max_abs_gd_local": float(gd[outside].abs().max()) if bool(outside.any()) else None,
        "max_abs_go_shell": float(go2[outside].abs().max()) if bool(outside.any()) else None}
    env.set_gs(None, None, s, None)
    gq.query_indexed = orig
    json.dump(rep, open(os.path.join(OUT, "preflight.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
