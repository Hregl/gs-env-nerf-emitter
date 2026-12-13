"""§4.18: per-ray audit of the 53 lamp Gaussians in arm B.

For lamp-core / lamp-edge / outside rays from the three held-out positions:
  - confirm the first Mitsuba hit is the emissive lamp face;
  - query arm B through the normal indexed entry with the 53 lamp rows'
    decoded linear emission set to 0 and to 1; the difference is the effective
    lamp composite weight W_lamp(r);
  - replicate the selection/hit/depth accounting for the same rays and compare
    with the weight;
  - repeat through the full (brute-force) query entry, with the normal and a
    larger depth cap.

Outputs: results/lightval/ray_audit.json
"""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch

OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
LAMP_X, HY, HZ, CZ = -1.98, 0.5, 0.5, 1.3
C0 = 0.28209479177387814
TARGETS = {"core": [-1.98, 0.0, 1.3], "edge": [-1.98, 0.47, 1.3], "outside": [-1.98, 0.75, 1.3]}


def exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def lum(x):
    return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.query import query_indexed, query
    from gs_env.support import SupportSurface
    from lightval_scene import scene_dict

    import hashlib
    ck = torch.load(os.path.join(OUT, "gs_light_B.pt"), map_location="cpu", weights_only=False)
    sha = hashlib.sha256(open(os.path.join(OUT, "gs_light_B.pt"), "rb").read()).hexdigest()
    centers0 = ck["centers"].numpy()
    lamp_rows = np.nonzero((np.abs(centers0[:, 0] - LAMP_X) < 0.01)
                             & (np.abs(centers0[:, 1]) <= HY + 1e-3)
                             & (np.abs(centers0[:, 2] - 0.1) <= HZ + 1e-3))[0]
    sh0 = ck["sh"].double().clone()
    e0 = torch.clamp(0.5 + C0 * sh0, min=0.0)
    print("B sha", sha, "lamp rows", len(lamp_rows), "centers", centers0[lamp_rows][:3].tolist())

    def variant(e_target):
        sh = sh0.clone()
        sh[lamp_rows] = (e_target - 0.5) / C0
        return sh

    def build(shv):
        return GaussianEnv(ck["centers"].double().to("cuda"), ck["scales"].double().to("cuda"),
                           ck["quats"].double().to("cuda"), ck["opacities"].double().to("cuda"),
                           shv.to("cuda"))

    g_actual = build(sh0)
    g_zero = build(variant(0.0))
    g_one = build(variant(1.0))
    ix = AngularIndex(g_actual, (0., 0., 0.), 2.2, 0.7, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    qc8 = QueryConfig(max_depth=8, support="sigma3", chunk_size=8192, fast_topk=True,
                      candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    # selection/accounting replication
    centers = g_actual.centers.double(); scales = g_actual.scales.double()
    quats = g_actual.quats.double(); opac = g_actual.opacities.double()
    rotm = quat_to_matrix(quats)

    def account(o, d, max_depth=2):
        idx, mask, count, fallback = ix.select(o, d, qc.candidate_k)
        m, k = idx.shape
        cg = centers[idx]; sg = scales[idx]; rg = rotm[idx]; og = opac[idx]
        o_l = torch.einsum("mkj,mkji->mki", o[:, None, :] - cg, rg) / sg
        d_l = torch.einsum("mj,mkji->mki", d, rg) / sg
        sup = SupportSurface("sigma3", dtype=o.dtype)
        t_hit, valid = sup.hit(o_l, d_l)
        valid = valid & mask
        t_hit = torch.where(valid, t_hit, torch.full_like(t_hit, float("inf")))
        a = (d_l * d_l).sum(-1); b = (o_l * d_l).sum(-1)
        t = -b / torch.clamp(a, min=1e-30); p = o_l + t[..., None] * d_l
        dens = torch.exp(-0.5 * (p * p).sum(-1))
        alpha = torch.clamp(og * dens, max=qc.alpha_clamp)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        steps = max(1, min(max_depth, k))
        order = torch.topk(t_hit, steps, dim=1, largest=False, sorted=True).indices
        nv = valid.sum(1)
        beta = torch.ones(m, dtype=o.dtype, device=o.device); alive = nv > 0
        out = []
        for i in range(m):
            lamps_in_cand = int(torch.isin(idx[i][mask[i]], torch.tensor(lamp_rows, device=o.device)).sum())
            lam_hit = 0; lam_sel = 0; trans_sum = 0.0; W = 0.0
            bt = 1.0
            for kk in range(steps):
                if not (alive[i] and kk < nv[i]):
                    continue
                col = order[i, kk]
                a_k = float(alpha[i, col])
                gj = int(idx[i, col])
                trans_sum += bt * a_k
                if gj in lamp_rows:
                    lam_sel += 1; W += bt * a_k
                bt *= (1.0 - a_k)
            # hits among lamp rows
            lam_hit = int(sum(1 for j in range(k) if bool(mask[i, j]) and int(idx[i, j]) in lamp_rows))
            out.append({"cand": int(mask[i].sum()), "lamp_in_cand": lamps_in_cand,
                        "lamp_hit": lam_hit, "lamp_selected": lam_sel,
                        "alpha_sum": trans_sum, "W_lamp": W, "fallback": bool(fallback[i])})
        return out

    scene = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(POS["pos0"].tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    # GT maps for reference
    Wm, Hm = 256, 128
    sensor = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
        "film": {"type": "hdrfilm", "width": Wm, "height": Hm, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    pos2 = mi.Point2f(((xx.ravel() + 0.5) / Wm).astype(np.float32), ((yy.ravel() + 0.5) / Hm).astype(np.float32))
    rays_m, _ = sensor.sample_ray(0., 0., pos2, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rays_m.d).reshape(-1, 3).astype(np.float64)

    rows = []
    for name, p in POS.items():
        gtmap = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        ygt = lum(gtmap).ravel()
        for kind, tgt in TARGETS.items():
            dv = np.array(tgt, float) - p; dv /= np.linalg.norm(dv)
            d_t = torch.tensor(dv[None, :]).double().cuda()
            o_t = torch.tensor((p - CENTER)[None, :]).double().cuda()
            # Mitsuba first hit on this exact ray
            ray = mi.Ray3f(mi.Point3f(float(p[0]), float(p[1]), float(p[2])),
                           mi.Vector3f(float(dv[0]), float(dv[1]), float(dv[2])))
            si = scene.ray_intersect(ray)
            _valid = bool(np.asarray(si.is_valid()).any())
            ph = np.asarray(si.p).reshape(-1, 3)[0] if _valid else None
            is_lamp = _valid and abs(ph[0] - LAMP_X) < 0.01 and abs(ph[1]) <= HY + 1e-3 and abs(ph[2] - CZ) <= HZ + 1e-3
            acc = account(o_t, d_t, 2)[0]
            acc8 = account(o_t, d_t, 8)[0]
            def q(g, cfg):
                return query_indexed(g, o_t, d_t, ix, cfg=cfg).cpu().numpy()[0]
            def qf(g, cfg):
                return query(g, o_t, d_t, cfg=cfg).cpu().numpy()[0]
            L_act = q(g_actual, qc); L0 = q(g_zero, qc); L1 = q(g_one, qc)
            Wq = L1 - L0
            Lf = qf(g_actual, qc); Lf0 = qf(g_zero, qc); Lf1 = qf(g_one, qc)
            Wf = Lf1 - Lf0
            Lf8 = qf(g_actual, qc8)
            # GT luminance: nearest direction in the incident map
            k = int(np.argmax(dm @ dv))
            gt_l = float(ygt[k])
            lc = centers0[lamp_rows]
            rel = lc - (p - CENTER)[None, :]
            perp = np.linalg.norm(rel - (rel @ dv)[:, None] * dv[None, :], axis=1)
            row = {"pos": name, "kind": kind, "mitsuba_hit_lamp": bool(is_lamp),
                   "nearest_lamp_center_dist": float(perp.min()), "hit_p": None if ph is None else ph.tolist(),
                   "gt_lum": gt_l, "actual_rgb": L_act.tolist(), "actual_lum": float(lum(L_act)),
                   "W_query_rgb": Wq.tolist(), "W_query_lum": float(lum(Wq)),
                   "W_full_rgb": Wf.tolist(), "W_full_lum": float(lum(Wf)),
                   "full_lum": float(lum(Lf)), "full_depth8_lum": float(lum(Lf8)),
                   "account": acc, "account_depth8": acc8}
            rows.append(row)
            print(name, kind, "lamp", is_lamp, "gt", round(gt_l, 2), "act", round(row["actual_lum"], 3),
                  "W", round(row["W_query_lum"], 4), "Wfull", round(row["W_full_lum"], 4),
                  "cand", acc["cand"], "lamp_cand", acc["lamp_in_cand"], "lamp_hit", acc["lamp_hit"],
                  "lamp_sel", acc["lamp_selected"], flush=True)
    json.dump({"sha_B": sha, "n_lamp": int(len(lamp_rows)), "rows": rows},
              open(os.path.join(OUT, "ray_audit.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
