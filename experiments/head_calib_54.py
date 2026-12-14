"""§5.4 §2-3: near-lamp integral calibration and the four candidate lights.

Calibration set: 32 frames (8 per rotation group, midpoints of the sorted
octiles of the 164 non-internal frames), 256 visible surface origins of the
frozen GS object each, stratified equal-area lamp samples over R1/R2/R3
(>=64 per band, two perturbation seeds, doubling up to 512 per band if the
two seed estimates differ by more than 0.5 %).

For every ray the deployed compositing gives the near-row weights W_ij
(first two hits, transmittance, alpha, cutoff, hard ellipse boundary, shell
occlusion).  q_j = origin- and group-averaged sum_i W_ij dOmega_i; the
near-lamp radiance integral is E = sum_j q_j e_j in linear RGB.

Stages:
  --stage calib --host gs     -> q (4618,), E, per-band/group tables
  --stage check --host gs     -> q_check for the 16 internal frames (GS object)
  --stage check --host nerf   -> q_check for the 16 internal frames (NeRF object)
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")

C0 = 0.28209479177387814
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
OUT = r"D:/projPaperNew/results/head_radial_54"
POSITIONS = [4, 15, 26, 37]
BANDS = ((0.0, 0.7), (0.7, 0.9), (0.9, 1.0))
SEEDS = (20261213, 20261214)
N_LOCAL = 13


def ellipse(meta):
    cen = np.array(meta["boundary_center"], np.float64)
    u = np.array(meta["boundary_u"], np.float64)
    u /= np.linalg.norm(u)
    a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return {"cen": cen, "u": u, "f1": f1, "f2": f2, "a": a, "b": b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calib", "check"], required=True)
    ap.add_argument("--host", choices=["gs", "nerf"], default="gs")
    ap.add_argument("--nband", type=int, default=64)
    ap.add_argument("--save-qframes", action="store_true",
                    help="§5.7: also write per-frame q to q_check57_{host}.npz "
                         "(historical q_check_{host}.npz left untouched)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    import head_gs_bounded_shell_eval  # noqa: F401  §5.3 backend
    from gs_env.nearfield_50 import load_light
    from gs_env.shell_cuda import get_shell
    from gs_env.query import QueryConfig

    light_np = load_light(LIGHT)
    ell = ellipse(light_np["meta"])
    cfgp = CFG[args.host]
    cfg = yaml.load(open(cfgp, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(cfgp).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    sdf = pipeline.sdf_object
    gs = env.gs_env
    from gs_env import fast_query as _fq
    qc = get_shell(gs, _fq.BOUNDARY)
    QCFG = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=305, alpha_clamp=0.9999,
                       transmittance_cutoff=0.01)
    n_s = qc.n_s

    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    groups = {}
    for j in range(len(files)):
        groups.setdefault(rots[j], []).append(j)
    internal = set()
    for g in sorted(groups):
        js = sorted(groups[g], key=lambda j: files[j])
        internal |= {js[p] for p in POSITIONS}
    if args.stage == "calib":
        frames = []
        for g in sorted(groups):
            js = [j for j in sorted(groups[g], key=lambda j: files[j]) if j not in internal]
            n = len(js)
            for k in range(8):
                frames.append((g, js[int((k + 0.5) * n / 8)]))
    else:
        frames = []
        for g in sorted(groups):
            js = sorted(groups[g], key=lambda j: files[j])
            frames += [(g, js[p]) for p in POSITIONS]

    def origins_of(j, npts=256):
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        obs = batch["image"].float().numpy()
        H_, W_ = obs.shape[:2]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H_, W_):
            m = cv2.resize(m, (W_, H_), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(m > 127)
        pos = np.stack([((xs + .5) / W_), ((ys + .5) / H_)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                   mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        tt = np.asarray(pi.t).reshape(-1)
        hit = np.isfinite(tt) & (tt > 0)
        si = sdf.compute_surface_interaction(ray, pi.t)
        sp = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
        sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
        sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
        rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
        good = hit & (-(sn * rd).sum(1) > 0.3)
        sp = sp[good]
        s_env = env.gs_scale
        inv = env.world_transform().inverse()
        og = mi.Point3f(mi.Float(sp[:, 0].astype(np.float32)),
                        mi.Float(sp[:, 1].astype(np.float32)),
                        mi.Float(sp[:, 2].astype(np.float32)))
        pc = inv.transform_affine(og)
        Ogl = np.stack([(np.asarray(pc.z) * 2 - 1) * s_env,
                        (np.asarray(pc.x) * 2 - 1) * s_env,
                        (np.asarray(pc.y) * 2 - 1) * s_env], 1).astype(np.float64)
        rng = np.random.default_rng(1000 + j)
        sel = rng.choice(len(Ogl), min(npts, len(Ogl)), replace=False)
        return Ogl[sel]

    def frame_integrals(j, O, seed, nband):
        """W (13,) integral sums and per-band shares for one frame."""
        # directions: (n_orig, 3*nband, 3)
        rng = np.random.default_rng(seed + 7919 * j)
        nO = len(O)
        dirs = np.zeros((nO, 3 * nband, 3))
        band_id = np.zeros(3 * nband, np.int64)
        for b, (lo, hi) in enumerate(BANDS):
            u1 = rng.random((nO, nband)); u2 = rng.random((nO, nband))
            r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo))
            th = 2 * np.pi * u2
            X = ell["a"] * r * np.cos(th)
            Y = ell["b"] * r * np.sin(th)
            P = (ell["cen"][None, None] + X[..., None] * ell["f1"][None, None]
                 + Y[..., None] * ell["f2"][None, None])
            d = P - O[:, None, :]
            dirs[:, b * nband:(b + 1) * nband] = d / np.maximum(
                np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
            band_id[b * nband:(b + 1) * nband] = b
        Oc = torch.tensor(np.repeat(O[:, None, :], 3 * nband, 1).reshape(-1, 3),
                          dtype=torch.float64, device="cuda")
        Dc = torch.tensor(dirs.reshape(-1, 3), dtype=torch.float64, device="cuda")
        L, aux = qc.forward(Oc, Dc, QCFG)
        ids, valid, keep, loc = aux["ids"], aux["valid"], aux["keep"], aux["local"]
        bf = qc.bf
        alpha = bf._density_alpha(Oc, Dc, bf.centers[ids], bf.sigma2[ids],
                                  bf.opac[ids], QCFG.alpha_clamp)
        msk = (~loc) | keep[:, None]
        w0 = torch.where(valid[:, 0], alpha[:, 0], torch.zeros_like(alpha[:, 0]))
        w0 = torch.where(msk[:, 0], w0, torch.zeros_like(w0))
        b1 = 1 - torch.where(valid[:, 0], alpha[:, 0], torch.zeros_like(alpha[:, 0]))
        alive = valid[:, 0] & (b1 > QCFG.transmittance_cutoff)
        w1 = torch.where(alive & valid[:, 1], b1 * alpha[:, 1],
                         torch.zeros_like(b1))
        w1 = torch.where(msk[:, 1], w1, torch.zeros_like(w1))
        W = torch.zeros((len(Oc), N_LOCAL), dtype=torch.float64, device="cuda")
        ar = torch.arange(len(Oc), device="cuda")
        r0 = torch.where(loc[:, 0], ids[:, 0] - n_s, torch.zeros_like(ids[:, 0]))
        r1 = torch.where(loc[:, 1], ids[:, 1] - n_s, torch.zeros_like(ids[:, 1]))
        W[ar, r0] += torch.where(loc[:, 0], w0, torch.zeros_like(w0))
        W[ar, r1] += torch.where(loc[:, 1], w1, torch.zeros_like(w1))
        W = W.reshape(nO, 3 * nband, N_LOCAL).cpu().numpy()
        # dOmega per sample
        d = dirs
        du = np.abs(d @ ell["u"])
        # t from the plane intersection
        t = ((ell["cen"][None, None] - O[:, None, :]) @ ell["u"]) / np.where(
            np.abs(du) > 1e-9, d @ ell["u"], 1e-9)
        omega = np.zeros(3 * nband)
        for b, (lo, hi) in enumerate(BANDS):
            area = np.pi * ell["a"] * ell["b"] * (hi * hi - lo * lo)
            omega[b * nband:(b + 1) * nband] = area / nband
        dOm = (omega[None, :] * du) / np.maximum(t * t, 1e-12)
        q_frame = (W * dOm[:, :, None]).sum(axis=(0, 1)) / nO
        q_band = np.stack([(W[:, b * nband:(b + 1) * nband]
                            * dOm[:, b * nband:(b + 1) * nband, None]).sum(axis=(0, 1)) / nO
                           for b in range(3)])
        return q_frame, q_band, L.detach().cpu().numpy()

    q_by_group = {}
    band_by_group = {}
    per_frame = {}
    q_per_frame_list = []
    for gi, (g, j) in enumerate(frames):
        O = origins_of(j)
        nb = args.nband
        conv = False
        while True:
            q_s, band_s = [], []
            for s in SEEDS:
                qf, bf_, _ = frame_integrals(j, O, s, nb)
                q_s.append(qf); band_s.append(bf_)
            q_frame = np.mean(q_s, axis=0)
            dq = np.abs(q_s[0] - q_s[1]).sum() / max(np.abs(q_frame).sum(), 1e-30)
            if dq <= 0.005:
                conv = True
                break
            if nb >= 2048:
                break
            nb *= 2
        q_per_frame_list.append(q_frame)
        per_frame[str(j)] = {"group": float(g), "file": files[j], "n_origin": int(len(O)),
                             "nband": int(nb), "converged": bool(conv),
                             "seed_rel_diff": float(dq)}
        q_by_group.setdefault(g, []).append(q_frame)
        band_by_group.setdefault(g, []).append(np.mean(band_s, axis=0))
        print(f"[{args.stage} {args.host}] frame {j} g={g} nO={len(O)} "
              f"seed_diff={dq:.4f}", flush=True)
    gs_ = sorted(q_by_group)
    q = np.mean([np.mean(q_by_group[g], axis=0) for g in gs_], axis=0)
    band = np.mean([np.mean(band_by_group[g], axis=0) for g in gs_], axis=0)
    rep = {"host": args.host, "stage": args.stage, "nband": args.nband,
           "frames": per_frame, "groups": [float(g) for g in gs_],
           "q_local": q.tolist(), "q_band_local": band.tolist()}
    order = [int(k) for k in sorted(per_frame, key=lambda x: int(x))]
    q_frames = np.stack([np.mean(q_by_group[per_frame[str(j)]["group"]], axis=0) * 0 + 0
                         for j in order]) if False else None
    if not args.save_qframes:
        np.savez(os.path.join(OUT, f"q_{args.stage}_{args.host}.npz"),
                 q=q, q_band=band, q_frames=np.stack(q_per_frame_list))
    if args.save_qframes:
        order = sorted(per_frame, key=lambda x: int(x))
        qf = np.stack([q_per_frame_list[[int(k) for k in order].index(int(k))] for k in order])
        np.savez(os.path.join(OUT, f"q_{args.stage}57_{args.host}.npz"),
                 q=q, q_band=band, q_frames=qf,
                 frames=np.array([per_frame[k]["file"] for k in order]),
                 groups=np.array([per_frame[k]["group"] for k in order]))
    json.dump(rep, open(os.path.join(OUT, f"q_{args.stage}_{args.host}.json"), "w"),
              indent=1)
    print("q near:", np.round(q[n_s:], 1).tolist(), flush=True)
    print("band near (R1/R2/R3):", np.round(band[:, n_s:].sum(1), 1).tolist(), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
