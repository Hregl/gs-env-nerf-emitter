"""§5.9 direct training-image response construction and blocks59.npz builder.

For each CALIB frame and response seed pair (2001, 3001; each = 4x64-spp
batches base..base+3, formal protocol, raw un-denoised linear film output):
  * capture pre-light T per channel, p, wi, valid_ray, actual ds.uv before/inside
    evaluate_light/eval_sample_two (fixed capture of head_transport59);
  * film develops each batch as the per-pixel mean over deposited samples
    (weight AOV = det*ray_weight normalized to 1); count per pixel is measured
    from actual ds.uv;
  * X[pixel,j,k,c] = mean_batches sum_{samples in batch landing in pixel}
        T_c * w_j * B_k / count_b[pixel]
    with w_j = deployed shell-kernel near weight (occlusion, extinction, keep,
    cutoff) and B_k(d) from the A-metadata axes;
  * A linear intercept = mean of the same four raw batch renders;
  * blocks[c,(j,k),...] via fit59.block on eroded foreground, L20 core and
    ring15 regions; present mask recorded; empty regions zero.
Validation (seed 2001 on 4 validation frames, in-process native renders):
  all near emission off (extinction on), constant DC, fixed random nonnegative
  direction table seed 5903; compare predicted vs direct native raw images.
Also reports the real-transport integral sum_pixels X on full-image validation
frames.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
sys.path.insert(0, r"D:/projPaperNew/tools")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import head_light59 as HL
import head_dir59 as D59
import paths59
import fit59
from head_transport59 import near_weights_torch, mig, vec3, vec2, col3

CHUNK = 262144
SPP = 256
BATCH = 64
NBATCH = SPP // BATCH
Y = HL.Y
WIDTH = 0.15


def sha16(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="", help="default all 32 CALIB frames")
    ap.add_argument("--seeds", default="2001,3001")
    ap.add_argument("--val-frames", default="0002,0008,0014,0021")
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--outdir", default=HL.OUT)
    ap.add_argument("--blocks-out", default="")
    ap.add_argument("--lightpath", default=HL.LIGHT)
    args = ap.parse_args()
    frames = ([x.strip() for x in args.frames.split(",") if x.strip()]
              if args.frames else list(HL.CALIB))
    bases = [int(x) for x in args.seeds.split(",") if x.strip()]
    assert set(bases) <= {2001, 3001}
    val_frames = set(x.strip() for x in args.val_frames.split(",") if x.strip())
    os.makedirs(os.path.join(args.outdir, "fit"), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "native"), exist_ok=True)

    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from emitters.vMF import VonMisesFisherEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq

    d = HL.setup_host("gs", args.lightpath, attach_nerf=False)
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    sdf = pipeline.sdf_object
    step = int(d["step"])
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qcfg = env.gs_cfg
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    el = D59.ellipse_from_A(args.lightpath)
    e_all, ck = HL.light_e0(args.lightpath)
    e0 = np.asarray(e_all[HL.NEAR_FIRST:HL.NEAR_FIRST + 13], np.float64)
    assert np.all(np.isfinite(e0)) and e0.shape == (13, 3)
    cap_coef = 2.0 * e0.max(0)
    # frozen test lights for response validation
    C_off = np.zeros((13, 4, 3), np.float64)
    dc = e0.mean(0)
    C_dc = np.repeat(dc[None, None, :], 13, axis=0)
    C_dc = np.repeat(C_dc, 4, axis=1)
    rng_s5903 = np.random.default_rng(5903)
    C_rand = rng_s5903.uniform(0.0, 1.0, (13, 4, 3)) * cap_coef[None, None, :]
    TEST_LIGHTS = {"off": C_off, "dc": C_dc, "rand5903": C_rand}
    e0_orig_t = qc.e_n.detach().clone()

    sensor_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")

    # ---------------- capture hooks ----------------
    orig_el = ReparamSplitLightIntegrator.evaluate_light
    CAP = {"stage": "off"}

    def capture_el(self, scene_, var_dict):
        if CAP.get("stage") == "native":
            ctx = {}
            ctx["pre"] = col3(var_dict["rgb"])
            ctx["p"] = vec3(var_dict["p"])
            ctx["wi"] = vec3(var_dict["wi"])
            ctx["valid"] = mig(var_dict["valid_ray"], np.float32)
            ctx["active"] = mig(var_dict["active_s"], np.bool_)
            ctx["n_all"] = int(dr.width(var_dict["p"]))
            ctx["W"] = np.asarray(env.world_transform().matrix,
                                  np.float64).reshape(4, 4)
            ctx["scale"] = float(env.gs_scale)
            ctx["camera_idx"] = int(getattr(env, "camera_idx", -1))
            CAP["ctx"] = ctx
        return orig_el(self, scene_, var_dict)

    def eval_two_capture(self, sensor, block, _aovs, rgb, valid_ray, det, aovs_,
                         aperture_sample, ray, active=mi.Bool(True)):
        it = dr.zeros(mi.Interaction3f)
        it.p = ray.o + ray.d
        ds, ray_weight = sensor.sample_direction(it, aperture_sample)
        ray_weight = dr.select(ray_weight > 0.0, ray_weight / dr.detach(ray_weight), 1.0)
        ray_weight = dr.replace_grad(type(ray_weight)(1.0), ray_weight)
        position_sample = ds.uv
        rgb = ray_weight * rgb
        if CAP.get("stage") == "native":
            CAP["uv"] = vec2(ds.uv)
        has_alpha_channel = block.channel_count() == 5 + len(aovs_)
        aovs = [None] * 3
        aovs[0] = rgb.x
        aovs[1] = rgb.y
        aovs[2] = rgb.z
        if has_alpha_channel:
            aovs.append(valid_ray)
        aovs.append(dr.replace_grad(mi.Float(1.0), det * ray_weight[0]))
        aovs = aovs + aovs_
        block.put(position_sample, aovs, active)

    ReparamSplitLightIntegrator.evaluate_light = capture_el
    ReparamSplitLightIntegrator.eval_sample_two = eval_two_capture

    def set_coeff_direction(C):
        C = np.ascontiguousarray(D59.check_coeff(np.asarray(C, np.float64)))
        key = hashlib.sha256(C.tobytes() + np.ascontiguousarray(el["f1"]).tobytes() +
                             np.ascontiguousarray(el["f2"]).tobytes() +
                             str(float(WIDTH)).encode()).hexdigest()
        qc.set_direction(C, el["f1"], el["f2"], WIDTH, key=key)

    # ---------------- frame data / masks ----------------
    def frame_info(stem):
        j = stem2j[stem]
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        exr = os.path.join(HL.DATA, "images", stem + ".exr")
        if not os.path.exists(exr):
            exr = str(pth)
        obs = cv2.imread(exr, cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        assert obs.shape == (512, 512, 3), (stem, obs.shape)
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (512, 512):
            m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA)
        fg = m > 127
        fg_er = cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8),
                          iterations=1) > 0
        lum = obs @ Y
        core = (~fg) & (lum > 20.0)
        ring15 = cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ring15 = ring15 & ~core & ~fg
        regs = {"fg": fg_er, "core": core, "ring15": ring15}
        return dict(stem=stem, j=j, group=float(rots[j]), obs=obs, fg=fg,
                    regs=regs, present=np.array([regs[k].sum() > 0 for k in
                                                 ("fg", "core", "ring15")]),
                    px={k: np.flatnonzero(v.reshape(-1)) for k, v in regs.items()})

    finfo = {s: frame_info(s) for s in frames}
    val_active = (not args.skip_validation) and (2001 in bases)

    # ---------------- render + capture + response ----------------
    e0_dev = torch.as_tensor(e0, dtype=torch.float64, device=qc.e_n.device)
    delta_cache = {}

    def delta_dev(name):
        if name not in delta_cache:
            C = TEST_LIGHTS[name]
            delta = torch.as_tensor(C - e0[:, None, :], dtype=torch.float64,
                                    device=qc.e_n.device)
            delta_cache[name] = delta.reshape(52, 3).contiguous()
        return delta_cache[name]

    def render_native_test(sensor, base, C):
        set_coeff_direction(C)
        CAP.clear()
        CAP["stage"] = "off"
        raw = render_aggregate(scene, sensor=sensor, spp=SPP,
                               spp_per_batch=BATCH, power_of_two=False,
                               seed=base, denoise_no_gbuffer=False,
                               params=pipeline.params)
        torch.cuda.synchronize()
        qc.clear_direction()
        return np.asarray(raw, np.float64)[..., :3]

    def compare_pred_native(pred, native, A_img, fg):
        def rl(a, b, m=None):
            if m is not None:
                a, b = a[m], b[m]
            den = float(np.abs(b).sum())
            num = float(np.abs(a - b).sum())
            return {"rel_l1": (num / den) if den > 1e-12 else None,
                    "abs": num, "den": den,
                    "max_abs": float(np.abs(a - b).max())}
        pd = pred - A_img
        nd = native - A_img
        return {"full": rl(pred, native),
                "fg": rl(pred, native, fg),
                "diff_full": rl(pd, nd),
                "diff_fg": rl(pd, nd, fg),
                "pred_delta_abs": float(np.abs(pd).sum()),
                "native_delta_abs": float(np.abs(nd).sum())}

    def render_capture_batch(sensor, seed_batch, seed_grad_batch):
        CAP.clear()
        CAP["stage"] = "native"
        img = mi.render(scene, sensor=sensor, params=pipeline.params,
                        spp=BATCH, spp_grad=BATCH,
                        seed=seed_batch, seed_grad=seed_grad_batch)
        torch.cuda.synchronize()
        CAP["stage"] = "off"
        raw = np.asarray(img, np.float32)[..., :3].astype(np.float64)
        ctx = CAP["ctx"]
        uv = CAP["uv"]
        CAP.clear()
        return raw, ctx, uv

    def process_batch(raw_b, ctx, uv, fi, full_mode, X_flat_gpu, n_need,
                      local_pix):
        n_all = ctx["n_all"]
        assert uv.shape == (n_all, 2), (uv.shape, n_all)
        assert ctx["p"].shape == (n_all, 3)
        us = np.floor(uv[:, 0]).astype(np.int64)
        vs = np.floor(uv[:, 1]).astype(np.int64)
        inrange = (us >= 0) & (us < 512) & (vs >= 0) & (vs < 512)
        pix = np.clip(us, 0, 511) + np.clip(vs, 0, 511) * 512
        counts = np.bincount(pix[inrange], minlength=512 * 512)
        act = ctx["active"]
        assert act.shape == (n_all,)
        if full_mode:
            selmask = inrange & act
        else:
            need = np.zeros(512 * 512, bool)
            need[local_pix >= 0] = True
            selmask = inrange & act & need[pix]
        sel = np.flatnonzero(selmask)
        m = len(sel)
        if m == 0:
            return {"n_sel": 0}
        pix_sel = pix[sel]
        p_sel = ctx["p"][sel].astype(np.float64)
        wi_sel = ctx["wi"][sel].astype(np.float64)
        T_sel = ctx["pre"][sel].astype(np.float64)
        P, D = HL.gl_bundle(p_sel, wi_sel, ctx["W"], ctx["scale"])
        dn = np.linalg.norm(D, axis=1, keepdims=True)
        D = D / np.maximum(dn, 1e-30)
        B = HL.basis(D, el["f1"], el["f2"], WIDTH)
        c_inv = np.where(counts[pix_sel] > 0, 1.0 / np.maximum(counts[pix_sel], 1), 0.0)
        pl = local_pix[pix_sel].astype(np.int64)
        # to GPU
        P_t = torch.as_tensor(P, dtype=torch.float64, device="cuda")
        D_t = torch.as_tensor(D, dtype=torch.float64, device="cuda")
        T_t = torch.as_tensor(T_sel, dtype=torch.float64, device="cuda")
        B_t = torch.as_tensor(B, dtype=torch.float64, device="cuda")
        ci_t = torch.as_tensor(c_inv, dtype=torch.float64, device="cuda")
        pl_t = torch.as_tensor(pl, dtype=torch.int64, device="cuda")
        kk = torch.arange(4, device="cuda", dtype=torch.int64)[None, :, None]
        cc = torch.arange(3, device="cuda", dtype=torch.int64)[None, None, :]
        fb_total = 0
        hits_hist = 0
        for st in range(0, m, CHUNK):
            en = min(st + CHUNK, m)
            Pc, Dc = P_t[st:en], D_t[st:en]
            Lsh, aux = qc.forward(Pc, Dc, qcfg)
            fb_total += int(aux["fb"].sum())
            jn, wn = near_weights_torch(qc, Pc, Dc, aux["ids"], aux["valid"],
                                        aux["keep"], qcfg)
            jn = jn.long()
            for s in (0, 1):
                j = jn[:, s]
                w = wn[:, s]
                mask = (j >= 0) & (w > 0)
                if not bool(mask.any()):
                    continue
                jm = j[mask]
                wm = w[mask]
                Bm = B_t[st:en][mask]
                Tm = T_t[st:en][mask]
                ci = ci_t[st:en][mask]
                pim = pl_t[st:en][mask]
                q = wm[:, None] * Bm                      # [mv,4]
                val = (q[:, :, None] * Tm[:, None, :]) * ci[:, None, None]
                idx = (pim[:, None, None] * 156 +
                       (jm[:, None, None] * 4 + kk) * 3 + cc)
                X_flat_gpu.index_add_(0, idx.reshape(-1), val.reshape(-1))
                hits_hist += int(mask.sum())
        return {"n_sel": int(m), "n_deposit_rows": int(inrange.sum()),
                "count_min": int(counts[counts > 0].min()),
                "count_max": int(counts.max()),
                "fallback_rays": int(fb_total), "near_weight_rows": int(hits_hist),
                "uv_mismatch": None}

    blocks = {b: np.zeros((len(frames), 3, 3, fit59.K + 1, fit59.K + 1),
                          np.float64) for b in bases}
    present = np.zeros((len(frames), 3), bool)
    for i, stem in enumerate(frames):
        fi = finfo[stem]
        present[i] = fi["present"]
        j = fi["j"]
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        sensor = sensor_gen(j)
        rot.apply_mi_sensor(sensor, idx)
        # regs are indexed against original foreground/core/ring; local maps
        for bi, base in enumerate(bases):
            do_val = val_active and (base == 2001) and (stem in val_frames)
            full_mode = bool(do_val)
            if full_mode:
                need_mask = np.ones(512 * 512, bool)
            else:
                need_mask = np.zeros(512 * 512, bool)
                for k in ("fg", "core", "ring15"):
                    need_mask[fi["px"][k]] = True
            local_pix = np.full(512 * 512, -1, np.int64)
            idxs = np.flatnonzero(need_mask)
            local_pix[idxs] = np.arange(len(idxs), dtype=np.int64)
            n_need = len(idxs)
            X_flat_gpu = torch.zeros(n_need * 156, dtype=torch.float64, device="cuda")
            raw_sum = None
            t0 = time.perf_counter()
            batch_diag = []
            for b in range(NBATCH):
                raw_b, ctx, uv = render_capture_batch(sensor, base + b, base + NBATCH + b)
                if raw_sum is None:
                    raw_sum = raw_b.astype(np.float32)
                else:
                    raw_sum = raw_sum + raw_b.astype(np.float32)
                dgb = process_batch(raw_b, ctx, uv, fi, full_mode, X_flat_gpu,
                                    n_need, local_pix)
                batch_diag.append(dgb)
                del ctx, uv, raw_b
            A_np = (raw_sum / np.float32(NBATCH)).astype(np.float64)  # [512,512,3]
            X_flat_gpu /= NBATCH
            X_gpu = X_flat_gpu.reshape(n_need, 52, 3)
            # blocks from regions
            for ri, rname in enumerate(("fg", "core", "ring15")):
                pxs = fi["px"][rname]
                if len(pxs) == 0:
                    continue
                loc = local_pix[pxs]
                assert (loc >= 0).all()
                Xr = X_gpu[torch.as_tensor(loc, dtype=torch.long, device="cuda")].cpu().numpy().astype(np.float64)
                Ar = A_np.reshape(-1, 3)[pxs]
                yr = fi["obs"].reshape(-1, 3)[pxs]
                kind = "fg" if rname == "fg" else rname
                blk = fit59.block(Ar, Xr, yr, e0, kind=kind)
                assert blk is not None and blk.shape == (3, 53, 53)
                assert np.isfinite(blk).all()
                blocks[base][i, ri] = blk
            val_rec = None
            if full_mode:
                A_flat = torch.as_tensor(A_np.reshape(-1, 3), dtype=torch.float64,
                                         device="cuda")
                val_rec = {"frame": stem, "base": base}
                # real-transport integral from actual camera paths (full image)
                X_lum = (X_gpu * torch.as_tensor(Y, dtype=torch.float64,
                                                 device="cuda")[None, None, :]).sum(2)
                q_real_rgb = X_gpu.sum(0).cpu().numpy().astype(np.float64)  # [52,3]
                q_real_lum = X_lum.sum(0).cpu().numpy().astype(np.float64)  # [52]
                val_rec["real_transport_sum_pixels"] = {
                    "q_real_lum_sum": float(q_real_lum.sum()),
                    "q_real_rgb_sum": q_real_rgb.sum(0).tolist(),
                    "q_real_lum_13x4": q_real_lum.reshape(13, 4).tolist(),
                    "q_real_rgb_abs_lum_mean": float(
                        np.abs(q_real_rgb).sum())}
                for name in ("off", "dc", "rand5903"):
                    dl = delta_dev(name)
                    pred = (A_flat + torch.einsum("npc,pc->nc", X_gpu, dl)
                            ).cpu().numpy().reshape(512, 512, 3)
                    native = render_native_test(sensor, base, TEST_LIGHTS[name])
                    val_rec[name] = compare_pred_native(pred, native, A_np, fi["fg"])
                    print(f"[build59 val {stem} {name}] full {val_rec[name]['full']['rel_l1']} "
                          f"fg {val_rec[name]['fg']['rel_l1']} "
                          f"diff_full {val_rec[name]['diff_full']['rel_l1']} "
                          f"diff_fg {val_rec[name]['diff_fg']['rel_l1']}", flush=True)
                del A_flat
            rec = {"frame": stem, "base": base, "group": fi["group"],
                   "n_need": int(n_need), "full_image": bool(full_mode),
                   "batches": batch_diag,
                   "A_sha16": sha16(A_np.astype(np.float32)),
                   "wall_s": float(time.perf_counter() - t0),
                   "validation": val_rec}
            print(f"[build59] {stem} base {base} n_need {n_need} "
                  f"fb {sum(d.get('fallback_rays', 0) for d in batch_diag)} "
                  f"nearrows {sum(d.get('near_weight_rows', 0) for d in batch_diag)} "
                  f"wall {rec['wall_s']:.1f}s", flush=True)
            # save per-frame record incrementally
            with open(os.path.join(args.outdir, "fit",
                                   f"build59_{stem}_{base}.json"), "w") as fh:
                json.dump(rec, fh, indent=1)
            del X_flat_gpu, X_gpu, raw_sum, A_np
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        # end seeds
    # save blocks npz
    if set(bases) == {2001, 3001}:
        # order exactly as CALIB expected by train59.load
        idx_order = np.array([frames.index(s) for s in HL.CALIB])
        # if frames all CALIB then identity
    else:
        idx_order = np.arange(len(frames))
    q_cal_path = os.path.join(args.outdir, "calib", "calib59_calib_gs_5901.npz")
    if os.path.exists(q_cal_path):
        qz = np.load(q_cal_path)
        qmap = {str(s): qz["q_frames"][k] for k, s in enumerate(qz["frames"])}
        qstack = np.stack([qmap[s] for s in frames], 0)
    else:
        qstack = np.zeros((len(frames), 13, 4), np.float64)
        print("WARNING q calib not found; zero q written", flush=True)
    blk_out = args.blocks_out or os.path.join(args.outdir, "blocks59.npz")
    np.savez(blk_out,
             frames=np.array(frames),
             groups=np.array([finfo[s]["group"] for s in frames], np.float64),
             host=np.array("gs"),
             light_sha256=np.array(HL.LIGHT_SHA),
             seeds=np.array(bases, np.int64),
             e0=e0,
             q=qstack,
             blocks=np.stack([blocks[b] for b in bases], 0),
             present=present)
    meta = {"block_path": blk_out, "frames": frames, "present": present.tolist(),
            "val_frames": sorted(val_frames), "test_lights": {
                k: {"C_sha16": sha16(v), "C_min": float(v.min()),
                    "C_max": float(v.max()), "C_mean": v.mean((0, 1)).tolist()}
                for k, v in TEST_LIGHTS.items()},
            "cap_coef": cap_coef.tolist(), "e0": e0.tolist(),
            "near_degree": 13, "K": 52, "spp": SPP, "spp_per_batch": BATCH,
            "seeds": bases}
    with open(os.path.join(args.outdir, "fit", "build59_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("[build59] DONE", blk_out, flush=True)


if __name__ == "__main__":
    main()
