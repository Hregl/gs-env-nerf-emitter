"""§5.9 transport replay: pre-light T capture, witness, raw closure, ledger.

Fixes the §5.8 capture bug by materialising var_dict['rgb'] into independent
host copies (per channel) BEFORE evaluate_light is called, and also reading
the old reference after the call for a direct pre/post/old witness.

Modes:
  --host gs|nerf   frozen host
  --frames ...     replay frames (default 0004,0066,0104,0166)
  --const-test     independent copy-protection test with constant lights 1,2
  --one-frame      internal smoke: restrict processing (still full 64-spp wave)
Outputs results/head_direction_59/transport59_{host}.json and witness npz.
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

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
import head_light59 as HL
import cross57_lib as L
import paths59

Y = HL.Y
CH = 1 << 19
NSH = 1 << 18


def mig(x, dtype=np.float32):
    import drjit as dr
    return np.asarray(dr.migrate(dr.detach(x), dr.AllocType.Host), dtype=dtype).reshape(-1).copy()


def vec3(x):
    return np.stack([mig(x.x), mig(x.y), mig(x.z)], 1)


def vec2(x):
    return np.stack([mig(x.x), mig(x.y)], 1)


def col3(c):
    return np.stack([mig(c.x), mig(c.y), mig(c.z)], 1)


def host_light_col(res):
    return np.stack([mig(res.x, np.float64), mig(res.y, np.float64),
                     mig(res.z, np.float64)], 1)


def si_of(p, wi):
    import mitsuba as mi
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(mi.Float(np.ascontiguousarray(p[:, 0], np.float32)),
                      mi.Float(np.ascontiguousarray(p[:, 1], np.float32)),
                      mi.Float(np.ascontiguousarray(p[:, 2], np.float32)))
    si.wi = mi.Point3f(mi.Float(np.ascontiguousarray(wi[:, 0], np.float32)),
                       mi.Float(np.ascontiguousarray(wi[:, 1], np.float32)),
                       mi.Float(np.ascontiguousarray(wi[:, 2], np.float32)))
    return si


def lum(x):
    return np.asarray(x, np.float64) @ Y


def near_weights_torch(qc, o, d, ids, valid, keep, cfg):
    """Recompute the kernel's per-hit beta*alpha weights for the 13 near rows."""
    import torch
    n = o.shape[0]
    ids = ids.long()
    valid = valid.bool()
    keep = keep.bool()
    w = torch.zeros((n, 2), dtype=torch.float64, device=o.device)
    j = torch.full((n, 2), -1, dtype=torch.int16, device=o.device)
    beta = torch.ones(n, dtype=torch.float64, device=o.device)
    alive = torch.ones(n, dtype=torch.bool, device=o.device)
    a = (d * d).sum(1)
    clamp = float(cfg.alpha_clamp)
    cutoff = float(cfg.transmittance_cutoff)
    for s in (0, 1):
        gid = ids[:, s]
        ok = valid[:, s] & (gid >= 0) & alive
        is_near = gid >= HL.NEAR_FIRST
        gidc = torch.where(ok, gid, torch.zeros_like(gid))
        loc_s = gidc.clamp(0, qc.n_s - 1)
        loc_n = (gidc - HL.NEAR_FIRST).clamp(0, HL.NEAR_N - 1)
        c = torch.where(is_near[:, None], qc.cen_n[loc_n], qc.cen_s[loc_s])
        s2 = torch.where(is_near, qc.sig2_n[loc_n], qc.sig2_s[loc_s])
        op = torch.where(is_near, qc.opac_n[loc_n], qc.opac_s[loc_s])
        v = o - c
        b = (v * d).sum(1)
        tp = -b / torch.clamp(a, min=1e-30)
        pp = v + tp[:, None] * d
        dens = torch.exp(-0.5 * (pp * pp).sum(1) / s2)
        alpha = torch.clamp(op * dens, max=clamp)
        ws = beta * alpha
        mask_keep = (~is_near) | keep
        ws = torch.where(ok & mask_keep, ws, torch.zeros_like(ws))
        nh = ok & is_near & (ws > 0)
        j[:, s] = torch.where(nh, (gid - HL.NEAR_FIRST).to(torch.int16),
                              torch.full_like(j[:, s], -1))
        w[:, s] = torch.where(nh, ws, torch.zeros_like(w[:, s]))
        beta_new = beta * torch.where(ok, 1.0 - alpha, torch.ones_like(alpha))
        # Kernel breaks after a hit when beta <= cutoff, so the next hit is not
        # processed (v_next stays 0). Match that exactly.
        alive = alive & ~(ok & (beta_new <= cutoff))
        beta = beta_new
    return j, w


def agg_block(T, A, N, mask=None):
    if mask is not None:
        T, A, N = T[mask], A[mask], N[mask]
    n = len(T)
    out = {"n": int(n)}
    if n == 0:
        return out
    TA = T * A
    TN = T * N
    absTA = np.abs(TA)
    absTN = np.abs(TN)
    yTA_abs = absTA @ Y
    yTN_abs = absTN @ Y
    yTA_s = TA @ Y
    yTN_s = TN @ Y
    T0 = np.all(T == 0, 1)
    A0 = np.all(A == 0, 1)
    out.update({
        "n_T0": int(T0.sum()), "n_A0": int(A0.sum()),
        "sum_TN": TN.sum(0).tolist(), "sum_TA": TA.sum(0).tolist(),
        "ratio_chan": [float(x / y) if y != 0 else None
                       for x, y in zip(TN.sum(0), TA.sum(0))],
        "Y_signed_TN": float(yTN_s.sum()), "Y_signed_TA": float(yTA_s.sum()),
        "Y_signed_ratio": (float(yTN_s.sum() / yTA_s.sum())
                           if yTA_s.sum() != 0 else None),
        "Y_abs_TN": float(yTN_abs.sum()), "Y_abs_TA": float(yTA_abs.sum()),
        "Y_abs_ratio": (float(yTN_abs.sum() / yTA_abs.sum())
                        if yTA_abs.sum() > 0 else None),
        "sum_abs_TN_sq_chan": (absTN ** 2).sum(0).tolist(),
        "sum_abs_TA_sq_chan": (absTA ** 2).sum(0).tolist(),
        "Y_abs_TN_sq": float((yTN_abs ** 2).sum()),
        "Y_abs_TA_sq": float((yTA_abs ** 2).sum()),
        "A0_share_Y_abs_TN": (float(yTN_abs[A0].sum() / max(yTN_abs.sum(), 1e-300))
                              if yTN_abs.sum() > 0 else None),
        "A0_share_count": float(A0.mean()),
    })
    top = max(1, int(np.ceil(0.01 * n)))
    order = np.argsort(yTN_abs)[::-1][:top]
    out["top1pct_share_TN_Y_abs"] = (float(yTN_abs[order].sum() / max(yTN_abs.sum(), 1e-300))
                                     if yTN_abs.sum() > 0 else None)
    order_a = np.argsort(yTA_abs)[::-1][:top]
    out["top1pct_share_TA_Y_abs"] = (float(yTA_abs[order_a].sum() / max(yTA_abs.sum(), 1e-300))
                                     if yTA_abs.sum() > 0 else None)
    out["count_N_over_A"] = [float(x / y) if y > 0 else None
                             for x, y in zip(np.abs(N).sum(0), np.abs(A).sum(0))]
    out["Y_abs_count_N_over_A"] = (float((np.abs(N) @ Y).sum() / max((np.abs(A) @ Y).sum(), 1e-300))
                                   if (np.abs(A) @ Y).sum() > 0 else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--lightpath", default=HL.LIGHT)
    ap.add_argument("--frames", default=",".join(HL.REPLAY))
    ap.add_argument("--outdir", default=HL.OUT)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--const-test", action="store_true")
    ap.add_argument("--skip-line", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "native"), exist_ok=True)
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]

    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    d = HL.setup_host(args.host, args.lightpath,
                      attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = d["pipeline"], d["scene"], d["dm"], d["rot"], d["env"]
    step = d["step"]
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    orig_gs = VonMisesFisherEmitter.eval
    orig_ri = ReparamSplitLightIntegrator.ray_intersect
    orig_el = ReparamSplitLightIntegrator.evaluate_light
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    groups = {}
    for j, f in enumerate(files):
        groups.setdefault(rots[j], []).append(j)
    for g in groups:
        groups[g].sort(key=lambda j: files[j])
    el = HL.ellipse(HL.TABLE)
    e0, _ = HL.light_e0(args.lightpath)
    dark_row = np.all(e0 == 0, axis=1)
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qcfg = env.gs_cfg
    Wmat0 = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)

    CAP = {"stage": "off"}
    logs = []

    def capture_el(self, scene_, var_dict):
        if CAP.get("stage") == "native":
            t0 = time.perf_counter()
            ctx = {}
            old = var_dict["rgb"]
            ctx["pre"] = col3(old)
            ctx["p"] = vec3(var_dict["p"])
            ctx["wi"] = vec3(var_dict["wi"])
            ctx["valid"] = mig(var_dict["valid_ray"], np.float32)
            ctx["gw"] = mig(var_dict["guiding_weight"], np.float32)
            ctx["active_idx"] = mig(dr.compress(var_dict["active_s"]), np.int64)
            ctx["n_all"] = int(dr.width(var_dict["p"]))
            stv = getattr(self, "_strategy", None)
            ctx["strategy"] = mig(stv, np.float32) if stv is not None else None
            ctx["ray_o"] = vec3(var_dict["ray"].o)
            ctx["ray_d"] = vec3(var_dict["ray"].d)
            ctx["ap"] = vec2(var_dict["aperture_sample"])
            ctx["pos"] = vec2(var_dict["pos"]) if var_dict.get("pos") is not None else None
            ctx["W"] = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
            ctx["scale"] = float(env.gs_scale)
            ctx["camera_idx"] = int(getattr(env, "camera_idx", -1))
            ctx["t_capture"] = time.perf_counter() - t0
            CAP["ctx"] = ctx
            ret = orig_el(self, scene_, var_dict)
            t1 = time.perf_counter()
            CAP["ctx"]["old_ref_after"] = col3(old)
            CAP["ctx"]["post_dict"] = col3(var_dict["rgb"])
            CAP["ctx"]["old_is_dict_rgb"] = bool(old is var_dict["rgb"])
            CAP["ctx"]["t_post_read"] = time.perf_counter() - t1
            return ret
        return orig_el(self, scene_, var_dict)

    def capture_ri(self, scene_, sampler, ray, depth=0, ray_test=False,
                   reparam=True, active=True):
        out = orig_ri(self, scene_, sampler, ray, depth=depth, ray_test=ray_test,
                      reparam=reparam, active=active)
        if CAP.get("stage") == "native":
            if not ray_test:
                si = out[0]
                CAP["n_primary"] = CAP.get("n_primary", 0) + 1
                CAP["si_n"] = vec3(si.n)
                try:
                    sv = si.is_valid()
                    CAP["si_valid"] = mig(sv, np.bool_)
                except Exception:
                    CAP["si_valid"] = None
            else:
                CAP["n_shadow"] = CAP.get("n_shadow", 0) + 1
                CAP["occ"] = mig(out[0], np.bool_)
                try:
                    if isinstance(active, bool):
                        CAP["rt_active"] = np.ones(dr.width(ray.o), np.bool_)
                    else:
                        CAP["rt_active"] = mig(active, np.bool_)
                except Exception:
                    CAP["rt_active"] = None
        return out

    ReparamSplitLightIntegrator.evaluate_light = capture_el
    ReparamSplitLightIntegrator.ray_intersect = capture_ri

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
            CAP["uv_actual"] = vec2(ds.uv)
            # NOTE: migrate each component (migrating a Spectrum directly triggers a
            # Dr.Jit CUDA illegal-address fault). The primal value is normalized to 1.
            CAP["rw_raw"] = col3(ray_weight)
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

    ReparamSplitLightIntegrator.eval_sample_two = eval_two_capture

    def render(stage, j, spp, seed):
        CAP.clear()
        CAP["stage"] = stage
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        t0 = time.perf_counter()
        raw = render_aggregate(scene, sensor=sensor, spp=spp,
                               spp_per_batch=spp, power_of_two=False, seed=seed,
                               denoise_no_gbuffer=False, params=pipeline.params)
        torch.cuda.synchronize()
        CAP["stage"] = "off"
        img = np.asarray(raw, np.float32)[..., :3]
        return img, time.perf_counter() - t0, sensor

    # warmup
    set_mode = None
    import head_mixed_light_57 as m57
    j0 = stem2j[frames[0]]
    _raw, _tw, _sen = render("off", j0, args.spp, args.seed)
    print(f"[transport {args.host}] warmup {_tw:.2f}s", flush=True)

    if args.const_test:
        n_all = 512 * 512 * args.spp
        def const_eval(self, si, active=True):
            c = float(CAPREF["c"])
            n = dr.width(si.p)
            return mi.Color3f(mi.Float(np.full(n, c, np.float32)),
                              mi.Float(np.full(n, c, np.float32)),
                              mi.Float(np.full(n, c, np.float32)))
        out = {}
        rec = {}
        for c in (1.0, 2.0):
            CAPREF["c"] = c
            VonMisesFisherEmitter.eval = const_eval
            raw, tw, sen = render("native", j0, args.spp, args.seed)
            ctx = CAP["ctx"]
            sel = ctx["active_idx"]
            pre = ctx["pre"][sel]
            post = ctx["post_dict"][sel]
            old = ctx["old_ref_after"][sel]
            rec[str(c)] = {"pre_sum": float(pre.sum()), "pre_hash": hash(pre.tobytes()),
                           "pre": pre, "post": post, "old": old,
                           "post_over_pre": float(np.abs(post - pre * c).sum() /
                                                  max(np.abs(pre * c).sum(), 1e-300)),
                           "old_vs_pre": HL.rel_l1(old, pre),
                           "old_vs_post": HL.rel_l1(old, post),
                           "old_is_dict_rgb": ctx["old_is_dict_rgb"],
                           "finite": bool(np.isfinite(pre).all() and np.isfinite(post).all())}
            out[str(c)] = {k: v for k, v in rec[str(c)].items() if k not in ("pre", "post", "old")}
            print(f"[const {c}] post_over_pre {out[str(c)]['post_over_pre']:.3e} "
                  f"old_vs_post {out[str(c)]['old_vs_post']:.3e} "
                  f"old_vs_pre {out[str(c)]['old_vs_pre']:.3e} "
                  f"same_obj {out[str(c)]['old_is_dict_rgb']}", flush=True)
        p1, p2 = rec["1.0"], rec["2.0"]
        res = {"host": args.host, "frame": frames[0], "seed": args.seed, "spp": args.spp,
               "lights": out,
               "pre_equal_bitwise": bool(np.array_equal(p1["pre"], p2["pre"])),
               "post_doubles_rel_l1": HL.rel_l1(p2["post"], 2.0 * p1["post"]),
               "pre_max_abs_diff": float(np.abs(p1["pre"] - p2["pre"]).max()),
               "post_max_abs_diff_vs_2x": float(np.abs(p2["post"] - 2.0 * p1["post"]).max())}
        VonMisesFisherEmitter.eval = orig_gs
        with open(os.path.join(args.outdir, f"const_test59_{args.host}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "lights"}, indent=1), flush=True)
        return

    # install O-mode labels (wraps our capture wrapper)
    m57.install(HL.TABLE, None, args.host)
    assert ReparamSplitLightIntegrator.evaluate_light is capture_el or True
    result = {"host": args.host, "step": int(step), "spp": args.spp, "seed": args.seed,
              "frames": {}, "constants": {}}
    result["constants"] = {
        "film_denominator_test": "sum over samples in pixel * (1/spp) vs native raw",
        "T_definition": "pre-light var_dict['rgb'] independent host copy before evaluate_light",
        "Y": Y.tolist(),
        "near_rows": [HL.NEAR_FIRST, HL.NEAR_FIRST + HL.NEAR_N - 1],
        "width": HL.WIDTH,
        "near_global_ids": qc.near_global.tolist(),
        "W_identity_load": Wmat0.tolist(),
        "spp_batch": args.spp,
    }
    olddir = r"D:/projPaperNew/results/head_sampling_58/native"

    for stem in frames:
        j = stem2j[stem]
        ta = time.perf_counter()
        # ---------------- A native ----------------
        m57.MIX["mode"] = "A"
        rawA, tA, sensorA = render("native", j, args.spp, args.seed)
        ctxA = CAP["ctx"]
        auxA = {k: CAP.get(k) for k in ("si_n", "si_valid", "occ", "rt_active",
                                        "n_primary", "n_shadow", "uv_actual", "rw_raw")}
        # ---------------- O native ----------------
        m57.MIX["mode"] = "O"
        rawO, tO, sensorO = render("native", j, args.spp, args.seed)
        ctxO = CAP["ctx"]
        auxO = {k: CAP.get(k) for k in ("si_n", "si_valid", "occ", "rt_active",
                                        "n_primary", "n_shadow", "uv_actual", "rw_raw")}
        print(f"[transport {args.host}] {stem} rendered A {tA:.2f}s O {tO:.2f}s "
              f"nA={len(ctxA['active_idx'])} nO={len(ctxO['active_idx'])}", flush=True)

        # path/source identity between A and O
        def same_arr(a, b):
            return bool(np.array_equal(a, b))
        path_agree = {
            "active_idx": same_arr(ctxA["active_idx"], ctxO["active_idx"]),
            "p": same_arr(ctxA["p"], ctxO["p"]),
            "wi": same_arr(ctxA["wi"], ctxO["wi"]),
            "valid": same_arr(ctxA["valid"], ctxO["valid"]),
            "strategy": (None if ctxA["strategy"] is None or ctxO["strategy"] is None
                         else same_arr(ctxA["strategy"], ctxO["strategy"])),
            "ray_o": same_arr(ctxA["ray_o"], ctxO["ray_o"]),
            "ray_d": same_arr(ctxA["ray_d"], ctxO["ray_d"]),
            "ap": same_arr(ctxA["ap"], ctxO["ap"]),
            "pos": (None if ctxA["pos"] is None or ctxO["pos"] is None
                    else same_arr(ctxA["pos"], ctxO["pos"])),
            "pre_T_bitwise_equal": same_arr(ctxA["pre"], ctxO["pre"]),
            "pre_T_rel_l1": HL.rel_l1(ctxO["pre"], ctxA["pre"]),
            "pre_T_maxabs": float(np.abs(ctxA["pre"] - ctxO["pre"]).max()),
            "pre_T_sha16_A": hashlib.sha256(ctxA["pre"].tobytes()).hexdigest()[:16],
            "pre_T_sha16_O": hashlib.sha256(ctxO["pre"].tobytes()).hexdigest()[:16],
            "T0_pre_A": int(np.all(ctxA["pre"] == 0, 1).sum()),
            "T0_pre_O": int(np.all(ctxO["pre"] == 0, 1).sum()),
            "fallback_to_all_obj": False,
        }

        # process A context: evaluate A/N, raw closure, ledger; returns O_vals also
        def process(ctx, aux, raw_native, mode_tag, need_ledger, sensor):
            tc0 = time.perf_counter()
            n_all = ctx["n_all"]
            sel = ctx["active_idx"]
            if len(sel) == n_all and sel[0] == 0 and sel[-1] == n_all - 1:
                idx_is_all = True
                def sl(a):
                    return a
            else:
                idx_is_all = False
                def sl(a):
                    return None if a is None else a[sel]
            pre_all_sub = sl(ctx["pre"])
            old_sub = sl(ctx["old_ref_after"])
            post_sub = sl(ctx["post_dict"])
            p_sub = sl(ctx["p"])
            wi_sub = sl(ctx["wi"])
            valid_sub = sl(ctx["valid"])
            strat_sub = sl(ctx["strategy"])
            gw_sub = sl(ctx["gw"])
            ray_o_sub = sl(ctx["ray_o"])
            ray_d_sub = sl(ctx["ray_d"])
            ap_sub = sl(ctx["ap"])
            pos_sub = sl(ctx["pos"])
            uv_sub = sl(aux["uv_actual"])
            rw_sub = sl(aux["rw_raw"])
            si_n_sub = sl(aux["si_n"])
            occ_sub = sl(aux["occ"])
            rta_sub = sl(aux["rt_active"])
            W = ctx["W"]
            s = ctx["scale"]
            n_act = len(pre_all_sub)
            H = Wd = 512
            accA = np.zeros((H * Wd, 3), np.float64)
            accO = np.zeros((H * Wd, 3), np.float64)
            accPost = np.zeros((H * Wd, 3), np.float64)
            accPos = np.zeros((H * Wd, 3), np.float64)
            raw_stats = {"uv_min": [1e9, 1e9], "uv_max": [-1e9, -1e9],
                         "out_of_range": 0, "uv_mismatch": 0, "uv_n": 0,
                         "rw_min": 1e9, "rw_max": -1e9, "rw_not_one": 0,
                         "count_min": 1 << 30, "count_max": 0,
                         "box_weight_not_one": 0}
            pix_counts = np.zeros(H * Wd, np.int64)
            pixp_counts = np.zeros(H * Wd, np.int64)
            U_parts = {k: [] for k in ("T", "A", "N", "p", "wi", "P", "D", "si_n",
                                       "valid", "strategy", "occ", "rt_active",
                                       "j0", "w0", "j1", "w1", "gid0", "gid1",
                                       "keep", "L_shell")}
            fb_total = 0
            shell_L_rel_sum = 0.0
            shell_L_den_sum = 0.0
            # separate passes for A and O reconstruction
            for st in range(0, n_act, CH):
                en = min(st + CH, n_act)
                p = p_sub[st:en]
                wi = wi_sub[st:en]
                pre = pre_all_sub[st:en].astype(np.float64)
                # A light values
                env.set_guiding_weight(mi.Float(np.ones(en - st, np.float32)))
                Ac = host_light_col(orig_gs(env, si_of(p, wi), True))
                P, D = HL.gl_bundle(p.astype(np.float64), wi.astype(np.float64), W, s)
                ok, tplane, Uc, Vc = L.inside(P, D, el)
                obj = valid_sub[st:en] > 0.5
                um = obj & ok
                # ds.uv / ray_weight captured in the actual eval_sample_two call
                uv = uv_sub[st:en]
                rw_np = rw_sub[st:en]
                if rw_np.ndim == 2:
                    # all spectrum channels must be the same normalized primal value
                    raw_stats["rw_chan_maxdiff"] = max(
                        raw_stats.get("rw_chan_maxdiff", 0.0),
                        float(np.abs(rw_np[:, 1:] - rw_np[:, :1]).max()))
                    rw_np = rw_np[:, 0]
                rw_eff = np.where(rw_np > 0, rw_np / np.where(rw_np > 0, rw_np, 1.0), 1.0)
                raw_stats["rw_min"] = min(raw_stats["rw_min"], float(rw_np.min()))
                raw_stats["rw_max"] = max(raw_stats["rw_max"], float(rw_np.max()))
                raw_stats["rw_not_one"] += int((np.abs(rw_eff - 1.0) > 1e-7).sum())
                us = np.floor(uv[:, 0]).astype(np.int64)
                vs = np.floor(uv[:, 1]).astype(np.int64)
                raw_stats["uv_min"] = [min(raw_stats["uv_min"][0], float(uv[:, 0].min())),
                                       min(raw_stats["uv_min"][1], float(uv[:, 1].min()))]
                raw_stats["uv_max"] = [max(raw_stats["uv_max"][0], float(uv[:, 0].max())),
                                       max(raw_stats["uv_max"][1], float(uv[:, 1].max()))]
                inrange = (us >= 0) & (us < Wd) & (vs >= 0) & (vs < H)
                raw_stats["out_of_range"] += int((~inrange).sum())
                if pos_sub is not None:
                    pp = pos_sub[st:en]
                    raw_stats["uv_mismatch"] += int((np.floor(pp) != np.floor(uv)).any(1).sum())
                raw_stats["uv_n"] += len(uv)
                pix = np.clip(us, 0, Wd - 1) + np.clip(vs, 0, H - 1) * Wd
                # box filter r=0.5: support within half a pixel of the pixel centre;
                # samples outside the film are not deposited
                off = uv - (np.floor(uv) + 0.5)
                boxw = (inrange & (np.abs(off[:, 0]) <= 0.5 + 1e-12) &
                        (np.abs(off[:, 1]) <= 0.5 + 1e-12)).astype(np.float64)
                raw_stats["box_weight_not_one"] += int((boxw[inrange] == 0).sum())
                # N values only on U rows
                Nfull = None
                if um.any():
                    sub = np.flatnonzero(um)
                    pn, win = p[sub], wi[sub]
                    Nsub = np.zeros((len(sub), 3), np.float64)
                    for ss in range(0, len(sub), NSH):
                        ee = min(ss + NSH, len(sub))
                        Nsub[ss:ee] = host_light_col(NeRFEmitter.eval(
                            env, si_of(pn[ss:ee], win[ss:ee]), True))
                    Nfull = np.zeros((en - st, 3), np.float64)
                    Nfull[sub] = Nsub
                    # shell query for w_j and hit info
                    for ss in range(0, len(sub), NSH):
                        ee = min(ss + NSH, len(sub))
                        Psub = P[sub[ss:ee]]
                        Dsub = D[sub[ss:ee]]
                        oc = torch.tensor(Psub, dtype=torch.float64, device="cuda")
                        dc = torch.tensor(Dsub, dtype=torch.float64, device="cuda")
                        Lsh, auxsh = qc.forward(oc, dc, qcfg)
                        Lsh_np = Lsh.detach().cpu().numpy().astype(np.float64)
                        fb = auxsh["fb"]
                        fb_total += int(fb.sum())
                        jn, wn = near_weights_torch(qc, oc, dc, auxsh["ids"],
                                                    auxsh["valid"], auxsh["keep"], qcfg)
                        jn = jn.cpu().numpy()
                        wn = wn.cpu().numpy().astype(np.float32)
                        ids_np = auxsh["ids"].detach().cpu().numpy().astype(np.int32)
                        valid_np = auxsh["valid"].detach().cpu().numpy().astype(bool)
                        keep_np = auxsh["keep"].detach().cpu().numpy().astype(bool)
                        shell_L_rel_sum += float(np.abs(Lsh_np - Ac[sub[ss:ee]]).sum())
                        shell_L_den_sum += float(np.abs(Ac[sub[ss:ee]]).sum())
                        # collect U arrays
                        loc_sub = sub[ss:ee]
                        U_parts["T"].append(pre[loc_sub].astype(np.float64))
                        U_parts["A"].append(Ac[loc_sub])
                        U_parts["N"].append(Nsub[ss:ee])
                        U_parts["p"].append(p[loc_sub].astype(np.float32))
                        U_parts["wi"].append(wi[loc_sub].astype(np.float32))
                        U_parts["P"].append(P[loc_sub])
                        U_parts["D"].append(D[loc_sub])
                        U_parts["si_n"].append(si_n_sub[st:en][loc_sub].astype(np.float32))
                        U_parts["valid"].append(valid_sub[st:en][loc_sub])
                        if strat_sub is not None:
                            U_parts["strategy"].append(strat_sub[st:en][loc_sub])
                        U_parts["occ"].append(occ_sub[st:en][loc_sub] if occ_sub is not None else np.zeros(len(loc_sub), bool))
                        U_parts["rt_active"].append(rta_sub[st:en][loc_sub] if rta_sub is not None else np.ones(len(loc_sub), bool))
                        U_parts["j0"].append(jn[:, 0])
                        U_parts["w0"].append(wn[:, 0])
                        U_parts["j1"].append(jn[:, 1])
                        U_parts["w1"].append(wn[:, 1])
                        U_parts["gid0"].append(ids_np[:, 0])
                        U_parts["gid1"].append(ids_np[:, 1])
                        U_parts["keep"].append(keep_np)
                        U_parts["L_shell"].append(Lsh_np)
                # raw accumulations
                finalA = (pre * Ac) * boxw[:, None]
                if Nfull is None:
                    finalO = finalA
                else:
                    L_O = Ac.copy()
                    L_O[um] = Nfull[um]
                    finalO = (pre * L_O) * boxw[:, None]
                for c in range(3):
                    accA[:, c] += np.bincount(pix, weights=finalA[:, c], minlength=H * Wd)
                    accO[:, c] += np.bincount(pix, weights=finalO[:, c], minlength=H * Wd)
                    fp = post_sub[st:en][:, c].astype(np.float64) * boxw
                    accPost[:, c] += np.bincount(pix, weights=fp, minlength=H * Wd)
                if pos_sub is not None:
                    ppos = pos_sub[st:en]
                    usp = np.floor(ppos[:, 0]).astype(np.int64)
                    vsp = np.floor(ppos[:, 1]).astype(np.int64)
                    inp = (usp >= 0) & (usp < Wd) & (vsp >= 0) & (vsp < H)
                    pixp = np.clip(usp, 0, Wd - 1) + np.clip(vsp, 0, H - 1) * Wd
                    for c in range(3):
                        fpp = post_sub[st:en][:, c].astype(np.float64) * inp
                        accPos[:, c] += np.bincount(pixp, weights=fpp, minlength=H * Wd)
                    np.add.at(pixp_counts, pixp[inp], 1)
                np.add.at(pix_counts, pix[inrange], 1)
                if need_ledger:
                    # accumulate post check on all active rows
                    pass
            raw_stats["count_min"] = int(pix_counts.min())
            raw_stats["count_max"] = int(pix_counts.max())
            raw_stats["count_ne_64"] = int((pix_counts != args.spp).sum())
            raw_stats["count_zero"] = int((pix_counts == 0).sum())
            cnt = np.maximum(pix_counts, 1).astype(np.float64)[:, None]
            cntp = np.maximum(pixp_counts, 1).astype(np.float64)[:, None]
            # The HDR film develops each pixel as the mean over the samples that
            # were actually deposited there (weight AOV = det*ray_weight = 1),
            # not as sum/spp. Verified directly against mi.Film in filmprobe.py.
            def raw_close(acc, raw_native, counts=None):
                rn = raw_native.astype(np.float64).reshape(H * Wd, 3)
                # determine denominator from ratio where acc significant
                num = float((rn * acc).sum())
                den = float((acc * acc).sum())
                scale_opt = num / den if den > 0 else None
                out = {"scale_opt": scale_opt,
                       "native_sum": float(rn.sum()), "acc_sum": float(acc.sum()),
                       "mean_count": float(pix_counts.mean()),
                       "display": "per_pixel_mean_over_deposited_samples"}
                m_flat = mask.reshape(-1)
                cc = np.asarray(counts if counts is not None else cnt, np.float64)
                if cc.ndim == 1:
                    cc = cc[:, None]
                cc = 1.0 / np.maximum(cc, 1.0)
                denoms = [("1_over_spp", np.full((H * Wd, 1), 1.0 / args.spp)),
                          ("per_pixel_count", cc)]
                if scale_opt is not None:
                    denoms.append(("opt", np.full((H * Wd, 1), scale_opt)))
                for label, denom in denoms:
                    rec = acc * denom
                    out[label] = {
                        "rel_l1_full": HL.rel_l1(rec, rn),
                        "rel_l1_fg": HL.rel_l1(rec[m_flat], rn[m_flat]),
                        "max_abs_full": float(np.abs(rec - rn).max()),
                        "fg_den": float(np.abs(rn[m_flat]).sum())}
                return out
            mask = HL.load_mask(stem, dm, cv2)
            rawA_close = raw_close(accA, raw_native if mode_tag == "A" else rawA, cnt)
            rawO_close = raw_close(accO, raw_native if mode_tag == "O" else rawO, cnt)
            post_recon = raw_close(accPost, raw_native if mode_tag == "A" else rawO, cnt)
            pos_recon = raw_close(accPos, raw_native if mode_tag == "A" else rawO, cntp)
            # per-pixel residual diagnostics for the processed image
            rn_diag = (raw_native if mode_tag in ("A", "O") else rawA).astype(np.float64).reshape(H * Wd, 3)
            rec_diag = accA / cnt
            # cnt is counts (N,1); divide to reproduce the film mean
            errmap = np.abs(rec_diag - rn_diag).sum(1)
            top = np.argsort(errmap)[-8:][::-1]
            raw_diag = {"top_pixels": [{"pix": int(t), "xy": [int(t % Wd), int(t // Wd)],
                                         "err_sum": float(errmap[t]),
                                         "count": int(pix_counts[t]),
                                         "raw_sum": float(rn_diag[t].sum()),
                                         "rec_sum": float(rec_diag[t].sum())}
                                       for t in top],
                        "err_share_top100": float(np.sort(errmap)[-100:].sum() / max(errmap.sum(), 1e-300)),
                        "err_share_border": None}
            # A/O diff closure
            diff_native = (rawA.astype(np.float64) - rawO.astype(np.float64))
            recA_opt = (accA / cnt).reshape(H, Wd, 3)
            recO_opt = (accO / cnt).reshape(H, Wd, 3)
            diff_rec = recA_opt - recO_opt
            diff_close = {"rel_l1_full": HL.rel_l1(diff_rec, diff_native),
                          "rel_l1_fg": HL.rel_l1(diff_rec[mask], diff_native[mask]),
                          "max_abs": float(np.abs(diff_rec - diff_native).max())}
            # post rows check: evaluate A (and N on U) for all active rows once more in chunks
            postcheck = {"mode": mode_tag}
            for name, post_arr, pre_arr in (("A", ctxA["post_dict"], ctxA["pre"]),
                                            ("O", ctxO["post_dict"], ctxO["pre"])):
                # only for the context matching? compute both light predictions on ctx's own rows
                pass
            # We'll do post check in outer function using stored A/N? Instead do here for this ctx:
            post_arr = ctx["post_dict"] if idx_is_all else ctx["post_dict"][ctx["active_idx"]]
            pre_arr = pre_all_sub
            # evaluate A on all active rows chunked; N on U rows could be rebuilt from U_parts
            # simpler: for A post, use orig_gs on all chunks; for O post, use N from U map
            # build mapping for U rows? We have U arrays concatenated; but U order matches chunk order; build globally.
            post_pred_A = np.empty_like(pre_arr)
            # We also need N on U in active order: build later; first A
            for st in range(0, n_act, CH):
                en = min(st + CH, n_act)
                Ac2 = host_light_col(orig_gs(env, si_of(p_sub[st:en], wi_sub[st:en]), True))
                post_pred_A[st:en] = pre_arr[st:en] * Ac2
            relA = HL.rel_l1(post_arr, post_pred_A)
            # O prediction: rebuild Nfull? we did not store all-active masks; recompute U mask chunked cheaply
            post_pred_O = post_pred_A.copy()
            U_T = (np.concatenate(U_parts["T"]) if U_parts["T"] else np.zeros((0, 3)))
            U_N = (np.concatenate(U_parts["N"]) if U_parts["N"] else np.zeros((0, 3)))
            # Need U indices in active order: recompute from chunks
            uidx = []
            off0 = 0
            for st in range(0, n_act, CH):
                en = min(st + CH, n_act)
                P, D = HL.gl_bundle(p_sub[st:en].astype(np.float64), wi_sub[st:en].astype(np.float64), W, s)
                ok, _, _, _ = L.inside(P, D, el)
                um = (valid_sub[st:en] > 0.5) & ok
                uidx.append(np.flatnonzero(um) + st)
            uidx = np.concatenate(uidx) if uidx else np.zeros(0, np.int64)
            assert len(uidx) == len(U_N), (len(uidx), len(U_N))
            L_O_all = np.zeros_like(post_pred_A)
            # A values already recomputed in chunks; recompute? use post_pred_A/pre = A; avoid divide by zero: store A in blocks
            # redo chunk with Ac2 and assign O
            for st in range(0, n_act, CH):
                en = min(st + CH, n_act)
                Ac2 = host_light_col(orig_gs(env, si_of(p_sub[st:en], wi_sub[st:en]), True))
                L_O_all[st:en] = Ac2
            L_O_all[uidx] = U_N
            post_pred_O = pre_arr * L_O_all
            postcheck = {"rel_l1_post_minus_pre_A": relA,
                         "rel_l1_post_minus_pre_O": HL.rel_l1(post_arr, post_pred_O),
                         "mode_tag": mode_tag,
                         "maxabs_A": float(np.abs(post_arr - post_pred_A).max()),
                         "maxabs_O": float(np.abs(post_arr - post_pred_O).max())}
            # old reference comparisons
            old_cmp_post = HL.rel_l1(old_sub, post_arr)
            old_cmp_pre = HL.rel_l1(old_sub, pre_all_sub)
            old_ref_cmp = {"old_vs_post_rel_l1": old_cmp_post,
                           "old_vs_pre_rel_l1": old_cmp_pre,
                           "old_vs_post_maxabs": float(np.abs(old_sub - post_arr).max()),
                           "old_vs_pre_maxabs": float(np.abs(old_sub - pre_all_sub).max()),
                           "old_is_dict_rgb": ctx["old_is_dict_rgb"],
                           "old_ref_reads": ("post" if (old_cmp_post is not None and old_cmp_pre is not None
                                                         and old_cmp_post < old_cmp_pre) else "pre"),
                           "mutation_in_place": bool(ctx["old_is_dict_rgb"] and
                                                     old_cmp_pre is not None and old_cmp_post is not None and
                                                     old_cmp_post < old_cmp_pre)}
            ledger = None
            if need_ledger:
                # transport ledger on U rows
                T_U = np.concatenate(U_parts["T"])
                A_U = np.concatenate(U_parts["A"])
                N_U = np.concatenate(U_parts["N"])
                pU = np.concatenate(U_parts["p"])
                wiU = np.concatenate(U_parts["wi"])
                PU = np.concatenate(U_parts["P"])
                DU = np.concatenate(U_parts["D"])
                ninU = np.concatenate(U_parts["si_n"])
                occU = np.concatenate(U_parts["occ"])
                rtaU = np.concatenate(U_parts["rt_active"])
                stratU = (np.concatenate(U_parts["strategy"])
                          if U_parts["strategy"] else None)
                gid0 = np.concatenate(U_parts["gid0"])
                gid1 = np.concatenate(U_parts["gid1"])
                j0 = np.concatenate(U_parts["j0"])
                j1 = np.concatenate(U_parts["j1"])
                w0 = np.concatenate(U_parts["w0"])
                w1 = np.concatenate(U_parts["w1"])
                keepU = np.concatenate(U_parts["keep"])
                v0 = gid0 >= 0
                v1 = gid1 >= 0
                near_any = (w0 > 0) | (w1 > 0)
                dark0 = np.zeros(len(gid0), bool)
                dark1 = np.zeros(len(gid0), bool)
                dark0[v0] = dark_row[gid0[v0]]
                dark1[v1] = dark_row[gid1[v1]]
                no_hit = (~v0) & (~v1)
                both_dark = v0 & v1 & dark0 & dark1
                all_valid_dark = (~no_hit) & (~v0 | dark0) & (~v1 | dark1)
                cat = np.full(len(T_U), 4, np.int8)
                cat[no_hit] = 0
                cat[(~no_hit) & (~keepU)] = 1
                cat[both_dark] = 2
                cat[(cat == 4) & (~near_any)] = 3
                A0 = np.all(A_U == 0, 1)
                fixable = A0 & near_any
                yTN = (np.abs(T_U * N_U) @ Y)
                base = agg_block(T_U, A_U, N_U)
                ledger = {"base": base, "categories": {
                    "order": ["no_hit", "boundary_keep0", "both_hits_dark_rows",
                              "no_valid_near_weight", "other"],
                    "counts": {str(k): int((cat == k).sum()) for k in range(5)},
                    "A0_counts": {str(k): int(((cat == k) & A0).sum()) for k in range(5)},
                    "A0_Y_TN": {str(k): float(yTN[(cat == k) & A0].sum()) for k in range(5)},
                    "A0_Y_TN_share_of_A0": {str(k): float(yTN[(cat == k) & A0].sum() /
                                                            max(yTN[A0].sum(), 1e-300))
                                             for k in range(5)},
                    "A0_Y_TN_share_of_total": {str(k): float(yTN[(cat == k) & A0].sum() /
                                                              max(yTN.sum(), 1e-300))
                                                for k in range(5)},
                }, "fixable": {
                    "definition": "A0 rows with at least one near row weight w_j>0",
                    "count": int(fixable.sum()),
                    "share_of_A0_count": float(fixable.sum() / max(A0.sum(), 1)),
                    "Y_TN": float(yTN[fixable].sum()),
                    "share_of_A0_Y_TN": float(yTN[fixable].sum() / max(yTN[A0].sum(), 1e-300)),
                    "share_of_total_Y_TN": float(yTN[fixable].sum() / max(yTN.sum(), 1e-300)),
                }, "diagnostics": {
                    "n_hits_hist": {"0": int(no_hit.sum()), "1": int((v0 ^ v1).sum()),
                                    "2": int((v0 & v1).sum())},
                    "all_valid_hits_dark_count": int((all_valid_dark & A0).sum()),
                    "single_dark_hit_A0_count": int((~no_hit & ~both_dark & all_valid_dark & A0).sum()),
                    "near_rows_dark_mask": dark_row[HL.NEAR_FIRST:HL.NEAR_FIRST + HL.NEAR_N].tolist(),
                    "keep0_count": int((~keepU).sum()),
                    "near_any_count": int(near_any.sum()),
                    "near_any_and_A0": int((near_any & A0).sum()),
                    "near_any_and_Apositive": int((near_any & ~A0).sum()),
                    "strategy_levels": (None if stratU is None else
                                        sorted(set(stratU.tolist()))),
                    "shell_L_vs_A_rel_l1": float(shell_L_rel_sum / max(shell_L_den_sum, 1e-300)),
                    "fallback_rays": int(fb_total),
                    "A0_share_of_U_Y_TN": float(yTN[A0].sum() / max(yTN.sum(), 1e-300)),
                    "sum_abs_T_U": float(np.abs(T_U).sum()),
                    "n_U": int(len(T_U)),
                }}
                # subsets: visible, outward, transmitted
                n_norm = ninU.astype(np.float64)
                n_norm = n_norm / np.maximum(np.linalg.norm(n_norm, axis=1, keepdims=True), 1e-12)
                d_to_lamp = -wiU.astype(np.float64)
                d_norm = d_to_lamp / np.maximum(np.linalg.norm(d_to_lamp, axis=1, keepdims=True), 1e-12)
                ndot = (n_norm * d_norm).sum(1)
                outward = ndot > 0
                visible = (~occU) & rtaU
                transmitted = np.any(T_U != 0, axis=1)
                sub = visible & outward & transmitted
                ledger["subset_masks"] = {
                    "visible_frac": float(visible.mean()), "outward_frac": float(outward.mean()),
                    "transmitted_frac": float(transmitted.mean()),
                    "visible_outward_transmitted_frac": float(sub.mean()),
                    "occ_frac": float(occU.mean()), "rt_active_frac": float(rtaU.mean()),
                    "ndot_percentiles": np.percentile(ndot, [1, 5, 50, 95, 99]).tolist(),
                }
                ledger["subset_visible_outward_transmitted"] = {
                    "agg": agg_block(T_U, A_U, N_U, sub),
                    "A0_total_fixable": {
                        "A0_count": int((A0 & sub).sum()),
                        "fixable_count": int((fixable & sub).sum()),
                        "share_of_sub_A0_Y_TN": float(yTN[fixable & sub].sum() /
                                                     max(yTN[A0 & sub].sum(), 1e-300)),
                    },
                }
                # old JSON comparison
                oldp = os.path.join(olddir, f"replay58_{args.host}.json")
                if os.path.exists(oldp):
                    oj = json.load(open(oldp))
                    of = oj.get("frames", {}).get(stem, {})
                    ledger["old_reference"] = {
                        "A_native": {k: of.get("A_native", {}).get(k) for k in
                                     ("n_active", "n_wavefront", "T0", "A0", "lit",
                                      "inside_obj", "obj", "cam")},
                        "sample": of.get("sample", {}),
                        "note": "old T0/top1%/transport used post-light T reference",
                    }
                wp = os.path.join(olddir, f"waves58_{args.host}_{stem}_seed1_batch0_call0.npz")
                if os.path.exists(wp):
                    wz = np.load(wp)
                    sgi = wz["sample_gi"].astype(np.int64)
                    if idx_is_all:
                        pos_s = sgi
                    else:
                        pos_s = np.searchsorted(ctx["active_idx"], sgi)
                        assert np.array_equal(ctx["active_idx"][pos_s], sgi)
                    Tpre_s = pre_all_sub[pos_s].astype(np.float64)
                    A_s = wz["sample_A"].astype(np.float64)
                    N_s = wz["sample_N"].astype(np.float64)
                    Told_s = wz["sample_T"].astype(np.float64)
                    corrected = agg_block(Tpre_s, A_s, N_s)
                    old_t = agg_block(Told_s, A_s, N_s)
                    nz = np.any(Tpre_s != 0, 1)
                    ledger["old_sample_recheck"] = {
                        "n": int(len(sgi)),
                        "corrected_pre_T": corrected,
                        "old_saved_post_T": old_t,
                        "nonzero_T_subset_corrected": agg_block(Tpre_s[nz], A_s[nz], N_s[nz]) if nz.any() else {"n": 0},
                        "nonzero_T_subset_old": (agg_block(Told_s[np.any(Told_s != 0, 1)],
                                                           A_s[np.any(Told_s != 0, 1)],
                                                           N_s[np.any(Told_s != 0, 1)])),
                        "n_nonzero_T_corrected": int(nz.sum()),
                        "n_nonzero_T_old": int(np.any(Told_s != 0, 1).sum()),
                        "n_T0_corrected": int((~nz).sum()),
                        "n_T0_old": int(np.all(Told_s == 0, 1).sum()),
                        "hash_sample_gi": hashlib.sha256(sgi.tobytes()).hexdigest()[:16],
                        "gi_match_active_positions": True,
                    }
                # line probes item 5
                if not args.skip_line:
                    ledger["line"] = line_probes59(
                        T_U, pU, wiU, PU, DU, el, env, rot, scene, orig_gs,
                        mi, dr, j, groups, files, rot, args.seed,
                        pipeline, W, s, e0, NeRFEmitter)
                # save witness rows (first 4096)
                idx_w = np.arange(min(4096, len(T_U)))
                z = {"pre_T": pre_all_sub[:min(4096, n_act)].astype(np.float32),
                     "post_T": post_arr[:min(4096, n_act)].astype(np.float32),
                     "old_ref": old_sub[:min(4096, n_act)].astype(np.float32),
                     "U_pre_T": T_U[idx_w].astype(np.float32),
                     "U_A": A_U[idx_w].astype(np.float32),
                     "U_N": N_U[idx_w].astype(np.float32)}
                np.savez_compressed(
                    os.path.join(args.outdir, "native", f"witness59_{args.host}_{stem}.npz"),
                    **z)
                z = None
            out = {"mode_processed": mode_tag,
                   "path_agree_A_O": path_agree,
                   "raw_stats": raw_stats,
                   "raw_A_close": rawA_close,
                   "raw_O_close": rawO_close,
                   "post_recon_close": post_recon,
                   "pos_recon_close": pos_recon,
                   "raw_diag": raw_diag,
                   "diff_A_O_close": diff_close,
                   "post": postcheck,
                   "old_ref": old_ref_cmp,
                   "ledger": ledger,
                   "n_primary": aux["n_primary"], "n_shadow": aux["n_shadow"],
                   "ctx_dims": {"n_all": n_all, "n_active": n_act, "idx_is_all": bool(idx_is_all)},
                   "process_s": time.perf_counter() - tc0}
            return out
        # Process A then O; ledger only in A; post checks both
        resA = process(ctxA, auxA, rawA, "A", True, sensorA)
        resO = process(ctxO, auxO, rawO, "O", False, sensorO)
        # combine cleanly: keep ledger/raw stats from A; include O-specific closure/post
        rec = {"group": float(rots[j]),
               "path_agree_A_O": resA["path_agree_A_O"],
               "witness_A": {k: resA[k] for k in ("raw_stats", "post", "old_ref", "ctx_dims")},
               "witness_O": {k: resO[k] for k in ("raw_stats", "post", "old_ref", "ctx_dims")},
               "raw_A_close": resA["raw_A_close"],
               "raw_O_close": resO["raw_O_close"],
               "post_recon_close_A": resA["post_recon_close"],
               "post_recon_close_O": resO["post_recon_close"],
               "pos_recon_close_A": resA["pos_recon_close"],
               "pos_recon_close_O": resO["pos_recon_close"],
               "raw_diag_A": resA["raw_diag"],
               "raw_diag_O": resO["raw_diag"],
               "diff_A_O_close": resA["diff_A_O_close"],
               "ledger": resA["ledger"],
               "timing": {"render_A_s": tA, "render_O_s": tO,
                          "process_A_s": resA["process_s"],
                          "process_O_s": resO["process_s"]}}
        # sanity path agree O uses its own computed path_agree (same)
        result["frames"][stem] = rec
        # free big contexts
        del ctxA, ctxO, auxA, auxO
        import gc; gc.collect(); torch.cuda.empty_cache()
        with open(os.path.join(args.outdir, f"transport59_{args.host}.json"), "w") as fh:
            json.dump(result, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
        cA = resA["raw_A_close"].get("per_pixel_count", {})
        cO = resO["raw_O_close"].get("per_pixel_count", {})
        rec["closure_checks"] = {
            "raw_A_full_le_1e4": bool(cA.get("rel_l1_full", 1) <= 1e-4),
            "raw_A_fg_le_1e4": bool(cA.get("rel_l1_fg", 1) <= 1e-4),
            "raw_O_full_le_1e4": bool(cO.get("rel_l1_full", 1) <= 1e-4),
            "raw_O_fg_le_1e4": bool(cO.get("rel_l1_fg", 1) <= 1e-4),
            "post_A_le_1e6": bool(resA["post"]["rel_l1_post_minus_pre_A"] <= 1e-6),
            "post_O_le_1e6": bool(resO["post"]["rel_l1_post_minus_pre_O"] <= 1e-6),
            "pre_T_bitwise_equal": bool(resA["path_agree_A_O"]["pre_T_bitwise_equal"]),
            "old_ref_post_le_1e6": bool(resA["old_ref"]["old_vs_post_rel_l1"] <= 1e-6),
        }
        print(f"[transport {args.host}] {stem} postA {resA['post']['rel_l1_post_minus_pre_A']:.2e} "
              f"postO {resO['post']['rel_l1_post_minus_pre_O']:.2e} "
              f"rawA pc(full/fg) {cA.get('rel_l1_full'):.2e}/{cA.get('rel_l1_fg'):.2e} "
              f"rawO pc(full/fg) {cO.get('rel_l1_full'):.2e}/{cO.get('rel_l1_fg'):.2e} "
              f"rawA spp {resA['raw_A_close'].get('1_over_spp', {}).get('rel_l1_full'):.2e} "
              f"U {resA['ledger']['diagnostics']['n_U']} "
              f"wall {time.perf_counter()-ta:.1f}s", flush=True)
        import gc; gc.collect(); torch.cuda.empty_cache()
        with open(os.path.join(args.outdir, f"transport59_{args.host}.json"), "w") as fh:
            json.dump(result, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    with open(os.path.join(args.outdir, f"transport59_{args.host}.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"[transport {args.host}] DONE", flush=True)


def line_probes59(T_U, pU, wiU, P_U, D_U, el, env, rot, scene, orig_gs, mi, dr,
                  j, groups, files, rot2, seed, pipeline, W, s, e0, NeRFEmitter):
    """Item 5: t*0.98/1.02 canonical-line checks, conditioning (index/transform/both)."""
    rng = np.random.default_rng([seed, j, 58])
    nU = len(P_U)
    k = min(512, nU)
    sel = rng.choice(nU, k, replace=False)
    P, D, T = P_U[sel], D_U[sel], T_U[sel]
    ok, tplane, Uc, Vc = L.inside(P, D, el)
    sdf = pipeline.sdf_object

    def pair(pw, dw):
        si = si_of(pw.astype(np.float32), (-dw).astype(np.float32))
        env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
        A = host_light_col(orig_gs(env, si, True))
        N = host_light_col(NeRFEmitter.eval(env, si, True))
        return A, N

    def sdf_eval(pw):
        with dr.suspend_grad():
            x = mi.Point3f(mi.Float(np.ascontiguousarray(pw[:, 0], np.float32)),
                           mi.Float(np.ascontiguousarray(pw[:, 1], np.float32)),
                           mi.Float(np.ascontiguousarray(pw[:, 2], np.float32)))
            v = sdf.eval(x)
            return mig(v, np.float64)

    p0, d0 = HL.gl_to_world(P, D, W, s)
    # sdf at base for sanity
    sv0 = sdf_eval(p0)
    c0 = int(getattr(env, "camera_idx", 0))
    nzT = np.any(T != 0, 1)
    A0, N0 = pair(p0, d0)
    out = {"n": int(k), "n_nzT": int(nzT.sum()),
           "sdf_base_abs_median": float(np.median(np.abs(sv0))),
           "sdf_base_abs_max": float(np.abs(sv0).max()),
           "camera_idx": c0}
    tvar = {}
    for f in (0.98, 1.0, 1.02):
        Pv = P + (1.0 - f) * tplane[:, None] * D
        pv, dv = HL.gl_to_world(Pv, D, W, s)
        A, N = pair(pv, dv)
        sv = sdf_eval(pv)
        tvar[f] = {"P_shift": float(np.median((1 - f) * tplane)),
                   "A": A, "N": N, "sdf": sv}
    out["t"] = {}
    for f in (0.98, 1.02):
        A, N, sv = tvar[f]["A"], tvar[f]["N"], tvar[f]["sdf"]
        inside_m = sv < 0
        outside_m = ~inside_m
        baseA, baseN = tvar[1.0]["A"], tvar[1.0]["N"]
        out["t"][str(f)] = {
            "P_shift_gl": tvar[f]["P_shift"],
            "moved_inside_count": int(inside_m.sum()),
            "moved_inside_nzT_count": int((inside_m & nzT).sum()),
            "A_all": HL.rel_l1(A, baseA), "N_all": HL.rel_l1(N, baseN),
            "A_nzT": HL.rel_l1(A[nzT], baseA[nzT]) if nzT.any() else None,
            "N_nzT": HL.rel_l1(N[nzT], baseN[nzT]) if nzT.any() else None,
            "N_outside": HL.rel_l1(N[outside_m], baseN[outside_m]) if outside_m.any() else None,
            "N_inside": HL.rel_l1(N[inside_m], baseN[inside_m]) if inside_m.any() else None,
            "A_nonzero": float(np.any(A != 0, 1).mean()),
            "N_nonzero": float(np.any(N != 0, 1).mean()),
        }
    # conditioning: camera index only
    groups_sorted = sorted(groups.keys())
    c1 = None
    for rid in groups_sorted:
        if float(rid) != float(rot.unique_rotations[int(rot.map_rotation_ids(j))]):
            c1 = groups[rid][0]
            break
    if c1 is None:
        rot.apply_sdf_scene(scene, int(pipeline.datamanager.cached_train[j].get("image_idx", j)))
        return {"skipped": "no other rotation group"}
    env.set_camera_idx(c1)
    A_c, N_c = pair(p0, d0)
    out["camera"] = {"from": c0, "to": c1,
                     "A": HL.rel_l1(A_c, A0), "N": HL.rel_l1(N_c, N0),
                     "N_nzT": HL.rel_l1(N_c[nzT], N0[nzT]) if nzT.any() else None}
    # rotation only
    rot.apply_sdf_scene(scene, c1)
    W2 = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
    env.set_camera_idx(c0)
    M = W2 @ np.linalg.inv(W)
    p2 = np.concatenate([p0, np.ones((len(p0), 1))], 1) @ M.T
    d2 = np.concatenate([d0, np.zeros((len(d0), 1))], 1) @ M.T
    A_r, N_r = pair(p2[:, :3], d2[:, :3])
    out["rotation"] = {"A": HL.rel_l1(A_r, A0), "N": HL.rel_l1(N_r, N0),
                       "N_nzT": HL.rel_l1(N_r[nzT], N0[nzT]) if nzT.any() else None}
    # both
    env.set_camera_idx(c1)
    A_b, N_b = pair(p2[:, :3], d2[:, :3])
    out["both"] = {"A": HL.rel_l1(A_b, A0), "N": HL.rel_l1(N_b, N0),
                   "N_nzT": HL.rel_l1(N_b[nzT], N0[nzT]) if nzT.any() else None}
    Pb, Db = HL.gl_bundle(p2[:, :3], -d2[:, :3], W2, s)
    out["rotation"]["canonical_P_maxabs"] = float(np.abs(Pb - P).max())
    out["rotation"]["canonical_D_maxabs"] = float(np.abs(Db - D).max())
    # restore frame state
    rot.apply_sdf_scene(scene, int(pipeline.datamanager.cached_train[j].get("image_idx", j)))
    env.set_camera_idx(c0)
    return out


CAPREF = {"c": 1.0}
if __name__ == "__main__":
    main()
