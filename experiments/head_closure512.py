"""§5.12 response closure on training validation frames (host gs).

Frames 0002/0052/0102/0152, seeds 2001 and 3001.  Predicted raw image change
is streamed from the actual J query (T_pre, o,d, post-fallback ids/valid and
shell weights) and compared against direct native renders under three fixed
shell perturbations:
  * shell_zero   e_shell = 0
  * shell_scale08 e_shell = 0.8 * e0
  * shell_rand51203 e_shell = e0 + nonnegative per-row RGB perturbation,
    rng = np.random.default_rng(51203), delta = rng.random((NS,3)) *
    3 * median_positive(e0 per channel)
Also checks zero perturbation, switch back to J, and path consistency.
"""
import argparse, gc, hashlib, json, os, sys, time
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT, ROOT + "/Head_5_12", ROOT + "/experiments",
           ROOT + "/Head_5_9/Head_5_9", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import head_build512 as B512
from head_build512 import (NS, N, NB, SPP_BATCH, HW, need, dump, mig, mig2,
                           read_exr_gt, read_mask, sha_arr)
import response512 as R512

FRAMES = ["0002", "0052", "0102", "0152"]
SEEDS = [2001, 3001]
OUT = ROOT + "/results/head_shared_512"


def make_variants(e0):
    med = np.array([np.median(e0[e0[:, c] > 0, c]) if (e0[:, c] > 0).any() else 0.0
                    for c in range(3)], np.float64)
    mag = np.maximum(3.0 * med, 1e-4)
    rng = np.random.default_rng(51203)
    u = rng.random((NS, 3))
    d_rand = u * mag[None, :]
    d = {
        "zero": np.zeros_like(e0),
        "shell_zero": -e0,
        "shell_scale08": -0.2 * e0,
        "shell_rand51203": d_rand,
    }
    e_new = {k: np.maximum(0.0, e0 + v) for k, v in d.items()}
    # embed (N,3) with near rows zero for delta tables
    dt = {}
    for k, v in d.items():
        full = np.zeros((N, 3), np.float64)
        full[:NS] = v
        dt[k] = full
    return d, e_new, dt, {"median_positive": med.tolist(), "mag": mag.tolist(),
                          "rng": 51203, "delta_formula": "u*max(3*median_positive,1e-4)"}


def set_shell_e(qc, e_shell):
    """Switch qc.e_s and qc.bf.e shell rows natively (near unchanged)."""
    dev = qc.e_s.device
    t = torch.as_tensor(np.ascontiguousarray(e_shell), dtype=qc.e_s.dtype, device=dev)
    qc.e_s.copy_(t)
    bfe = qc.bf.e
    bfe[:NS] = torch.as_tensor(np.ascontiguousarray(e_shell), dtype=bfe.dtype, device=bfe.device)
    return qc.e_s.detach().clone(), bfe.detach().clone()


def render_j_closure(scene, sensor, pipeline, cap, frame, seed, delta_tensors):
    raw_sum = np.zeros((512, 512, 3), np.float64)
    deltas = {k: np.zeros((512, 512, 3), np.float64) for k in delta_tensors}
    co = np.zeros(HW, np.int64)
    cc = np.zeros(HW, np.int64)
    cks = {}
    counts0 = None
    uv_eq = True
    for b in range(NB):
        cap.start_batch(frame, seed, b, selected_pix=None)
        with torch.no_grad():
            import mitsuba as mi
            raw = mi.render(scene, sensor=sensor, params=pipeline.params,
                            spp=SPP_BATCH, spp_grad=SPP_BATCH,
                            seed=seed + b, seed_grad=seed + NB + b)
        torch.cuda.synchronize()
        out = cap.finish_batch()
        raw_np = np.asarray(raw, np.float64)[..., :3]
        raw_sum += raw_np
        counts0 = out["counts"] if counts0 is None else counts0
        uv_eq = uv_eq and bool(out["uv_equal"])
        for k, v in out["delta"].items():
            deltas[k] += v.reshape(512, 512, 3)
        for k, v in out["aux_cks"].items():
            if isinstance(v, int):
                cks[k] = cks.get(k, 0) + v
            else:
                cks[k] = cks.get(k, 0.0) + v
        if "cnt_obj_batch" in out:
            co += out["cnt_obj_batch"]
            cc += out["cnt_cam_batch"]
    return raw_sum / NB, {k: v for k, v in deltas.items()}, co, cc, cks, counts0, uv_eq


def render_hash(scene, sensor, pipeline, cap, frame, seed):
    raw_sum = np.zeros((512, 512, 3), np.float64)
    cks = {}
    counts0 = None
    uv_eq = True
    for b in range(NB):
        cap.start_batch(frame, seed, b)
        with torch.no_grad():
            import mitsuba as mi
            raw = mi.render(scene, sensor=sensor, params=pipeline.params,
                            spp=SPP_BATCH, spp_grad=SPP_BATCH,
                            seed=seed + b, seed_grad=seed + NB + b)
        torch.cuda.synchronize()
        out = cap.finish_batch()
        raw_np = np.asarray(raw, np.float64)[..., :3]
        raw_sum += raw_np
        counts0 = out["counts"] if counts0 is None else counts0
        uv_eq = uv_eq and bool(out["uv_equal"])
        for k, v in out["aux_cks"].items():
            if isinstance(v, int):
                cks[k] = cks.get(k, 0) + v
            else:
                cks[k] = cks.get(k, 0.0) + v
    return raw_sum / NB, cks, counts0, uv_eq


def err_metrics(pred, native, base, mask):
    d = pred - native
    p = np.abs(d[mask])
    denom = float(np.abs(native[mask]).sum())
    base_l1 = float(np.abs(base[mask]).sum())
    abs_sum = float(p.sum())
    return {
        "n_pixels": int(mask.sum()),
        "abs_sum": abs_sum,
        "denom_l1": denom,
        "base_l1": base_l1,
        "rel_l1": (abs_sum / denom) if denom > 0 else None,
        "small_denom": bool(denom < 1e-6 * base_l1),
        "rel_to_base_l1": (abs_sum / base_l1) if base_l1 > 0 else None,
        "p99_abs": float(np.percentile(p, 99)) if len(p) else 0.0,
        "max_abs": float(p.max()) if len(p) else 0.0,
        "mean_signed": float(d[mask].mean()) if mask.any() else 0.0,
    }


def diff_metrics(pred_delta, native_delta, mask):
    e = pred_delta - native_delta
    pe = np.abs(e[mask])
    den = float(np.abs(native_delta[mask]).sum())
    return {
        "n_pixels": int(mask.sum()),
        "abs_sum": float(pe.sum()),
        "delta_l1": den,
        "rel_l1_diff": (float(pe.sum()) / den) if den > 0 else None,
        "tiny_delta": bool(den < 1e-8),
        "max_abs": float(pe.max()) if len(pe) else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=",".join(FRAMES))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--out", default=OUT + "/closure512.json")
    args = ap.parse_args()
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for f in frames:
        need(f in ["0002", "0052", "0102", "0152"], "closure frame")
    d, HL, qc, e0, info, layout = B512.setup_gs()
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    import mitsuba as mi
    import drjit as dr
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    sensor_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]
    qcfg = env.gs_cfg
    deltas, e_new, dt_np, var_meta = make_variants(e0)
    # cuda delta tensors
    dt_cuda = {k: torch.as_tensor(v, dtype=torch.float64, device="cuda")
               for k, v in dt_np.items()}
    cap = B512.Capture(env, qc, pipeline, scene, qcfg, mode="closure",
                       delta_variants=dt_cuda, capture_valid=True)
    out = {"frames": frames, "seeds": seeds, "host": "gs", "step": int(d["step"]),
           "light_sha256": HL.LIGHT_SHA, "j_key": B512.JKEY, "layout": layout,
           "variants": var_meta, "records": {}, "checks": {}}
    orig_e_s = qc.e_s.detach().clone()
    orig_bfe = qc.bf.e.detach().clone()
    all_pass = True
    masks_report = ["full", "fg", "layer0", "layer1", "layer2", "layer3",
                    "bright_gt20", "dark_le20", "pure_obj_all", "mixed_all",
                    "pure_obj_fg", "mixed_fg", "mixed_bg"]
    gate_variants = ["shell_zero", "shell_scale08", "shell_rand51203"]
    try:
        for frame in frames:
            j = stem2j[frame]
            idx_img = int(dm.cached_train[j].get("image_idx", j))
            fg = read_mask(HL, frame)
            gt = read_exr_gt(HL, frame)
            lum = gt @ HL.Y
            pix, grp = R512.pick(frame, fg)
            layer_masks = []
            for gl in range(4):
                m = np.zeros(512 * 512, bool)
                m[pix[grp == gl]] = True
                layer_masks.append(m.reshape(512, 512))
            for seed in seeds:
                t0 = time.perf_counter()
                sensor = sensor_gen(j)
                rot.apply_sdf_scene(scene, idx_img)
                rot.apply_mi_sensor(sensor, idx_img)
                # ---- J closure capture ----
                cap.mode = "closure"
                cap.delta_variants = dt_cuda
                cap.capture_valid = True
                raw_J, pred_d, co, cc, cks_J, counts0, uv_eq = render_j_closure(
                    scene, sensor, pipeline, cap, frame, seed, dt_cuda)
                # zero perturbation must give identically zero predicted delta
                zero_max = float(np.abs(pred_d["zero"]).max())
                # masks from accumulated obj/cam sample counts
                mixed = (co > 0) & (cc > 0)
                pure_obj = (co > 0) & (cc == 0)
                masks = {
                    "full": np.ones((512, 512), bool),
                    "fg": fg,
                    "layer0": layer_masks[0], "layer1": layer_masks[1],
                    "layer2": layer_masks[2], "layer3": layer_masks[3],
                    "bright_gt20": lum > 20.0, "dark_le20": lum <= 20.0,
                    "pure_obj_all": pure_obj.reshape(512, 512),
                    "mixed_all": mixed.reshape(512, 512),
                    "pure_obj_fg": (pure_obj.reshape(512, 512) & fg),
                    "mixed_fg": (mixed.reshape(512, 512) & fg),
                    "mixed_bg": (mixed.reshape(512, 512) & ~fg),
                }
                # ---- native variants ----
                cap.mode = "hash"
                cap.delta_variants = {}
                cap.capture_valid = False
                native = {}
                path = {}
                for name in gate_variants:
                    set_shell_e(qc, e_new[name][:NS])
                    rn, cks_v, cnt_v, uveq = render_hash(scene, sensor, pipeline,
                                                         cap, frame, seed)
                    native[name] = rn
                    path[name] = {"cks": cks_v, "uv_equal": bool(uveq)}
                    # restore
                    qc.e_s.copy_(orig_e_s)
                    qc.bf.e.copy_(orig_bfe)
                # switch back to J
                rn_J2, cks_J2, cnt_J2, uveq_J2 = render_hash(
                    scene, sensor, pipeline, cap, frame, seed)
                switch_back = {
                    "rel_l1": float(np.abs(rn_J2 - raw_J).sum() /
                                    max(np.abs(raw_J).sum(), 1e-300)),
                    "max_abs": float(np.abs(rn_J2 - raw_J).max()),
                    "counts_equal": bool(np.array_equal(cnt_J2, counts0)),
                    "uv_equal": bool(uveq_J2),
                }
                pth_ok = {}
                for name in gate_variants:
                    cv = path[name]["cks"]; cj = cks_J
                    eq = all((cv.get(k) == cj.get(k)) for k in
                             ("n", "valid0", "valid1", "keep", "fb", "ids_hash"))
                    od_eq = abs(float(cv.get("od_hash", 0.0)) -
                                float(cj.get("od_hash", 0.0))) <= 1e-6 * max(1.0, abs(float(cj.get("od_hash", 0.0))))
                    pth_ok[name] = {"counts_keys_equal": bool(eq),
                                    "od_hash_equal": bool(od_eq), "uv_equal": bool(path[name]["uv_equal"])}
                rec_vars = {}
                for name in gate_variants:
                    pred = raw_J + pred_d[name]
                    nd = native[name] - raw_J
                    rec = {"masks": {}, "p99_max_full": {}}
                    for mk in masks_report:
                        m = masks[mk]
                        if not m.any():
                            rec["masks"][mk] = {"n_pixels": 0}
                            continue
                        rec["masks"][mk] = {
                            "image": err_metrics(pred, native[name], raw_J, m),
                            "diff": diff_metrics(pred_d[name], nd, m),
                        }
                    # full p99/max on error
                    dd = np.abs((pred - native[name]))
                    rec["p99_max_full"] = {"p99": float(np.percentile(dd, 99)),
                                           "max": float(dd.max())}
                    rec["path"] = pth_ok[name]
                    im = rec["masks"]["full"]["image"]
                    df = rec["masks"]["full"]["diff"]
                    rec["pass_image_full"] = bool(im["rel_l1"] is not None and im["rel_l1"] <= 1e-4 or
                                                 (im["small_denom"] and im["rel_to_base_l1"] is not None and im["rel_to_base_l1"] <= 1e-4))
                    if not df["tiny_delta"] and df["rel_l1_diff"] is not None:
                        rec["pass_diff_non_tiny"] = bool(df["rel_l1_diff"] <= 1e-4)
                    else:
                        rec["pass_diff_non_tiny"] = bool(df["abs_sum"] <= 1e-9)
                    # all reported masks
                    worst = 0.0
                    worst_mk = None
                    for mk in masks_report:
                        mm = rec["masks"][mk]
                        im_m = mm.get("image")
                        if not im_m or not im_m.get("n_pixels"):
                            continue
                        v = im_m["rel_l1"]
                        if im_m["small_denom"]:
                            v = im_m["rel_to_base_l1"]
                        if v is not None and v > worst:
                            worst, worst_mk = float(v), mk
                    rec["worst_mask_rel"] = {"mask": worst_mk, "value": worst}
                    rec["pass_all_masks_le_1e4"] = bool(worst <= 1e-4)
                    rec_vars[name] = rec
                    print(f"[closure512] {frame} {seed} {name} full_rel={im['rel_l1']:.3e} "
                          f"diff_rel={df['rel_l1_diff']} worst={worst:.3e} max={rec['p99_max_full']['max']:.3e}",
                          flush=True)
                chk = {
                    "uv_equal_all": bool(uv_eq and uveq_J2),
                    "zero_delta_max": zero_max,
                    "zero_perturbation_ok": bool(zero_max == 0.0),
                    "switch_back_J": switch_back,
                    "switch_back_J_ok": bool(switch_back["rel_l1"] <= 1e-7 or
                                             switch_back["max_abs"] <= 1e-7),
                    "path_all_ok": bool(all(v["counts_keys_equal"] and v["od_hash_equal"]
                                            for v in pth_ok.values())),
                    "variants": {},
                }
                for name in gate_variants:
                    rv = rec_vars[name]
                    chk["variants"][name] = {
                        "pass_image_full": rv["pass_image_full"],
                        "pass_diff_non_tiny": rv["pass_diff_non_tiny"],
                        "pass_all_masks_le_1e4": rv["pass_all_masks_le_1e4"],
                    }
                chk["all_pass"] = bool(chk["uv_equal_all"] and chk["zero_perturbation_ok"] and
                                       chk["switch_back_J_ok"] and chk["path_all_ok"] and
                                       all(all(v.values()) for v in chk["variants"].values()))
                all_pass = all_pass and chk["all_pass"]
                out["records"][f"{frame}_{seed}"] = {
                    "frame": frame, "seed": seed, "group": rots[j],
                    "counts_min": int(counts0.min()), "counts_max": int(counts0.max()),
                    "counts_ne_64": int((counts0 != SPP_BATCH).sum()),
                    "j_raw_mean": float(raw_J.mean()),
                    "pure_obj_pixels": int(pure_obj.sum()),
                    "mixed_pixels": int(mixed.sum()),
                    "checks": chk, "variants": rec_vars,
                    "wall_s": float(time.perf_counter() - t0),
                }
                print(f"[closure512] {frame} {seed} ALL_PASS={chk['all_pass']} "
                      f"sw_back={switch_back['rel_l1']:.2e} path={chk['path_all_ok']} "
                      f"wall={time.perf_counter()-t0:.1f}s", flush=True)
                del raw_J, pred_d, native
                gc.collect(); torch.cuda.empty_cache()
    finally:
        qc.e_s.copy_(orig_e_s)
        qc.bf.e.copy_(orig_bfe)
        cap.restore()
    out["checks"] = {"all_pass": bool(all_pass),
                     "n_records": len(out["records"])}
    dump(args.out, out)
    print("[closure512] DONE all_pass", all_pass, args.out, flush=True)


if __name__ == "__main__":
    main()
