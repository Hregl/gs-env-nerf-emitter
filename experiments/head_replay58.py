"""§5.8 native same-ray replay, transport ledger and line/rotation probes.

For one host, the four diagnostic frames (0004, 0066, 0104, 0166), seed 1,
the first 64-spp batch (a single wavefront call):

  * capture, before the light multiplication, T = var_dict['rgb'], p, wi,
    active_s, valid_ray, strategy, pixel position, ray and aperture sample;
  * aggregate the full wavefront in chunks (A = GS light on every row);
  * stratify <=8192 active ellipse-interior object-hit rows and evaluate the
    GS light A and an independent NeRF light N on the same rows (Ledger);
  * rebuild the light for every row from the captured p/wi and substitute it
    into a second render with the same seed; the raw image must match the
    native raw image (all pixels and foreground);
  * A runs plain; O uses the §5.7 m57 O labels (the substitution checks that
    the captured labels and the NumPy ellipse test agree);
  * paired probes: old scene.ray_test visibility, integrator SDF occlusion,
    positive-hemisphere dOmega weighting;
  * same canonical lamp-face line: t x {0.98,1,1.02}, camera index, rotation
    with the inverse world transform, and both;
  * maxt unit check, GL bundles, near, final outputs and non-zero rates.

Outputs: results/head_sampling_58/native/replay58_{host}.json plus per-frame
wavefront aggregate npz files.  No new proportions are written back to the
light and no formal endpoint is touched.
"""
import argparse
import functools
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_sampling_58/native"
TABLE = ROOT + "/results/head_cross_57/table57.npz"
FRAMES = ["0004", "0066", "0104", "0166"]
SPP = 64
SEED = 1
CH = 1 << 21
NSUB = 1 << 18
SAMPLE = 8192
Y = np.array([0.2126, 0.7152, 0.0722])

R = {"stage": "off", "ctx": [], "L": None, "eval_fixed": None}


def cfg_for(host):
    p = CFG[host]
    c = yaml.load(open(p, encoding="utf-8"), Loader=yaml.Loader)
    c.vis = "none"
    c.load_dir = Path(p).parent / "nerfstudio_models"
    c.pipeline.model.eval_use_mask = True
    c.pipeline.datamanager.dataparser.load_mask = True
    return c


def host(x):
    return np.asarray(x, np.float64)


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    raise TypeError(type(o))


def lum(x):
    return np.maximum(np.asarray(x, np.float64), 0) @ Y


def gl_bundle(P_w, W_w, Wmat, s):
    """world p/wi -> canonical GL P and D (D = -wi)."""
    inv = np.linalg.inv(Wmat)
    ph = np.concatenate([P_w, np.ones((len(P_w), 1))], 1) @ inv.T
    dh = -np.concatenate([W_w, np.zeros((len(W_w), 1))], 1) @ inv.T
    pc, dc = ph[:, :3], dh[:, :3]
    P = np.stack([(pc[:, 2] * 2 - 1) * s, (pc[:, 0] * 2 - 1) * s,
                  (pc[:, 1] * 2 - 1) * s], 1)
    D = np.stack([dc[:, 2], dc[:, 0], dc[:, 1]], 1)
    return P, D


def gl_to_world(P, D, Wmat, s):
    pcs = np.stack([(P[:, 1] / s + 1) / 2, (P[:, 2] / s + 1) / 2,
                    (P[:, 0] / s + 1) / 2], 1)
    pch = np.concatenate([pcs, np.ones((len(pcs), 1))], 1) @ Wmat.T
    dch = np.stack([D[:, 1], D[:, 2], D[:, 0]], 1) @ Wmat[:3, :3].T
    return pch[:, :3], dch


def rel_l1(a, b, w=None):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if w is None:
        num = np.abs(a - b).sum()
        den = np.abs(b).sum()
    else:
        w = np.asarray(w, np.float64).reshape(-1, 1)
        num = (w * np.abs(a - b)).sum()
        den = (w * np.abs(b)).sum()
    return float(num / den) if den > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--frames", default=",".join(FRAMES))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--spp", type=int, default=SPP)
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]

    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, ROOT + "/tools")
    sys.path.insert(0, ROOT + "/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    import cross57_lib as L

    c = cfg_for(args.host)
    c.pipeline.gs_env_checkpoint = Path(args.lightpath)
    _, pipeline, _, step = eval_setup(None, _config=c, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    assert type(env).__name__ == "VonMisesFisherEmitter"
    if args.host == "gs":
        from nerfstudio.data.datasets.base_dataset import InputDataset
        InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
        from nerfstudio.utils.eval_utils import eval_setup as es
        _, nerf_pipe, _, nstep = es(None, _config=cfg_for("nerf"), test_mode="test")
        from emitters.nerf_emitter_op import nerf_emitter_op
        env.set_op(functools.partial(
            nerf_emitter_op, pipeline=nerf_pipe,
            torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
            scene_scale=nerf_pipe.scene_scale,
            path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
        print(f"[replay] NeRF light from a separate pipeline (step {nstep})",
              flush=True)
    orig_gs = VonMisesFisherEmitter.eval
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    groups = {}
    for j, f in enumerate(files):
        groups.setdefault(rots[j], []).append(j)

    # ---- capture wrapper (inside m57's wrapper, outside the original) ----
    orig_el = ReparamSplitLightIntegrator.evaluate_light

    def capture_el(self, scene_, var_dict):
        if R["stage"] == "native":
            ctx = {"p": var_dict["p"], "wi": var_dict["wi"], "T": var_dict["rgb"],
                   "active": var_dict["active_s"],
                   "valid": var_dict["valid_ray"],
                   "gw": var_dict["guiding_weight"],
                   "pos": var_dict.get("pos"),
                   "ray": var_dict.get("ray"),
                   "ap": var_dict.get("aperture_sample"),
                   "sensor": var_dict.get("sensor"),
                   "strategy": getattr(self, "_strategy", None),
                   "W": np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4),
                   "scale": float(env.gs_scale),
                   "camera_idx": int(getattr(env, "camera_idx", -1))}
            R["ctx"].append(ctx)
        return orig_el(self, scene_, var_dict)

    ReparamSplitLightIntegrator.evaluate_light = capture_el
    import head_mixed_light_57 as m57
    m57.install(TABLE, None, args.host)   # patches eval + evaluate_light (O labels)
    assert ReparamSplitLightIntegrator.evaluate_light is not capture_el

    def set_mode(mode):
        m57.MIX["mode"] = mode

    def render(stage, j, spp, seed):
        R["stage"] = stage
        R["ctx"] = []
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
        R["stage"] = "off"
        img = np.asarray(raw, np.float32)[..., :3]
        return img, time.perf_counter() - t0, idx

    def install_fixed(Larr):
        def fixed_eval(self, si, active=True):
            n = dr.width(si.p)
            assert n == len(Larr), (n, len(Larr))
            return mi.Color3f(mi.Float(np.ascontiguousarray(Larr[:, 0])),
                              mi.Float(np.ascontiguousarray(Larr[:, 1])),
                              mi.Float(np.ascontiguousarray(Larr[:, 2])))
        R["eval_fixed"] = VonMisesFisherEmitter.eval
        VonMisesFisherEmitter.eval = fixed_eval

    def restore_eval():
        if R["eval_fixed"] is not None:
            VonMisesFisherEmitter.eval = R["eval_fixed"]
            R["eval_fixed"] = None

    def eval_si(p, w):
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(mi.Float(p[:, 0].astype(np.float32)),
                          mi.Float(p[:, 1].astype(np.float32)),
                          mi.Float(p[:, 2].astype(np.float32)))
        si.wi = mi.Vector3f(mi.Float(w[:, 0].astype(np.float32)),
                            mi.Float(w[:, 1].astype(np.float32)),
                            mi.Float(w[:, 2].astype(np.float32)))
        return si

    el = dict(cen=np.load(TABLE)["ell_cen"], u=np.load(TABLE)["ell_u"],
              f1=np.load(TABLE)["ell_f1"], f2=np.load(TABLE)["ell_f2"],
              a=float(np.load(TABLE)["ell_ab"][0]),
              b=float(np.load(TABLE)["ell_ab"][1]))

    def process(ctx, o_mode=False):
        """Chunked full-wavefront aggregation + replay light for every row."""
        n_all = dr.width(ctx["p"])
        idx = dr.compress(ctx["active"])
        n = dr.width(idx)
        A_full = np.zeros((n, 3), np.float64)
        L_full = np.zeros((n, 3), np.float64)
        out = {"n_active": int(n), "n_wavefront": int(n_all), "calls": 1,
               "obj": 0, "cam": 0, "mismatch": 0, "strategy_available": True, "inside": 0, "inside_obj": 0,
               "T0": 0, "A0": 0, "lit": 0, "back": 0, "nonfinite": 0,
               "sum_A": np.zeros(3), "sum_lumA": 0.0,
               "sum_abs_TA": np.zeros(3), "sum_abs_lumTA": 0.0,
               "sum_abs_T": np.zeros(3), "sum_abs_lumT": 0.0,
               "rw_min": 1.0, "rw_max": -1.0, "rw_all_one": True,
               "uv_match": 0, "uv_n": 0, "chunks": []}
        cand = {k: [] for k in ("p", "wi", "T", "A", "valid", "strat", "pos",
                                "gi", "P", "D")}
        for s in range(0, n, CH):
            e = min(s + CH, n)
            sel = dr.arange(mi.UInt32, s, e)
            gi = dr.gather(mi.UInt32, idx, sel)
            gin = host(gi).astype(np.int64)
            p = host(dr.gather(mi.Point3f, ctx["p"], gi))
            w = host(dr.gather(mi.Vector3f, ctx["wi"], gi))
            T = host(dr.gather(mi.Color3f, ctx["T"], gi))
            va = host(dr.gather(mi.Float, mi.Float(ctx["valid"]), gi))
            st = (host(dr.gather(mi.Float, mi.Float(ctx["strategy"]), gi))
                  if ctx["strategy"] is not None else np.full(len(gi), -1.0))
            gw = host(dr.gather(mi.Float, ctx["gw"], gi))
            pos = None
            if ctx["pos"] is not None:
                pos = np.stack([host(dr.gather(mi.Float, ctx["pos"].x, gi)),
                                host(dr.gather(mi.Float, ctx["pos"].y, gi))], 1)
            A = host(orig_gs(env, eval_si_from(gi, ctx), True)).reshape(-1, 3)
            A_full[s:e] = A
            P, D = gl_bundle(p, w, ctx["W"], ctx["scale"])
            ok, t, U, V = L.inside(P, D, el)
            obj = va > 0.5
            st_avail = ctx["strategy"] is not None
            cam = (st == 4) if st_avail else ~obj
            mismatch = int(((st == 4) != (~obj)).sum()) if st_avail else -1
            du = D @ el["u"]
            tplane = ((el["cen"][None, :] - P) @ el["u"]) / np.where(
                np.abs(du) > 1e-9, du, 1e-9)
            back = (du <= 0) & (tplane > 0) & np.isfinite(tplane)
            T0 = np.all(T == 0, 1)
            A0 = np.all(A == 0, 1)
            lit = (~A0) & (~T0)
            # ray weight (sensor importance applied after the light multiply)
            rw = None
            if ctx["ray"] is not None and ctx["sensor"] is not None:
                o = host(dr.gather(mi.Point3f, ctx["ray"].o, gi))
                d = host(dr.gather(mi.Vector3f, ctx["ray"].d, gi))
                ap = host(dr.gather(mi.Point2f, ctx["ap"], gi))
                it = dr.zeros(mi.Interaction3f)
                it.p = mi.Point3f(mi.Float((o + d).astype(np.float32)[:, 0]),
                                  mi.Float((o + d).astype(np.float32)[:, 1]),
                                  mi.Float((o + d).astype(np.float32)[:, 2]))
                ds, rw_s = ctx["sensor"].sample_direction(
                    it, mi.Point2f(mi.Float(ap[:, 0].astype(np.float32)),
                                   mi.Float(ap[:, 1].astype(np.float32))))
                rw = host(rw_s).reshape(len(gi), -1)
                if pos is not None:
                    uv = np.stack([host(ds.uv.x), host(ds.uv.y)], 1)
                    out["uv_match"] += int((np.floor(uv) == np.floor(pos)).all(1).sum())
                    out["uv_n"] += len(uv)
            Tc = T if rw is None else T * rw
            if rw is not None:
                out["rw_min"] = min(out["rw_min"], float(rw.min()))
                out["rw_max"] = max(out["rw_max"], float(rw.max()))
                out["rw_all_one"] = out["rw_all_one"] and bool(np.all(rw == 1))
            out["obj"] += int(obj.sum())
            out["cam"] += int(cam.sum())
            if st_avail:
                out["mismatch"] += int(mismatch)
            else:
                out["strategy_available"] = False
            out["inside"] += int(ok.sum())
            out["inside_obj"] += int((ok & obj).sum())
            out["T0"] += int(T0.sum())
            out["A0"] += int(A0.sum())
            out["lit"] += int(lit.sum())
            out["back"] += int(back.sum())
            out["nonfinite"] += int((~np.isfinite(A)).sum() + (~np.isfinite(T)).sum())
            out["sum_A"] += np.abs(A).sum(0)
            out["sum_lumA"] += float(lum(A).sum())
            out["sum_abs_TA"] += np.abs(Tc * A).sum(0)
            out["sum_abs_lumTA"] += float(np.abs(lum(Tc) * lum(A)).sum())
            out["chunks"].append({"start": int(s), "stop": int(e),
                                  "n": int(e - s), "obj": int(obj.sum()),
                                  "inside": int(ok.sum()),
                                  "inside_obj": int((ok & obj).sum()),
                                  "T0": int(T0.sum()), "A0": int(A0.sum()),
                                  "sum_abs_TA": np.abs(Tc * A).sum(0).tolist()})
            out["sum_abs_T"] += np.abs(Tc).sum(0)
            out["sum_abs_lumT"] += float(np.abs(lum(Tc)).sum())
            co = np.flatnonzero(ok & obj)
            if len(co):
                cand["p"].append(p[co]); cand["wi"].append(w[co])
                cand["T"].append(T[co]); cand["A"].append(A[co])
                cand["valid"].append(va[co]); cand["strat"].append(st[co])
                cand["pos"].append(pos[co] if pos is not None else np.zeros((len(co), 2)))
                cand["gi"].append(gin[co])
                cand["P"].append(P[co]); cand["D"].append(D[co])
        # A replay light for all rows (plain GS everywhere)
        L_full = A_full.copy()
        # O replay light: N on inside&obj rows
        cat = {k: (np.concatenate(v, 0) if v else np.zeros((0, 3 if k in
               ("p", "wi", "T", "A", "P", "D") else 1), np.float64))
               for k, v in cand.items()}
        if o_mode and len(cat["p"]):
            Ns = np.zeros((len(cat["p"]), 3), np.float64)
            for s in range(0, len(cat["p"]), NSUB):
                e = min(s + NSUB, len(cat["p"]))
                Ns[s:e] = host(NeRFEmitter.eval(
                    env, eval_si(cat["p"][s:e], cat["wi"][s:e]), True)).reshape(-1, 3)
            L_full[cat["gi"]] = Ns
            cat["N"] = Ns
        # stratified sample by pixel row (32 bands)
        if len(cat["p"]):
            keep = stratified(cat["pos"][:, 1], SAMPLE, args.seed)
            cat = {k: v[keep] for k, v in cat.items()}
        if n != n_all:
            full = np.zeros((n_all, 3), np.float64)
            full[host(idx).astype(np.int64)] = L_full
            L_full = full
        return out, L_full, cat

    def eval_si_from(gi, ctx):
        p = dr.gather(mi.Point3f, ctx["p"], gi)
        w = dr.gather(mi.Vector3f, ctx["wi"], gi)
        si = mi.SurfaceInteraction3f()
        si.p = p
        si.wi = w
        return si

    # warmup: the first render is cold (kernel compilation); discard it
    set_mode("A")
    _wj = stem2j[frames[0]]
    _wt = time.perf_counter()
    render("off", _wj, args.spp, args.seed)
    print(f"[replay] warmup {frames[0]} {time.perf_counter()-_wt:.2f}s", flush=True)
    result = {"host": args.host, "step": int(step), "spp": args.spp,
              "seed": args.seed, "frames": {}, "rows": {}}
    for stem in frames:
        j = stem2j[stem]
        t_all = time.perf_counter()
        # ---- A native ----
        set_mode("A")
        rawA, tA, idxA = render("native", j, args.spp, args.seed)
        assert len(R["ctx"]) == 1, f"expected one call, got {len(R['ctx'])}"
        aggA, LfullA, catA = process(R["ctx"][0], False)
        # ---- A substitute ----
        install_fixed(LfullA)
        rawAsub, tAs, _ = render("off", j, args.spp, args.seed)
        restore_eval()
        # ---- O native ----
        set_mode("O")
        rawO, tO, _ = render("native", j, args.spp, args.seed)
        aggO, LfullO, catO = process(R["ctx"][0], True)
        install_fixed(LfullO)
        rawOsub, tOs, _ = render("off", j, args.spp, args.seed)
        restore_eval()
        dbg = {}
        if args.debug:
            set_mode("A")
            rawA2, _, _ = render("native", j, args.spp, args.seed)
            dbg = {"A_rerender_vs_native": rel_l1(rawA2, rawA),
                   "A_sub_vs_O_sub": rel_l1(rawAsub, rawOsub),
                   "A_sub_vs_O": rel_l1(rawAsub, rawO),
                   "A2_vs_sub": rel_l1(rawA2, rawAsub)}
            np.savez_compressed(os.path.join(args.outdir, f"debug58_{args.host}_{stem}.npz"),
                                A=rawA, Asub=rawAsub, O=rawO, Osub=rawOsub, A2=rawA2)
            print("[dbg]", dbg, flush=True)
        m = load_mask(stem, dm, cv2)
        if not np.array_equal(catA["gi"], catO["gi"]):
            common, ia, ib = np.intersect1d(catA["gi"], catO["gi"],
                                            return_indices=True)
            catO = {k: (v[ib] if k != "gi" else v[ib]) for k, v in catO.items()}
            catA = {k: (v[ia] if k != "gi" else v[ia]) for k, v in catA.items()}
            print(f"[replay {args.host}] {stem} sample alignment "
                  f"{len(ia)}/{len(common)}", flush=True)
        rec = {"group": float(rots[j]), "A_native": aggA, "O_native": aggO,
               "checks": {
                   "A_sub_rel_l1": rel_l1(rawAsub, rawA),
                   "A_sub_rel_l1_fg": rel_l1(rawAsub[m], rawA[m]),
                   "O_sub_rel_l1": rel_l1(rawOsub, rawO),
                   "O_sub_rel_l1_fg": rel_l1(rawOsub[m], rawO[m]),
                   "A_sub_maxabs": float(np.abs(rawAsub - rawA).max()),
                   "O_sub_maxabs": float(np.abs(rawOsub - rawO).max()),
                   "timing": {"A_native_s": tA, "A_sub_s": tAs,
                              "O_native_s": tO, "O_sub_s": tOs}},
               "sample": sample_stats(catA, catO),
               "probes": line_probes(catA, catO, env, rot, scene, orig_gs,
                                     NeRFEmitter, mi, eval_si, gl_to_world,
                                     gl_bundle, el, j, groups, args.seed),
               "maxt": maxt_check(env, el, catA), "debug": dbg,
               "wall_s": time.perf_counter() - t_all}
        result["frames"][stem] = rec
        with open(os.path.join(args.outdir, f"replay58_{args.host}.json"), "w") as fh:
            json.dump(result, fh, indent=1, default=jsonable)
        np.savez_compressed(
            os.path.join(args.outdir,
                         f"waves58_{args.host}_{stem}_seed{args.seed}"
                         f"_batch0_call0.npz"),
            **{f"A_{k}": np.asarray(v) for k, v in aggA.items()
               if isinstance(v, np.ndarray)},
            **{f"O_{k}": np.asarray(v) for k, v in aggO.items()
               if isinstance(v, np.ndarray)},
            A_chunks_json=np.array(json.dumps(aggA["chunks"])),
            O_chunks_json=np.array(json.dumps(aggO["chunks"])),
            sample_p=catA["p"], sample_wi=catA["wi"],
            sample_T=catA["T"], sample_A=catO["A"],
            sample_N=catO["N"], sample_P=catA["P"],
            sample_D=catA["D"], sample_gi=catA["gi"])
        print(f"[replay {args.host}] {stem} A-sub {rec['checks']['A_sub_rel_l1']:.2e} "
              f"O-sub {rec['checks']['O_sub_rel_l1']:.2e} "
              f"n {aggA['n_active']} inside_obj {aggA['inside_obj']} "
              f"wall {rec['wall_s']:.1f}s", flush=True)
    print(f"[replay {args.host}] DONE", flush=True)


def stratified(y, budget, seed):
    y = np.asarray(y, np.float64)
    n = len(y)
    if n <= budget:
        return np.arange(n)
    bins = np.clip((y / 512.0 * 32).astype(int), 0, 31)
    rng = np.random.default_rng([seed, 58])
    idx = []
    counts = np.bincount(bins, minlength=32)
    alloc = np.floor(counts / n * budget).astype(int)
    alloc = np.maximum(alloc, 1)
    while alloc.sum() > budget:
        k = int(np.argmax(alloc))
        alloc[k] -= 1
    for b in range(32):
        pool = np.flatnonzero(bins == b)
        if len(pool) == 0:
            continue
        choose = rng.choice(pool, min(alloc[b], len(pool)), replace=False)
        idx.append(choose)
    out = np.concatenate(idx)
    if len(out) > budget:
        out = rng.choice(out, budget, replace=False)
    return np.sort(out)


def sample_stats(catA, catO):
    A = catA["A"]
    N = catO["N"]
    T = catA["T"]
    n = len(A)
    if n == 0:
        return {"n": 0}
    TA = T * A
    TN = T * N
    ya = np.abs(lum(TA))
    yn = np.abs(lum(TN))
    top = max(1, int(np.ceil(0.01 * n)))
    order_n = np.argsort(yn)[::-1][:top]
    order_a = np.argsort(ya)[::-1][:top]
    a0n = np.all(A == 0, 1) & np.any(N > 0, 1)
    t0 = np.all(T == 0, 1)
    return {
        "n": int(n), "n_T0": int(t0.sum()), "n_A0Npos": int(a0n.sum()),
        "sum_A": A.sum(0).tolist(), "sum_abs_A": np.abs(A).sum(0).tolist(),
        "sum_N": N.sum(0).tolist(), "sum_abs_N": np.abs(N).sum(0).tolist(),
        "sum_TA": TA.sum(0).tolist(), "sum_abs_TA": np.abs(TA).sum(0).tolist(),
        "sum_TN": TN.sum(0).tolist(), "sum_abs_TN": np.abs(TN).sum(0).tolist(),
        "Y_sum_A": float(lum(A).sum()), "Y_sum_N": float(lum(N).sum()),
        "Y_sum_TA": float(lum(TA).sum()), "Y_sum_TN": float(lum(TN).sum()),
        "N_over_A_count": ratio_chan(N.sum(0), A.sum(0)),
        "TN_over_TA_transport": ratio_chan(TN.sum(0), TA.sum(0)),
        "Y_N_over_A_count": ratio1(lum(N).sum(), lum(A).sum()),
        "Y_TN_over_TA_transport": ratio1(lum(TN).sum(), lum(TA).sum()),
        "sum_abs_TA_sq": np.square(np.abs(TA)).sum(0).tolist(),
        "sum_abs_TN_sq": np.square(np.abs(TN)).sum(0).tolist(),
        "Y_sum_abs_TA_sq": float(np.square(ya).sum()),
        "Y_sum_abs_TN_sq": float(np.square(yn).sum()),
        "top1pct_share_TN_Y": float(yn[order_n].sum() / max(yn.sum(), 1e-30)),
        "top1pct_share_TA_Y": float(ya[order_a].sum() / max(ya.sum(), 1e-30)),
        "A0Npos_share_TN_Y": float(yn[a0n].sum() / max(yn.sum(), 1e-30)),
        "A0Npos_share_count": float(a0n.mean()),
    }


def ratio_chan(num, den):
    return [float(x / y) if y > 0 else None for x, y in zip(num, den)]


def ratio1(num, den):
    return float(num / den) if den > 0 else None


def maxt_check(env, el, cat):
    """GL distance unit: P_gl = (pc*2-1)*s, so t_gl = 2*s*t_canonical."""
    if len(cat["P"]) == 0:
        return {}
    s = float(env.gs_scale)
    D = cat["D"][:64]
    P = cat["P"][:64]
    t_gl = 1.0
    P2 = P + t_gl * D
    # canonical difference
    pc = np.stack([(P[:, 1] / s + 1) / 2, (P[:, 2] / s + 1) / 2,
                   (P[:, 0] / s + 1) / 2], 1)
    pc2 = np.stack([(P2[:, 1] / s + 1) / 2, (P2[:, 2] / s + 1) / 2,
                    (P2[:, 0] / s + 1) / 2], 1)
    t_c = np.linalg.norm(pc2 - pc, axis=1)
    return {"gs_scale": s,
            "t_gl_to_t_canonical_ratio": float(np.median(t_c) / t_gl),
            "expected_1_over_2s": float(1 / (2 * s)),
            "near": float(getattr(env, "skip_distance", 0.0)),
            "outside_only": bool(getattr(env, "outside_only", False)),
            "bounding_padding": None}


def line_probes(catA, catO, env, rot, scene, orig_gs, NeRFEmitter, mi, eval_si,
                gl_to_world, gl_bundle, el, j, groups, seed):
    if len(catA["P"]) == 0:
        return {}
    rng = np.random.default_rng([seed, j, 58])
    k = min(512, len(catA["P"]))
    sel = rng.choice(len(catA["P"]), k, replace=False)
    P = catA["P"][sel]
    D = catA["D"][sel]
    T = catA["T"][sel]
    ok, t, U, V = __import__("cross57_lib").inside(P, D, el)
    W0 = catA["W"] if "W" in catA else None
    s = float(env.gs_scale)
    W = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
    p0, d0 = gl_to_world(P, D, W, s)
    c0 = int(getattr(env, "camera_idx", 0))
    nzT = np.any(T != 0, 1)
    out = {}

    def pair(pw, dw):
        si = eval_si(pw.astype(np.float32), (-dw).astype(np.float32))
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
        A = host(orig_gs(env, si, True)).reshape(-1, 3)
        N = host(NeRFEmitter.eval(env, si, True)).reshape(-1, 3)
        return A, N

    A0, N0 = pair(p0, d0)
    out["base"] = {"n": int(k), "A_nonzero": float(np.any(A0 != 0, 1).mean()),
                   "N_nonzero": float(np.any(N0 != 0, 1).mean()),
                   "A_mean": float(A0.mean()), "N_mean": float(N0.mean()),
                   "camera_idx": c0}
    # --- same canonical line, t x {0.98,1,1.02} ---
    tvar = {}
    for f in (0.98, 1.0, 1.02):
        Pv = P + (1.0 - f) * t[:, None] * D     # distance along the line
        pv, dv = gl_to_world(Pv, D, W, s)
        A, N = pair(pv, dv)
        tvar[str(f)] = {"P_shift": float(np.median((1 - f) * t)),
                        "A": A, "N": N,
                        "A_nonzero": float(np.any(A != 0, 1).mean()),
                        "N_nonzero": float(np.any(N != 0, 1).mean())}
    out["t"] = {}
    for f in ("0.98", "1.02"):
        out["t"][f] = {"A": rel_l1(tvar[f]["A"], tvar["1.0"]["A"]),
                       "N": rel_l1(tvar[f]["N"], tvar["1.0"]["N"]),
                       "A_nzT": rel_l1(tvar[f]["A"][nzT], tvar["1.0"]["A"][nzT]),
                       "N_nzT": rel_l1(tvar[f]["N"][nzT], tvar["1.0"]["N"][nzT]),
                       "A_nonzero": tvar[f]["A_nonzero"],
                       "N_nonzero": tvar[f]["N_nonzero"],
                       "P_shift_gl": tvar[f]["P_shift"]}
    # --- camera index only (same world transform W0, same world o,d) ---
    rot_id = int(rot.map_rotation_ids(j))
    c1 = None
    for rid in groups:
        if int(rid) != int(rot.unique_rotations[rot_id]):
            c1 = groups[rid][0]
            break
    if c1 is None:
        rot.apply_sdf_scene(scene, j)
        return {"skipped": "no other rotation group"}
    env.set_camera_idx(c1)
    A_c, N_c = pair(p0, d0)
    out["camera"] = {"camera_idx_from": c0, "camera_idx_to": c1,
                     "A": rel_l1(A_c, A0), "N": rel_l1(N_c, N0),
                     "N_nzT": rel_l1(N_c[nzT], N0[nzT]),
                     "N_nonzero": float(np.any(N_c != 0, 1).mean())}
    # --- rotation only (same canonical line, camera index restored) ---
    rot.apply_sdf_scene(scene, c1)
    W2 = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
    env.set_camera_idx(c0)
    M = W2 @ np.linalg.inv(W)
    p2 = np.concatenate([p0, np.ones((len(p0), 1))], 1) @ M.T
    d2 = np.concatenate([d0, np.zeros((len(d0), 1))], 1) @ M.T
    A_r, N_r = pair(p2[:, :3], d2[:, :3])
    out["rotation"] = {"A": rel_l1(A_r, A0), "N": rel_l1(N_r, N0),
                       "N_nzT": rel_l1(N_r[nzT], N0[nzT]),
                       "N_nonzero": float(np.any(N_r != 0, 1).mean())}
    # --- both ---
    env.set_camera_idx(c1)
    A_b, N_b = pair(p2[:, :3], d2[:, :3])
    out["both"] = {"A": rel_l1(A_b, A0), "N": rel_l1(N_b, N0),
                   "N_nzT": rel_l1(N_b[nzT], N0[nzT]),
                   "N_nonzero": float(np.any(N_b != 0, 1).mean())}
    # GL bundles of the rotated probe and canonical-line preservation
    P_b, D_b = gl_bundle(p2[:, :3], -d2[:, :3], W2, s)
    out["rotation"]["canonical_P_maxabs"] = float(np.abs(P_b - P).max())
    out["rotation"]["canonical_D_maxabs"] = float(np.abs(D_b - D).max())
    out["rotation"]["world_shift"] = float(
        np.linalg.norm(p2[:, :3] - p0, axis=1).mean())
    # restore frame state
    rot.apply_sdf_scene(scene, j)
    return out


def pick_other_rotation(j, rot, scene, env, c0):
    """Apply a different rotation group (for camera/rotation conditioning)."""
    files = None
    rot_id = int(rot.map_rotation_ids(j))
    # choose an index whose rotation id differs
    for k in range(j + 1, j + 64):
        if int(rot.map_rotation_ids(k)) != rot_id:
            rot.apply_sdf_scene(scene, k)
            return k
    return j


def load_mask(stem, dm, cv2):
    j = None
    for jj, f in enumerate(dm.mi_train_dataparser_outputs.image_filenames):
        if os.path.basename(str(f))[:-4] == stem:
            j = jj
            break
    pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
    m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                   cv2.IMREAD_GRAYSCALE)
    return m > 127


if __name__ == "__main__":
    main()
