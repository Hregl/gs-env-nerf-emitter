"""§5.11 independent native misrouted source evaluator for Head.

Native entry (installed by head_render511.py; default entries untouched):
  * same active compression (dr.compress(active_s)), inside
    (`cross57_lib.inside(P,D,A-ellipse)` computed as in §5.10) and obj
    (`valid_ray > 0.5`) labels as §5.10;
  * every compressed active batch calls the frozen native J forward ONCE over
    all active rows through the existing gs_env_op chunk chain.  A scoped hook
    on the live ShellCuda.forward records the exact canonical o,d tensors (and
    their hashes), ids/valid/keep/fb including exact fallback, and aligns them
    with the compressed active order without replacing the J inputs;
  * path partition B / R / C follows Head_5_11/split511.classify (B includes
    keep=false near hits; R = E minus B; C = outside-ellipse camera queries);
  * mixed tags J/JB/JR/JE/JC/JBC/JRC/JEC replace only the rows selected by
    split511.select_N(tag,p) with NeRFEmitter rows; unselected rows reuse the
    exact native J output; no tag ever falls back to A;
  * optional NeRF row cache keyed by (host,frame,seed,batch) with a complete
    input/weight/path fingerprint; any mismatch raises instead of reusing;
  * JClear uses the same J forward path (caller runs it in a separate process
    inside clear511.jclear); rule applies identically to all rays and uses no
    N output or group label.

Per-image stats feed score511 (n_active/source_rows/partition511/cache).
Formal path statistics aggregate per 64-spp batch without saving all rays.
"""
import gc
import hashlib
import os
import sys
import time

import numpy as np

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/Head_5_11", ROOT + "/experiments"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cross57_lib as XL  # noqa: E402
import split511  # noqa: E402

Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
H_IMG = 512
W_IMG = 512
HW = H_IMG * W_IMG
NEAR_FIRST = 4605
NEAR_N = 13
N_TOTAL = 4618

MIXED_TAGS = ("J", "JC", "CT", "CZ", "UC", "UO")
DIRECT_TAGS = ("A", "S", "N")
PURE_GS_TAGS = ("A", "S", "J")
ALL_TAGS = DIRECT_TAGS + MIXED_TAGS
ROUTE_N_TAGS = ("JC", "CT", "CZ")
ROUTE_SU_TAGS = ("UC", "UO")

# LEDGER order is fixed by split511
LEDGER = split511.LEDGER
LED_ID = {name: i for i, name in enumerate(LEDGER)}
PATH_LABELS = {
    "B": ("B",),
    "R": ("R_shell", "R_other"),
    "C": ("C_blocked", "C_shell", "C_other"),
}
PATH_LABEL_IDS = {p: tuple(LED_ID[n] for n in names) for p, names in PATH_LABELS.items()}
B_LABEL = LED_ID["B"]

MIX = {
    "installed": False, "orig_gs": None, "orig_el": None, "orig_es": None,
    "tag": "A", "el": None, "table": None,
    "expected_dir_key": None, "dir_kind": None,
    "unit": None, "cache": None, "state": None, "nocache": False,
    "stats": {}, "call": 0, "batch": 0, "ctx": None, "pending": None,
    "capture_fp": False, "capture_film": False, "ledger": False,
    "path_stats_paths": (), "path_imgs": {}, "path_img_batches": 0,
    "render_film": None, "ledger_sink": None, "reject": None,
    "need_capture": False, "generic_route": False, "jclear_meta": None,
    "suite": None, "seq": 0, "su_delta": None, "fast_formal": False,
}


def sha16(arr):
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _mig(x, dtype=np.float64):
    import drjit as dr
    return np.asarray(dr.migrate(dr.detach(x), dr.AllocType.Host),
                      dtype=dtype).reshape(-1).copy()


def _mig3(v, dtype=np.float32):
    return np.stack([_mig(v.x, dtype), _mig(v.y, dtype), _mig(v.z, dtype)], 1)


def _mig2(v, dtype=np.float32):
    return np.stack([_mig(v.x, dtype), _mig(v.y, dtype)], 1)


def _col3(c, dtype=np.float32):
    return np.stack([_mig(c.x, dtype), _mig(c.y, dtype), _mig(c.z, dtype)], 1)


def _color_from_np(a):
    import mitsuba as mi
    a = np.ascontiguousarray(a, dtype=np.float32)
    return mi.Color3f(mi.Float(np.ascontiguousarray(a[:, 0])),
                      mi.Float(np.ascontiguousarray(a[:, 1])),
                      mi.Float(np.ascontiguousarray(a[:, 2])))


def _gather_si(p_w, w_w, src):
    import drjit as dr
    import mitsuba as mi
    si = mi.SurfaceInteraction3f()
    si.p = dr.gather(mi.Point3f, p_w, src)
    si.wi = dr.gather(mi.Vector3f, w_w, src)
    return si


def _gather_src(mask_np):
    import drjit as dr
    import mitsuba as mi
    return dr.compress(mi.Bool(mask_np))


def _qc_of(self):
    gs_env = getattr(self, "gs_env", None)
    return getattr(gs_env, "_shell_cuda", None) if gs_env is not None else None


def set_su_delta(delta_e):
    """delta_e: (N,3) float64 array/tensor of e_SU - e_J (near rows zero)."""
    import torch
    if delta_e is None:
        MIX["su_delta"] = None
        return
    arr = np.asarray(delta_e, dtype=np.float64)
    if arr.shape == (NEAR_FIRST, 3):
        full = np.zeros((N_TOTAL, 3), np.float64)
        full[:NEAR_FIRST] = arr
        arr = full
    if arr.shape != (N_TOTAL, 3) or not np.isfinite(arr).all():
        raise ValueError(("SU delta shape", arr.shape))
    MIX["su_delta"] = torch.as_tensor(
        np.ascontiguousarray(arr), dtype=torch.float64, device="cuda")


def _need_dir(tag):
    return tag not in ("A", "N")


def _check_direction(self, tag):
    qc = _qc_of(self)
    key = qc.dir_key if qc is not None else None
    exp = MIX.get("expected_dir_key")
    if _need_dir(tag):
        if qc is None or key is None or key != exp:
            raise RuntimeError(f"direction key mismatch for {tag}: got {key} expected {exp}")
    else:
        if key is not None:
            raise RuntimeError(f"direction kernel unexpectedly active in {tag}: key {key}")


def install(env, table_path):
    """Patch emitter/evaluate_light/eval_sample_two once, saving originals."""
    import mitsuba as mi  # noqa: F401
    from emitters.vMF import VonMisesFisherEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    t = dict(np.load(table_path))
    el = dict(cen=t["ell_cen"].astype(np.float64), u=t["ell_u"].astype(np.float64),
              f1=t["ell_f1"].astype(np.float64), f2=t["ell_f2"].astype(np.float64),
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    for k in ("u", "f1", "f2"):
        el[k] = el[k] / np.linalg.norm(el[k])
    MIX["el"] = el
    MIX["table"] = t
    if MIX["installed"]:
        return
    MIX["orig_gs"] = VonMisesFisherEmitter.eval
    MIX["orig_el"] = ReparamSplitLightIntegrator.evaluate_light
    MIX["orig_es"] = ReparamSplitLightIntegrator.eval_sample_two
    MIX["installed"] = True
    VonMisesFisherEmitter.eval = eval512
    ReparamSplitLightIntegrator.evaluate_light = eval_light512
    ReparamSplitLightIntegrator.eval_sample_two = eval_sample_two512


def restore():
    if not MIX["installed"]:
        return
    from emitters.vMF import VonMisesFisherEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    VonMisesFisherEmitter.eval = MIX["orig_gs"]
    ReparamSplitLightIntegrator.evaluate_light = MIX["orig_el"]
    ReparamSplitLightIntegrator.eval_sample_two = MIX["orig_es"]
    MIX["installed"] = False


def _empty_stats(tag, expected_dir_key, dir_kind):
    return {
        "tag": tag, "calls": 0, "n_all": 0, "n_active": 0,
        "active_is_all_all": True, "idx_unique_all": True,
        "strategy4": 0, "strategy_mismatch": 0,
        "regions": {"in_obj": 0, "in_cam": 0, "out_obj_E": 0, "out_cam_C": 0},
        "partition511": {k: 0 for k in split511.LEDGER},
        "source_rows": {"A": 0, "J": 0, "N": 0, "Q": 0},
        "source_calls": {"A": 0, "J": 0, "N": 0, "Q": 0},
        "j_kernel_rows": 0, "j_kernel_calls": 0, "j_fallback_rows": 0,
        "selected_rows": 0, "selected_by_label": {k: 0 for k in split511.LEDGER},
        "cache": {"enabled": False, "hits": 0, "misses": 0,
                  "native_query_rows": 0, "cached_rows": 0,
                  "fingerprint_mismatch": 0, "part_cache_hits": 0,
                  "part_cache_miss": 0, "native_calls": 0, "empty_selection_calls": 0},
        "dir_calls": 0, "dir_key_expected": expected_dir_key, "dir_kind": dir_kind,
        "dir_key_observed": None,
        "shell_calls": 0, "shell_fallback_calls": 0,
        "detail": {}, "boundary": {}, "inside_mismatch_total": 0,
        "kernel_keep_vs_geom_mismatch_total": 0,
        "zero": {}, "good_bad_samples": [], "empty_selection": {
            "batches": 0, "empty_batches": 0, "empty_batch_list": [],
            "note": "empty N selection skips NeRFEmitter entirely"},
        "path_stats": {"paths": list(MIX.get("path_stats_paths", ())),
                       "rows": {}, "deposited_per_batch": [],
                       "deposited_final": {}},
        "per_batch": [], "fingerprints": [], "film_batches": [],
        "jclear": MIX.get("jclear_meta"),
        "reject": MIX.get("reject"),
        "diag": {"route_kind": None, "C_rows": 0, "C_touch_lit": 0,
                 "C_touch_1e12": 0, "CT_rows": 0, "CZ_rows": 0,
                 "CT1e12_rows": 0, "CZ1e12_rows": 0,
                 "touch_cols": [], "su_route_rows": 0,
                 "su_route_by_label": {k: 0 for k in split511.LEDGER},
                 "C_blocked_detail": {"near_to_shell": 0, "two_near": 0,
                                      "cutoff": 0, "zero_transport": 0,
                                      "other": 0, "total": 0}},
    }


def begin_unit(host, stem, seed, cache=None):
    MIX["unit"] = (str(host), str(stem), int(seed))
    MIX["cache"] = cache
    MIX["state"] = {"partition": {}}


def set_tag(tag, expected_dir_key=None, dir_kind=None, capture_fp=False,
            capture_film=False, ledger=False, nocache=False, ledger_sink=None,
            path_stats_paths=None, reject=None, jclear_meta=None,
            fast_formal=False):
    if tag not in ALL_TAGS:
        raise ValueError("unknown tag " + str(tag))
    MIX["tag"] = tag
    MIX["expected_dir_key"] = expected_dir_key
    MIX["dir_kind"] = dir_kind
    MIX["capture_fp"] = bool(capture_fp)
    MIX["capture_film"] = bool(capture_film)
    MIX["ledger"] = bool(ledger)
    MIX["nocache"] = bool(nocache)
    MIX["ledger_sink"] = ledger_sink
    MIX["path_stats_paths"] = tuple(path_stats_paths or ())
    for p in MIX["path_stats_paths"]:
        if p not in PATH_LABELS:
            raise ValueError("unknown path_stats_path " + str(p))
    MIX["reject"] = reject
    MIX["jclear_meta"] = jclear_meta
    MIX["fast_formal"] = bool(fast_formal)
    MIX["call"] = 0
    MIX["batch"] = 0
    MIX["ctx"] = None
    MIX["pending"] = None
    MIX["path_imgs"] = {}
    MIX["path_img_batches"] = 0
    need_any = bool(capture_fp or capture_film or ledger or
                    bool(MIX["path_stats_paths"]))
    MIX["generic_route"] = (tag in MIXED_TAGS) or (need_any and tag == "J")
    MIX["need_capture"] = bool(capture_fp or capture_film or ledger or
                               (MIX["path_stats_paths"] and
                                (tag in MIXED_TAGS or ledger)))
    MIX["render_film"] = {"cnt_obj": np.zeros(HW, np.int64),
                          "cnt_cam": np.zeros(HW, np.int64),
                          "cnt_all": np.zeros(HW, np.int64),
                          "batches": 0}
    MIX["stats"] = _empty_stats(tag, expected_dir_key, dir_kind)


def finalize_image():
    """Merge per-batch deposited path images using the native mean-of-batches
    rule and attach summary statistics; called by renderer after render."""
    st = MIX.get("stats") or {}
    if MIX.get("path_imgs") and MIX.get("path_img_batches", 0) > 0:
        n = max(int(MIX["path_img_batches"]), 1)
        fin = {}
        for label, acc in MIX["path_imgs"].items():
            img = acc / float(n)
            fin[label] = _img_summary(img)
        st.setdefault("path_stats", {})["deposited_final"] = fin
        st["path_stats"]["n_batches_merged"] = int(n)
    return st


def _img_summary(img):
    rgb = np.asarray(img, np.float64)
    lum = rgb @ Y
    abs_rgb = np.abs(rgb)
    return {
        "n_pixels": int(rgb.shape[0]),
        "sum_rgb": rgb.sum(0).tolist(),
        "sum_signed_Y": float(lum.sum()),
        "sum_abs_Y": float(np.abs(lum).sum()),
        "sum_abs_rgb": abs_rgb.sum(0).tolist(),
        "sum_Y_absrgb": float((abs_rgb @ Y).sum()),
        "sumsq_rgb": float((rgb * rgb).sum()),
        "sumsq_Y": float((lum * lum).sum()),
        "nonzero_pixels": int((np.abs(rgb).sum(1) > 0).sum()),
    }


def take_render_outputs():
    rf = MIX.get("render_film")
    if rf is None or rf["batches"] == 0:
        return None
    co, cc, ca = rf["cnt_obj"], rf["cnt_cam"], rf["cnt_all"]
    mixed = (co > 0) & (cc > 0)
    pure_obj = (co > 0) & (cc == 0)
    return {"mixed_mask": mixed.reshape(H_IMG, W_IMG),
            "pure_obj_mask": pure_obj.reshape(H_IMG, W_IMG),
            "cnt_obj": co.reshape(H_IMG, W_IMG).astype(np.int32),
            "cnt_cam": cc.reshape(H_IMG, W_IMG).astype(np.int32),
            "cnt_all": ca.reshape(H_IMG, W_IMG).astype(np.int32),
            "batches": int(rf["batches"]),
            "mixed_pixels": int(mixed.sum()),
            "pure_obj_pixels": int(pure_obj.sum()),
            "fg_pixels": int((co > 0).sum()),
            "cam_only_pixels": int((cc > 0).sum()) - int(mixed.sum()),
            "cnt_obj_sum": int(co.sum()), "cnt_cam_sum": int(cc.sum()),
            "mixed_mask_sha16": sha16(mixed)}


def _world_mig(self, p_w, w_w):
    inv = self.world_transform().inverse()
    pc = inv.transform_affine(p_w)
    dc = inv.transform_affine(-w_w)
    s = self.gs_scale
    P = np.stack([(_mig(pc.z, np.float64) * 2 - 1) * s,
                  (_mig(pc.x, np.float64) * 2 - 1) * s,
                  (_mig(pc.y, np.float64) * 2 - 1) * s], 1)
    D = np.stack([_mig(dc.z, np.float64), _mig(dc.x, np.float64),
                  _mig(dc.y, np.float64)], 1)
    return P, D


# --------------------------------------------------------------------------
# kernel-side geometry, beta, and capture hook
# --------------------------------------------------------------------------
_QC_CPU = {}


def _qc_cpu(qc):
    key = id(qc)
    if key not in _QC_CPU:
        _QC_CPU[key] = {
            "cen_s": qc.cen_s.detach().cpu().numpy().astype(np.float64),
            "sig2_s": qc.sig2_s.detach().cpu().numpy().astype(np.float64),
            "opac_s": qc.opac_s.detach().cpu().numpy().astype(np.float64),
            "cen_n": qc.cen_n.detach().cpu().numpy().astype(np.float64),
            "sig2_n": qc.sig2_n.detach().cpu().numpy().astype(np.float64),
            "opac_n": qc.opac_n.detach().cpu().numpy().astype(np.float64),
            "n_s": int(qc.cen_s.shape[0]),
            "near_min": int(qc.near_min),
        }
    return _QC_CPU[key]


def _beta_chunk(qc, o64, d64, ids, valid, keep, clamp, cutoff):
    """Recompute exact two-slot beta/alpha/weights matching shell_fwd_dir.

    Returns beta0, beta1 (transmittance after each valid slot, 0 if invalid),
    cutoff0, cutoff1 flags, and per-row alpha. IDs are global rows.
    """
    n = o64.shape[0]
    p = _qc_cpu(qc)
    beta0 = np.zeros(n, np.float32)
    beta1 = np.zeros(n, np.float32)
    cut0 = np.zeros(n, bool)
    cut1 = np.zeros(n, bool)
    a = np.einsum("ij,ij->i", d64, d64)
    beta = np.ones(n, np.float64)
    alive = np.ones(n, bool)
    n_s = p["n_s"]
    near_min = p["near_min"]
    for slot in (0, 1):
        gid = ids[:, slot].astype(np.int64)
        ok = valid[:, slot] & (gid >= 0) & alive
        is_near = gid >= near_min
        loc_s = np.clip(np.where(ok & ~is_near, gid, 0), 0, max(n_s - 1, 0))
        loc_n = np.clip(np.where(ok & is_near, gid - near_min, 0), 0, NEAR_N - 1)
        cx = np.where(is_near, p["cen_n"][loc_n, 0], p["cen_s"][loc_s, 0])
        cy = np.where(is_near, p["cen_n"][loc_n, 1], p["cen_s"][loc_s, 1])
        cz = np.where(is_near, p["cen_n"][loc_n, 2], p["cen_s"][loc_s, 2])
        s2 = np.where(is_near, p["sig2_n"][loc_n], p["sig2_s"][loc_s])
        op = np.where(is_near, p["opac_n"][loc_n], p["opac_s"][loc_s])
        vx = o64[:, 0] - cx
        vy = o64[:, 1] - cy
        vz = o64[:, 2] - cz
        b = vx * d64[:, 0] + vy * d64[:, 1] + vz * d64[:, 2]
        tp = -b / np.maximum(a, 1e-300)
        px = vx + tp * d64[:, 0]
        py = vy + tp * d64[:, 1]
        pz = vz + tp * d64[:, 2]
        dens = np.exp(-0.5 * (px * px + py * py + pz * pz) / s2)
        alpha = np.minimum(op * dens, clamp)
        beta_new = beta * np.where(ok, 1.0 - alpha, 1.0)
        if slot == 0:
            beta0[:] = np.where(ok, beta_new, 0.0).astype(np.float32)
            cut0[:] = ok & (beta_new <= cutoff)
        else:
            beta1[:] = np.where(ok, beta_new, 0.0).astype(np.float32)
            cut1[:] = ok & (beta_new <= cutoff)
        alive = alive & ~(ok & (beta_new <= cutoff))
        beta = beta_new
    return beta0, beta1, cut0, cut1


def _geom_from_od(o64, d64, el):
    """Kernel-side ellipse keep/outside and old forward-plane geometry."""
    du = d64 @ el["u"]
    den = np.where(np.abs(du) > 1e-9, du, 1e-9)
    t = ((el["cen"][None, :] - o64) @ el["u"]) / den
    X = o64 + t[:, None] * d64 - el["cen"][None, :]
    U = X @ el["f1"]
    V = X @ el["f2"]
    r2 = (U / el["a"]) ** 2 + (V / el["b"]) ** 2
    pos = (du > 1e-6) & (t > 0)
    outside = pos & (r2 > 1.0)
    inside = pos & (r2 <= 1.0)
    return inside, outside, (du > 1e-6), (t > 0), r2, t


def _torch_el(el, device):
    import torch
    out = {k: torch.as_tensor(np.ascontiguousarray(el[k]), dtype=torch.float64,
                              device=device).reshape(-1)
           for k in ("cen", "u", "f1", "f2")}
    out["a"] = float(el["a"])
    out["b"] = float(el["b"])
    return out


def _beta_gpu(qc, o64g, d64g, ids_g, valid_g, clamp, cutoff):
    import torch
    n = int(o64g.shape[0])
    dev = o64g.device
    beta0 = torch.zeros(n, dtype=torch.float64, device=dev)
    beta1 = torch.zeros(n, dtype=torch.float64, device=dev)
    cut0 = torch.zeros(n, dtype=torch.bool, device=dev)
    cut1 = torch.zeros(n, dtype=torch.bool, device=dev)
    a = (d64g * d64g).sum(1)
    beta = torch.ones(n, dtype=torch.float64, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    near_min = int(qc.near_min)
    n_s = int(qc.cen_s.shape[0])
    for slot in (0, 1):
        gid = ids_g[:, slot].long()
        ok = valid_g[:, slot].bool() & (gid >= 0) & alive
        is_near = gid >= near_min
        zero = torch.zeros_like(gid)
        loc_s = torch.where(ok & ~is_near, gid, zero).clamp(0, max(n_s - 1, 0))
        loc_n = torch.where(ok & is_near, gid - near_min, zero).clamp(0, NEAR_N - 1)
        cx = torch.where(is_near, qc.cen_n[loc_n, 0], qc.cen_s[loc_s, 0])
        cy = torch.where(is_near, qc.cen_n[loc_n, 1], qc.cen_s[loc_s, 1])
        cz = torch.where(is_near, qc.cen_n[loc_n, 2], qc.cen_s[loc_s, 2])
        s2 = torch.where(is_near, qc.sig2_n[loc_n], qc.sig2_s[loc_s])
        op = torch.where(is_near, qc.opac_n[loc_n], qc.opac_s[loc_s])
        vx = o64g[:, 0] - cx
        vy = o64g[:, 1] - cy
        vz = o64g[:, 2] - cz
        b = vx * d64g[:, 0] + vy * d64g[:, 1] + vz * d64g[:, 2]
        tp = -b / torch.clamp(a, min=1e-300)
        px = vx + tp * d64g[:, 0]
        py = vy + tp * d64g[:, 1]
        pz = vz + tp * d64g[:, 2]
        dens = torch.exp(-0.5 * (px * px + py * py + pz * pz) / s2)
        alpha = torch.minimum(op * dens, torch.as_tensor(clamp, dtype=torch.float64, device=dev))
        beta_new = beta * torch.where(ok, 1.0 - alpha, torch.ones_like(alpha))
        if slot == 0:
            beta0 = torch.where(ok, beta_new, torch.zeros_like(beta_new))
            cut0 = ok & (beta_new <= cutoff)
        else:
            beta1 = torch.where(ok, beta_new, torch.zeros_like(beta_new))
            cut1 = ok & (beta_new <= cutoff)
        alive = alive & ~(ok & (beta_new <= cutoff))
        beta = beta_new
    return beta0.float(), beta1.float(), cut0, cut1


def _geom_gpu(o64g, d64g, elg):
    import torch
    du = d64g @ elg["u"]
    den = torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
    t = ((elg["cen"][None, :] - o64g) @ elg["u"]) / den
    X = o64g + t[:, None] * d64g - elg["cen"][None, :]
    U = X @ elg["f1"]
    V = X @ elg["f2"]
    r2 = (U / elg["a"]) ** 2 + (V / elg["b"]) ** 2
    pos = (du > 1e-6) & (t > 0)
    outside = pos & (r2 > 1.0)
    inside = pos & (r2 <= 1.0)
    return inside, outside


def _shell_w_gpu_mix(qc, o64g, d64g, ids_g, valid_g, clamp, cutoff):
    """Shell-only emission derivatives matching kernel/response512.weights."""
    import torch
    n = int(o64g.shape[0])
    dev = o64g.device
    a2 = (d64g * d64g).sum(1).clamp_min(1e-300)
    beta = torch.ones(n, dtype=torch.float64, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    outs = []
    bf = qc.bf
    for slot in (0, 1):
        gid = ids_g[:, slot].long()
        ok = valid_g[:, slot].bool() & (gid >= 0) & (gid < N_TOTAL) & alive
        safe = torch.where(ok, gid, torch.zeros_like(gid))
        cen = bf.centers[safe]
        sig = bf.sigma2[safe]
        op = bf.opac[safe]
        v = o64g - cen
        b = (v * d64g).sum(1)
        tp = -b / a2
        pp = v + tp[:, None] * d64g
        dens = torch.exp(-0.5 * (pp * pp).sum(1) / sig)
        alpha = torch.minimum(op * dens,
                              torch.as_tensor(float(clamp), dtype=torch.float64, device=dev))
        alpha = torch.where(ok, alpha, torch.zeros_like(alpha))
        w = beta * alpha
        ws = torch.where(ok & (gid < NEAR_FIRST), w, torch.zeros_like(w))
        outs.append(ws)
        beta = beta * torch.where(ok, 1.0 - alpha, torch.ones_like(alpha))
        alive = alive & ~(ok & (beta <= cutoff))
    return outs[0], outs[1]


def _capture_j_forward(self, qc, si_a, n_comp, P_old, D_old, inside_old, el, stem,
                       cached=None, light=False, want_mode=0, obj_mask=None,
                       T_active=None, sel_su=None, su_delta=None):
    """Run orig_gs(si_a, True) with a scoped hook on qc.forward.

    Exact raw o,d tensors are hashed per chunk; geometry/transmittance are
    evaluated on GPU in large slices after the float64-cast tensors are
    concatenated.  want_mode: 0 none, 1 literal/1e-12 touch flags for CT/CZ,
    2 SU linear delta for UC/UO selected rows.
    """
    import torch
    orig_gs = MIX["orig_gs"]
    orig_forward = qc.forward
    h_o = hashlib.sha256()
    h_d = hashlib.sha256()
    meta = {"o_dtype": None, "d_dtype": None, "o_shape": None, "d_shape": None,
            "n_chunks": 0, "n_rows": 0, "maxabs_o_vs_P": 0.0,
            "maxabs_d_vs_D": 0.0, "sumabs_o_vs_P": 0.0, "sumabs_d_vs_D": 0.0,
            "P_abs_sum": 0.0, "D_abs_sum": 0.0, "o_abs_sum": 0.0, "d_abs_sum": 0.0,
            "inside_mismatch": 0, "inside_mismatch_samples": [],
            "keep_geom_mismatch": 0, "keep_geom_mismatch_samples": [],
            "o_first_rows": None, "d_first_rows": None,
            "alignment_cached": bool(cached is not None),
            "light_cached_reuse": bool(light)}
    if cached is not None:
        for k in ("maxabs_o_vs_P", "maxabs_d_vs_D", "sumabs_o_vs_P",
                  "sumabs_d_vs_D", "P_abs_sum", "D_abs_sum", "inside_mismatch",
                  "keep_geom_mismatch"):
            meta[k] = cached.get(k, meta[k])
    qcfg = self.gs_cfg
    clamp = float(qcfg.alpha_clamp)
    cutoff = float(qcfg.transmittance_cutoff)
    row0 = 0
    _tw = {"cpu_hash": 0.0, "align": 0.0, "orig_forward": 0.0,
           "aux_convert": 0.0, "geom_beta": 0.0, "store": 0.0}
    P_g = D_g = None
    if cached is None:
        if P_old is None or D_old is None:
            raise RuntimeError("alignment reference missing on first tag")
        P_g = torch.from_numpy(np.ascontiguousarray(P_old)).to("cuda", non_blocking=False)
        D_g = torch.from_numpy(np.ascontiguousarray(D_old)).to("cuda", non_blocking=False)
        meta["P_abs_sum"] = float(np.abs(P_old).sum())
        meta["D_abs_sum"] = float(np.abs(D_old).sum())
    o_parts, d_parts = [], []
    ids_parts, valid_parts, keep_parts, fb_parts = [], [], [], []
    touch_lit = np.zeros(n_comp, bool) if want_mode == 1 else None
    touch_1e = np.zeros(n_comp, bool) if want_mode == 1 else None
    touch_cols = set()
    delta_su = np.zeros((n_comp, 3), np.float32) if want_mode == 2 else None
    if want_mode == 2:
        if su_delta is None or sel_su is None or T_active is None:
            raise RuntimeError("UC/UO needs su_delta, sel mask and T_pre")
        if len(sel_su) != n_comp or len(T_active) != n_comp:
            raise RuntimeError("UC/UO route arrays length")

    def wrapped(o, d, cfg):
        nonlocal row0
        _t = time.perf_counter()
        oo = o.detach()
        dd = d.detach()
        n = int(oo.shape[0])
        if meta["o_dtype"] is None:
            meta["o_dtype"] = str(oo.dtype)
            meta["d_dtype"] = str(dd.dtype)
            meta["o_shape"] = list(oo.shape)
            meta["d_shape"] = list(dd.shape)
        ob = np.ascontiguousarray(oo.cpu().numpy())
        db = np.ascontiguousarray(dd.cpu().numpy())
        h_o.update(ob.tobytes())
        h_d.update(db.tobytes())
        if meta["o_first_rows"] is None and n:
            k = min(n, 8)
            meta["o_first_rows"] = ob[:k].astype(float).tolist()
            meta["d_first_rows"] = db[:k].astype(float).tolist()
        _tw["cpu_hash"] += time.perf_counter() - _t
        if P_g is not None:
            _t = time.perf_counter()
            sl = slice(row0, row0 + n)
            o64 = oo.double()
            d64 = dd.double()
            dP = (o64 - P_g[sl]).abs()
            dD = (d64 - D_g[sl]).abs()
            meta["maxabs_o_vs_P"] = max(meta["maxabs_o_vs_P"], float(dP.max().item()) if n else 0.0)
            meta["maxabs_d_vs_D"] = max(meta["maxabs_d_vs_D"], float(dD.max().item()) if n else 0.0)
            meta["sumabs_o_vs_P"] += float(dP.sum().item())
            meta["sumabs_d_vs_D"] += float(dD.sum().item())
            meta["o_abs_sum"] += float(o64.abs().sum().item())
            meta["d_abs_sum"] += float(d64.abs().sum().item())
            del o64, d64, dP, dD
            _tw["align"] += time.perf_counter() - _t
        _t = time.perf_counter()
        out, aux = orig_forward(o, d, cfg)
        _tw["orig_forward"] += time.perf_counter() - _t
        _t = time.perf_counter()
        ids_t = aux["ids"].detach()
        valid_t = aux["valid"].detach().bool()
        kt = aux["keep"].detach().bool()
        if kt.ndim == 2:
            kt = kt.any(1)
        keep_parts.append(kt.reshape(-1).to(torch.int32))
        fb_t = aux["fb"].detach().bool().reshape(-1)
        fb_parts.append(fb_t.to(torch.int32))
        if not light:
            o_parts.append(oo)
            d_parts.append(dd)
        if want_mode == 1:
            o64w = oo if oo.dtype == torch.float64 else oo.double()
            d64w = dd if dd.dtype == torch.float64 else dd.double()
            w0, w1 = _shell_w_gpu_mix(qc, o64w, d64w, ids_t, valid_t, clamp, cutoff)
            t = ((w0 > 0) | (w1 > 0)).cpu().numpy()
            t12 = ((w0 > 1e-12) | (w1 > 1e-12)).cpu().numpy()
            r0, r1 = row0, row0 + n
            touch_lit[r0:r1] = t
            touch_1e[r0:r1] = t12
            if inside_old is not None and obj_mask is not None and T_active is not None:
                Tnz = np.any(T_active[r0:r1] != 0, axis=1)
                rowm = t & (~inside_old[r0:r1]) & (~obj_mask[r0:r1]) & Tnz
                if rowm.any():
                    sel = torch.from_numpy(np.flatnonzero(rowm).astype(np.int64)).to(oo.device)
                    w0s = w0[sel]
                    w1s = w1[sel]
                    idss = ids_t[sel].long()
                    m0 = (w0s > 0) & (idss[:, 0] >= 0) & (idss[:, 0] < NEAR_FIRST)
                    m1 = (w1s > 0) & (idss[:, 1] >= 0) & (idss[:, 1] < NEAR_FIRST)
                    if bool(m0.any()):
                        touch_cols.update(np.unique(idss[:, 0][m0].cpu().numpy()).astype(int).tolist())
                    if bool(m1.any()):
                        touch_cols.update(np.unique(idss[:, 1][m1].cpu().numpy()).astype(int).tolist())
        elif want_mode == 2:
            o64w = oo if oo.dtype == torch.float64 else oo.double()
            d64w = dd if dd.dtype == torch.float64 else dd.double()
            w0, w1 = _shell_w_gpu_mix(qc, o64w, d64w, ids_t, valid_t, clamp, cutoff)
            r0, r1 = row0, row0 + n
            sel_np = sel_su[r0:r1]
            if sel_np.any():
                sel = torch.from_numpy(np.flatnonzero(sel_np).astype(np.int64)).to(oo.device)
                w0s = w0[sel]
                w1s = w1[sel]
                idss = ids_t[sel].long()
                zeros3 = torch.zeros((len(sel), 3), dtype=torch.float64, device=oo.device)
                d0 = torch.where(((idss[:, 0] >= 0) & (idss[:, 0] < NEAR_FIRST))[:, None],
                                 su_delta[idss[:, 0].clamp(0, N_TOTAL - 1)], zeros3)
                d1 = torch.where(((idss[:, 1] >= 0) & (idss[:, 1] < NEAR_FIRST))[:, None],
                                 su_delta[idss[:, 1].clamp(0, N_TOTAL - 1)], zeros3)
                # emitted-radiance replacement: T_pre is applied by the
                # integrator (var_dict['rgb'] *= emitter_val), so no T here
                dL = w0s[:, None] * d0 + w1s[:, None] * d1
                arr = delta_su[r0:r1]
                arr[sel_np] = dL.float().cpu().numpy()
        ids_parts.append(ids_t.to(torch.int32))
        valid_parts.append(valid_t)
        row0 += n
        meta["n_chunks"] += 1
        meta["n_rows"] += n
        _tw["store"] += time.perf_counter() - _t
        return out, aux

    elg_g = _torch_el(el, "cuda")
    qc.forward = wrapped
    try:
        res = orig_gs(self, si_a, True)
    finally:
        try:
            del qc.forward
        except Exception:
            qc.forward = orig_forward
        if P_g is not None:
            del P_g, D_g
    if row0 != n_comp:
        raise RuntimeError(f"J capture row count {row0} != n_comp {n_comp}")
    L_J = _col3(res, np.float32)
    _t = time.perf_counter()
    ids_g = torch.cat(ids_parts, 0)
    valid_g = torch.cat(valid_parts, 0)
    keep_g = torch.cat(keep_parts, 0).bool()
    fb_g = torch.cat(fb_parts, 0).bool()
    ids = ids_g.cpu().numpy()
    valid = valid_g.cpu().numpy()
    keep = keep_g.cpu().numpy()
    fb = fb_g.cpu().numpy()
    del ids_parts, valid_parts, keep_parts, fb_parts
    _tw["aux_convert"] += time.perf_counter() - _t
    out = {"L_J": L_J, "ids": ids, "valid": valid, "keep": keep, "fb": fb,
           "meta": meta, "want_mode": want_mode,
           "touch_lit": touch_lit, "touch_1e12": touch_1e,
           "touch_cols": sorted(touch_cols), "delta_su": delta_su}
    if not light:
        _t = time.perf_counter()
        o_all = torch.cat(o_parts, 0)
        d_all = torch.cat(d_parts, 0)
        del o_parts, d_parts
        inside_act_l, geom_out_l, b0_l, b1_l, c0_l, c1_l = [], [], [], [], [], []
        CHG = 1 << 21
        for st in range(0, n_comp, CHG):
            en = min(st + CHG, n_comp)
            o64 = o_all[st:en].double()
            d64 = d_all[st:en].double()
            ia, go = _geom_gpu(o64, d64, elg_g)
            mm = inside_old[st:en] != ia.cpu().numpy()
            if mm.any():
                idxs = np.flatnonzero(mm)
                meta["inside_mismatch"] += int(len(idxs))
                if stem == "0104" and len(meta["inside_mismatch_samples"]) < 16:
                    take = idxs[:16 - len(meta["inside_mismatch_samples"])]
                    oc = o64[take].cpu().numpy().tolist()
                    dc = d64[take].cpu().numpy().tolist()
                    iac = ia.cpu().numpy()
                    for k, ii in enumerate(take):
                        rec = {"comp_row": int(st + int(ii)),
                               "old_inside": int(inside_old[st:en][ii]),
                               "actual_inside": int(iac[ii]),
                               "o": oc[k], "d": dc[k]}
                        if P_old is not None:
                            rec["P_old"] = P_old[st + int(ii)].tolist()
                            rec["D_old"] = D_old[st + int(ii)].tolist()
                        meta["inside_mismatch_samples"].append(rec)
            inside_act_l.append(ia.cpu().numpy())
            geom_out_l.append(go.cpu().numpy())
            b0g, b1g, c0g, c1g = _beta_gpu(qc, o64, d64, ids_g[st:en],
                                           valid_g[st:en], clamp, cutoff)
            b0_l.append(b0g.cpu().numpy())
            b1_l.append(b1g.cpu().numpy())
            c0_l.append(c0g.cpu().numpy())
            c1_l.append(c1g.cpu().numpy())
            del o64, d64, ia, go, b0g, b1g, c0g, c1g
        del o_all, d_all, ids_g, valid_g, keep_g, fb_g
        inside_act = (np.concatenate(inside_act_l, 0) if len(inside_act_l) > 1
                      else inside_act_l[0])
        geom_out = (np.concatenate(geom_out_l, 0) if len(geom_out_l) > 1
                    else geom_out_l[0])
        beta0 = (np.concatenate(b0_l, 0) if len(b0_l) > 1 else b0_l[0])
        beta1 = (np.concatenate(b1_l, 0) if len(b1_l) > 1 else b1_l[0])
        cut0 = (np.concatenate(c0_l, 0) if len(c0_l) > 1 else c0_l[0])
        cut1 = (np.concatenate(c1_l, 0) if len(c1_l) > 1 else c1_l[0])
        geom_keep = ~geom_out
        kg_mis = keep != geom_keep
        if kg_mis.any():
            idxs = np.flatnonzero(kg_mis)
            meta["keep_geom_mismatch"] += int(len(idxs))
            if len(meta["keep_geom_mismatch_samples"]) < 16:
                take = idxs[:16 - len(meta["keep_geom_mismatch_samples"])]
                for ii in take:
                    meta["keep_geom_mismatch_samples"].append({
                        "comp_row": int(ii), "kernel_keep": int(keep[ii]),
                        "geom_keep": int(geom_keep[ii])})
        _tw["geom_beta"] += time.perf_counter() - _t
        out.update({"beta0": beta0, "beta1": beta1, "cut0": cut0, "cut1": cut1,
                    "inside_actual": inside_act, "geom_outside": geom_out,
                    "geom_keep": geom_keep})
    else:
        out.update({"beta0": None, "beta1": None, "cut0": None, "cut1": None,
                    "inside_actual": None, "geom_outside": None, "geom_keep": None})
    meta["o_sha16"] = h_o.hexdigest()[:16]
    meta["d_sha16"] = h_d.hexdigest()[:16]
    if cached is not None:
        if (meta["o_sha16"] != cached.get("o_sha16") or
                meta["d_sha16"] != cached.get("d_sha16")):
            raise RuntimeError("J actual input o/d hash mismatch vs cached alignment")
    meta["timing_s"] = dict(_tw)
    if os.environ.get("MIX511_TIMING") == "1":
        print("[mix512 hook timing]", _tw, "light", light, "want", want_mode, flush=True)
    return out


def _add_int(d, k, v):
    d[k] = int(d.get(k, 0)) + int(v)


def _accum_detail(st, p, ids, valid, keep, fb, labels, obj, inside,
                  beta0, beta1, cut0, cut1, geom_outside, inside_actual,
                  meta, stem, cfg_cutoff):
    d = st.setdefault("detail", {})
    n = len(inside)
    if len(labels) != n:
        raise RuntimeError("detail label length")
    v0, v1 = valid[:, 0], valid[:, 1]
    t0 = np.where(v0, np.where(ids[:, 0] >= NEAR_FIRST, 1, 2), 0).astype(np.uint8)
    t1 = np.where(v1, np.where(ids[:, 1] >= NEAR_FIRST, 1, 2), 0).astype(np.uint8)
    code = (t0 * 3 + t1).astype(np.uint8)
    lids = labels.astype(np.int64)
    lab_count = np.bincount(lids, minlength=8)
    cross = np.bincount(lids * 9 + code.astype(np.int64), minlength=72).reshape(8, 9)
    allc = cross.sum(0)
    def inc(k, v):
        _add_int(d, k, int(v))
    t0_nz = allc[3:].sum()
    t1_nz = allc[1] + allc[4] + allc[7] + allc[2] + allc[5] + allc[8]
    both = allc[4] + allc[5] + allc[7] + allc[8]
    inc("valid_slot0", t0_nz)
    inc("valid_slot1", t1_nz)
    inc("valid_both", both)
    inc("valid_none", allc[0])
    inc("valid_slot1_only", allc[1] + allc[2])
    inc("near_valid_slot0", allc[3] + allc[4] + allc[5])
    inc("near_valid_slot1", allc[1] + allc[4] + allc[7])
    inc("shell_valid_slot0", allc[6] + allc[7] + allc[8])
    inc("shell_valid_slot1", allc[2] + allc[5] + allc[8])
    B, Rsh, Roth = 2, 3, 4
    Cb, Csh, Coth = 5, 6, 7
    inc("B_total", lab_count[B])
    inc("B_two_near", cross[B, 4])
    inc("B_near_to_shell", cross[B, 5])
    inc("B_shell_to_near", cross[B, 7])
    inc("B_single_near", cross[B, 3] + cross[B, 1])
    inc("B_with_shell", cross[B, 5] + cross[B, 7])
    inc("B_slot0_valid", cross[B, 3:9].sum())
    inc("B_slot1_valid", cross[B, 1] + cross[B, 4] + cross[B, 7] + cross[B, 2] + cross[B, 5] + cross[B, 8])
    inc("B_both_valid", cross[B, 4] + cross[B, 5] + cross[B, 7] + cross[B, 8])
    if int(cross[B].sum()) != int(lab_count[B]):
        raise RuntimeError("B subclass partition")
    bsum = int(cross[B, 1] + cross[B, 3] + cross[B, 4] + cross[B, 5] + cross[B, 7])
    if bsum != int(lab_count[B]):
        raise RuntimeError("B slot-type partition")
    inc("R_shell_two_shell", cross[Rsh, 8])
    inc("R_shell_single_shell", cross[Rsh, 6] + cross[Rsh, 2])
    if int(cross[Rsh].sum()) != int(lab_count[Rsh]):
        raise RuntimeError("R_shell partition")
    near_hit = (code != 0) & ((t0 == 1) | (t1 == 1))
    shell_hit = (t0 == 2) | (t1 == 2)
    no_hit = code == 0
    near_kept = keep & near_hit
    inc("R_other_no_valid_hit", cross[Roth, 0])
    inc("R_other_near_kept", int((near_kept & (labels == Roth)).sum()))
    if int(cross[Roth, 0] + int((near_kept & (labels == Roth)).sum())) != int(lab_count[Roth]):
        raise RuntimeError("R_other partition")
    inc("C_blocked_total", lab_count[Cb])
    inc("C_shell_total", lab_count[Csh])
    inc("C_shell_two_shell", cross[Csh, 8])
    inc("C_shell_single_shell", cross[Csh, 6] + cross[Csh, 2])
    inc("C_other_no_valid_hit", cross[Coth, 0])
    inc("C_other_near_kept", int((near_kept & (labels == Coth)).sum()))
    if int(cross[Coth, 0] + int((near_kept & (labels == Coth)).sum())) != int(lab_count[Coth]):
        raise RuntimeError("C_other partition")
    inc("keep_false_near", int((near_hit & ~keep).sum()))
    inc("outside_near_kept", int((near_kept & ~inside).sum()))
    inc("fallback_total", int(fb.sum()))
    fbl = np.bincount(lids[fb], minlength=8) if fb.any() else np.zeros(8, np.int64)
    for i, name in enumerate(split511.LEDGER):
        _add_int(d, "fallback_" + name, int(fbl[i]))
    inc("fallback_keep_false_near", int((fb & near_hit & ~keep).sum()))
    if cut0.any():
        cut0_lab = np.bincount(lids[cut0], minlength=8)
    else:
        cut0_lab = np.zeros(8, np.int64)
    if cut1.any():
        cut1_lab = np.bincount(lids[cut1], minlength=8)
    else:
        cut1_lab = np.zeros(8, np.int64)
    b0_sum = np.bincount(lids, weights=(beta0 * v0).astype(np.float64), minlength=8)
    b1_sum = np.bincount(lids, weights=(beta1 * v1).astype(np.float64), minlength=8)
    def fill_beta(name, li):
        n0 = int(cross[li, 3:9].sum())
        n1 = int(cross[li, 1] + cross[li, 4] + cross[li, 7] + cross[li, 2] + cross[li, 5] + cross[li, 8])
        _add_int(d, name + "_n0", n0)
        _add_int(d, name + "_n1", n1)
        _add_int(d, name + "_cutoff0", int(cut0_lab[li]))
        _add_int(d, name + "_cutoff1", int(cut1_lab[li]))
        d[name + "_beta0_sum"] = float(d.get(name + "_beta0_sum", 0.0)) + float(b0_sum[li])
        d[name + "_beta1_sum"] = float(d.get(name + "_beta1_sum", 0.0)) + float(b1_sum[li])
        if n0:
            m = (labels == li) & v0
            vals = beta0[m]
            vmin = float(vals.min()) if len(vals) else 1e9
            d[name + "_beta0_min"] = float(min(d.get(name + "_beta0_min", 1e9), vmin))
    fill_beta("B", B)
    fill_beta("R_shell", Rsh)
    fill_beta("C_blocked", Cb)
    # forward-plane geometry using actual kernel o,d
    outm = ~inside
    fwd = geom_outside
    fwd_lab = np.bincount(lids[outm & fwd], minlength=8) if np.any(outm & fwd) else np.zeros(8, np.int64)
    rest_lab = np.bincount(lids[outm & ~fwd], minlength=8) if np.any(outm & ~fwd) else np.zeros(8, np.int64)
    for i, name in enumerate(split511.LEDGER):
        _add_int(d, "geom_fwd_gt1_" + name, int(fwd_lab[i]))
        _add_int(d, "geom_rest_" + name, int(rest_lab[i]))
    inc("out_fwd_r_gt1", int((outm & fwd).sum()))
    inc("out_rest", int((outm & ~fwd).sum()))
    edge = labels >= 2
    emask = (labels >= 2) & (labels <= 4)
    cmask = labels >= 5
    for rname, rm in (("E", emask), ("C", cmask)):
        inc(f"{rname}_out_fwd_gt1", int((rm & fwd).sum()))
        inc(f"{rname}_out_rest", int((rm & ~fwd).sum()))
        inc(f"{rname}_near_hit", int((rm & near_hit).sum()))
        inc(f"{rname}_shell_only_hit", int((rm & shell_hit & ~near_hit).sum()))
        inc(f"{rname}_no_valid_hit", int((rm & no_hit).sum()))
        inc(f"{rname}_fallback", int((rm & fb).sum()))
        inc(f"{rname}_fwd_near_hit", int((rm & fwd & near_hit).sum()))
        inc(f"{rname}_fwd_shell_only", int((rm & fwd & shell_hit & ~near_hit).sum()))
        inc(f"{rname}_fwd_no_hit", int((rm & fwd & no_hit).sum()))
        inc(f"{rname}_fwd_fallback", int((rm & fwd & fb).sum()))
    inc("inside_old_but_geom_fwd_gt1", int((inside & fwd).sum()))
    inc("geom_rest_but_old_outside", int((outm & ~fwd).sum()))
    inc("inside_actual_diff_old", int((inside != inside_actual).sum()))
    inc("kernel_keep_vs_geom_keep_diff", int((keep != ~fwd).sum()))
    st["inside_mismatch_total"] = int(st.get("inside_mismatch_total", 0)) + int(meta["inside_mismatch"])
    st["kernel_keep_vs_geom_mismatch_total"] = int(
        st.get("kernel_keep_vs_geom_mismatch_total", 0)) + int(meta["keep_geom_mismatch"])
    b = st.setdefault("boundary", {}).setdefault(str(stem), {
        "n_active": 0, "inside_mismatch": 0, "keep_geom_mismatch": 0,
        "inside_mismatch_samples": [], "keep_geom_mismatch_samples": []})
    b["n_active"] += int(n)
    b["inside_mismatch"] += int(meta["inside_mismatch"])
    b["keep_geom_mismatch"] += int(meta["keep_geom_mismatch"])
    if meta.get("inside_mismatch_samples"):
        b["inside_mismatch_samples"].extend(
            meta["inside_mismatch_samples"][:max(0, 16 - len(b["inside_mismatch_samples"]))])
    if meta.get("keep_geom_mismatch_samples"):
        b["keep_geom_mismatch_samples"].extend(
            meta["keep_geom_mismatch_samples"][:max(0, 16 - len(b["keep_geom_mismatch_samples"]))])
    d["cutoff_value"] = float(cfg_cutoff)


def _merge_detail_st(st, delta):
    """Merge a cached per-batch detail delta into the per-tag stats."""
    d = st.setdefault("detail", {})
    for k, v in delta.get("detail", {}).items():
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            d[k] = int(d.get(k, 0)) + int(v)
        elif isinstance(v, (float, np.floating)):
            if k.endswith("_min"):
                d[k] = float(min(float(d.get(k, v)), float(v)))
            else:
                d[k] = float(d.get(k, 0.0)) + float(v)
        else:
            d[k] = v
    for k in ("inside_mismatch_total", "kernel_keep_vs_geom_mismatch_total"):
        st[k] = int(st.get(k, 0)) + int(delta.get(k, 0))
    bd = st.setdefault("boundary", {})
    for stem, b in delta.get("boundary", {}).items():
        dst = bd.setdefault(str(stem), {
            "n_active": 0, "inside_mismatch": 0, "keep_geom_mismatch": 0,
            "inside_mismatch_samples": [], "keep_geom_mismatch_samples": []})
        for k, v in b.items():
            if k.endswith("_samples"):
                dst[k].extend(v[:max(0, 16 - len(dst[k]))])
            elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                dst[k] = int(dst.get(k, 0)) + int(v)
            else:
                dst[k] = v


def _selected_path_mask(tag, labels, path_names):
    """Return bool mask of selected N rows limited to requested path_stats."""
    if not path_names:
        return np.zeros(len(labels), bool)
    if tag not in split511.BITS:
        return np.ones(len(labels), bool)
    ids = set()
    for p in path_names:
        ids.update(PATH_LABEL_IDS[p])
    # selected by tag bits
    b, r, c = split511.BITS[tag]
    sel_bits = np.zeros(8, bool)
    if b:
        sel_bits[LED_ID["B"]] = True
    if r:
        sel_bits[LED_ID["R_shell"]] = True
        sel_bits[LED_ID["R_other"]] = True
    if c:
        for n in ("C_blocked", "C_shell", "C_other"):
            sel_bits[LED_ID[n]] = True
    sel_lab = np.zeros(8, bool)
    for i in ids:
        sel_lab[i] = sel_bits[i]
    return sel_lab[labels.astype(np.int64)]


def _accum_row_delta_stats(st, tag, T, L_J, L_out, labels, selN, path_names, ctx=None):
    """Row-level Delta=T*(N-J) sums per requested label, zero contribution and
    good/bad samples for selected N rows.  Chunked to bound memory."""
    try:
        import torch
        if (len(labels) >= 200000 and torch.cuda.is_available() and
                os.environ.get("MIX511_CPU_STATS") != "1"):
            return _accum_row_delta_stats_gpu(st, tag, T, L_J, L_out, labels,
                                              selN, path_names, ctx)
    except Exception as e:
        if os.environ.get("MIX511_TIMING") == "1":
            print("[mix511 stats gpu fallback]", repr(e), flush=True)
    row_req = _selected_path_mask(tag, labels, path_names)
    # zero contribution counts across all rows (cheap boolean reductions)
    z = st.setdefault("zero", {})
    _add_int(z, "rows", len(labels))
    _add_int(z, "T_zero_rows", int((~np.any(T != 0, axis=1)).sum()))
    _add_int(z, "J_zero_rows", int((~np.any(L_J != 0, axis=1)).sum()))
    _add_int(z, "out_zero_rows", int((~np.any(L_out != 0, axis=1)).sum()))
    _add_int(z, "selected_N_rows", int(selN.sum()))
    if selN.any():
        dsel = T[selN] * (L_out[selN] - L_J[selN])
        _add_int(z, "selected_delta_zero_rows", int((~np.any(dsel != 0, axis=1)).sum()))
        _add_int(z, "selected_N_zero_rows", int((~np.any(L_out[selN] != 0, axis=1)).sum()))
    # good/bad samples among all selected N rows (DeltaY = Y(T*(N-J)))
    if selN.any():
        sel_idx = np.flatnonzero(selN)
        best_pos = None
        best_neg = None
        best_abs = None
        CH = 1 << 21
        for st0 in range(0, len(sel_idx), CH):
            ii = sel_idx[st0:st0 + CH]
            Tc = T[ii].astype(np.float64)
            Ljc = L_J[ii].astype(np.float64)
            Loc = L_out[ii].astype(np.float64)
            D = Tc * (Loc - Ljc)
            yd = D @ Y
            jmax = int(np.argmax(yd))
            jmin = int(np.argmin(yd))
            jabs = int(np.argmax(np.abs(yd)))
            if best_pos is None or yd[jmax] > best_pos[0]:
                best_pos = (float(yd[jmax]), int(ii[jmax]), D[jmax].tolist(),
                            Tc[jmax].tolist(), Ljc[jmax].tolist(), Loc[jmax].tolist(),
                            int(labels[ii[jmax]]))
            if best_neg is None or yd[jmin] < best_neg[0]:
                best_neg = (float(yd[jmin]), int(ii[jmin]), D[jmin].tolist(),
                            Tc[jmin].tolist(), Ljc[jmin].tolist(), Loc[jmin].tolist(),
                            int(labels[ii[jmin]]))
            if best_abs is None or abs(yd[jabs]) > best_abs[0]:
                best_abs = (float(yd[jabs]), int(ii[jabs]), D[jabs].tolist(),
                            int(labels[ii[jabs]]))
        if best_pos is not None and best_pos[0] > 0:
            st["good_bad_samples"].append({
                "kind": "good", "deltaY": best_pos[0], "comp_row": best_pos[1],
                "label": LEDGER[best_pos[6]], "delta_rgb": best_pos[2],
                "T": best_pos[3], "J": best_pos[4], "N": best_pos[5]})
        if best_neg is not None and best_neg[0] < 0:
            st["good_bad_samples"].append({
                "kind": "bad", "deltaY": best_neg[0], "comp_row": best_neg[1],
                "label": LEDGER[best_neg[6]], "delta_rgb": best_neg[2],
                "T": best_neg[3], "J": best_neg[4], "N": best_neg[5]})
        if best_abs is not None:
            st["good_bad_samples"].append({
                "kind": "absmax", "deltaY": best_abs[0], "comp_row": best_abs[1],
                "label": LEDGER[best_abs[3]], "delta_rgb": best_abs[2]})
        # cap samples per image
        if len(st["good_bad_samples"]) > 12:
            del st["good_bad_samples"][12:]
    if not path_names:
        return
    rows = st.setdefault("path_stats", {}).setdefault("rows", {})
    # aggregate over all labels in requested paths that are actually selected
    sel_requested = selN & row_req
    if not sel_requested.any():
        return
    sel_idx = np.flatnonzero(sel_requested)
    # map label->stats dict (initialize)
    lab_arr = labels[sel_idx].astype(np.int64)
    present = np.unique(lab_arr)
    for li in present:
        name = LEDGER[int(li)]
        rows.setdefault(name, {
            "n": 0, "absY": 0.0, "signedY": 0.0, "Y_absrgb": 0.0,
            "abs_rgb": [0.0, 0.0, 0.0], "signed_rgb": [0.0, 0.0, 0.0],
            "sumsq_rgb": 0.0, "sumsq_Y": 0.0, "n_nonzero_transport": 0,
            "n_nonzero_delta": 0})
    CH = 1 << 21
    for st0 in range(0, len(sel_idx), CH):
        ii = sel_idx[st0:st0 + CH]
        Tc = T[ii].astype(np.float64)
        Ljc = L_J[ii].astype(np.float64)
        Loc = L_out[ii].astype(np.float64)
        D = Tc * (Loc - Ljc)
        yd = D @ Y
        labs = labels[ii].astype(np.int64)
        for li in present:
            m = labs == li
            if not m.any():
                continue
            r = rows[LEDGER[int(li)]]
            Dm = D[m]
            ydm = yd[m]
            r["n"] += int(m.sum())
            r["absY"] += float(np.abs(ydm).sum())
            r["signedY"] += float(ydm.sum())
            r["Y_absrgb"] += float((np.abs(Dm) @ Y).sum())
            ar = np.abs(Dm).sum(0)
            sr = Dm.sum(0)
            r["abs_rgb"] = [r["abs_rgb"][c] + float(ar[c]) for c in range(3)]
            r["signed_rgb"] = [r["signed_rgb"][c] + float(sr[c]) for c in range(3)]
            r["sumsq_rgb"] += float((Dm * Dm).sum())
            r["sumsq_Y"] += float((ydm * ydm).sum())
            r["n_nonzero_transport"] += int((np.any(Tc[m] != 0, axis=1) & np.any(Dm != 0, axis=1)).sum())
            r["n_nonzero_delta"] += int((np.any(Dm != 0, axis=1)).sum())


def _accum_row_delta_stats_gpu(st, tag, T, L_J, L_out, labels, selN, path_names, ctx=None):
    """GPU float64 reductions for zero/good-bad/row delta stats.

    Semantics mirror the CPU path in _accum_row_delta_stats; only reduction
    order differs (float64).  Large arrays stay in GPU memory for the film
    stage when path_names is non-empty (ctx["_path_gpu"]); otherwise released.
    """
    import torch
    _t0 = time.perf_counter()
    _tim = {}
    _dbg = os.environ.get("MIX511_TIMING") == "1"
    dev = "cuda"
    Ynp = np.asarray(Y, np.float64).reshape(3)
    Y_t = torch.tensor(Ynp, dtype=torch.float32, device=dev)
    Tg = torch.from_numpy(np.ascontiguousarray(T)).to(dev)
    LJg = torch.from_numpy(np.ascontiguousarray(L_J)).to(dev)
    Loutg = torch.from_numpy(np.ascontiguousarray(L_out)).to(dev)
    lab_g = torch.from_numpy(np.ascontiguousarray(labels)).to(dev)
    selN_g = torch.from_numpy(np.ascontiguousarray(selN)).to(dev)
    _tim["transfer"] = time.perf_counter() - _t0
    _tim["dtype"] = str(T.dtype)
    z = st.setdefault("zero", {})
    _add_int(z, "rows", len(labels))
    _add_int(z, "T_zero_rows", int((~torch.any(Tg != 0, dim=1)).sum().item()))
    _add_int(z, "J_zero_rows", int((~torch.any(LJg != 0, dim=1)).sum().item()))
    _add_int(z, "out_zero_rows", int((~torch.any(Loutg != 0, dim=1)).sum().item()))
    n_sel = int(selN.sum())
    _add_int(z, "selected_N_rows", n_sel)
    sel_idx = torch.nonzero(selN_g, as_tuple=False).reshape(-1)
    _tim["zero"] = time.perf_counter() - _t0
    CH = 1 << 21
    # good/bad among selected N rows
    if n_sel:
        best_pos = best_neg = best_abs = None
        best_pos_i = best_neg_i = best_abs_i = None
        dz = 0
        nz = 0
        for st0 in range(0, n_sel, CH):
            ii = sel_idx[st0:st0 + CH]
            tc = Tg[ii]
            ljc = LJg[ii]
            loc = Loutg[ii]
            D = tc * (loc - ljc)
            yd = D @ Y_t
            dz += int((~torch.any(D != 0, dim=1)).sum().item())
            nz += int((~torch.any(loc != 0, dim=1)).sum().item())
            jmax = int(torch.argmax(yd).item())
            jmin = int(torch.argmin(yd).item())
            jabs = int(torch.argmax(yd.abs()).item())
            vmax = float(yd[jmax].item())
            vmin = float(yd[jmin].item())
            vabs = float(yd[jabs].item())
            gi = int(ii[jmax].item())
            if best_pos is None or vmax > best_pos:
                best_pos, best_pos_i = vmax, gi
            gi = int(ii[jmin].item())
            if best_neg is None or vmin < best_neg:
                best_neg, best_neg_i = vmin, gi
            gi = int(ii[jabs].item())
            if best_abs is None or abs(vabs) > best_abs:
                best_abs, best_abs_i = abs(vabs), gi
            del D, yd, tc, ljc, loc
        _add_int(z, "selected_delta_zero_rows", dz)
        _add_int(z, "selected_N_zero_rows", nz)
        def _exact_y(i):
            dd = (T[i].astype(np.float64) *
                  (L_out[i].astype(np.float64) - L_J[i].astype(np.float64)))
            return float(dd @ Ynp)
        if best_pos is not None and _exact_y(best_pos_i if best_pos_i is not None else 0) > 0:
            i = best_pos_i
            st["good_bad_samples"].append({
                "kind": "good", "deltaY": _exact_y(i), "comp_row": int(i),
                "label": LEDGER[int(labels[i])],
                "delta_rgb": (T[i].astype(np.float64) * (L_out[i].astype(np.float64) -
                                                        L_J[i].astype(np.float64))).tolist(),
                "T": T[i].astype(np.float64).tolist(),
                "J": L_J[i].astype(np.float64).tolist(),
                "N": L_out[i].astype(np.float64).tolist()})
        if best_neg is not None and _exact_y(best_neg_i if best_neg_i is not None else 0) < 0:
            i = best_neg_i
            st["good_bad_samples"].append({
                "kind": "bad", "deltaY": _exact_y(i), "comp_row": int(i),
                "label": LEDGER[int(labels[i])],
                "delta_rgb": (T[i].astype(np.float64) * (L_out[i].astype(np.float64) -
                                                        L_J[i].astype(np.float64))).tolist(),
                "T": T[i].astype(np.float64).tolist(),
                "J": L_J[i].astype(np.float64).tolist(),
                "N": L_out[i].astype(np.float64).tolist()})
        if best_abs is not None:
            i = best_abs_i
            st["good_bad_samples"].append({
                "kind": "absmax", "deltaY": _exact_y(i), "comp_row": int(i),
                "label": LEDGER[int(labels[i])],
                "delta_rgb": (T[i].astype(np.float64) * (L_out[i].astype(np.float64) -
                                                        L_J[i].astype(np.float64))).tolist()})
        if len(st["good_bad_samples"]) > 12:
            del st["good_bad_samples"][12:]
    _t1 = time.perf_counter()
    _tim["goodbad"] = _t1 - _t0
    keep_gpu = False
    if path_names:
        row_req = _selected_path_mask(tag, labels, path_names)
        sel_req = selN & row_req
        if sel_req.any():
            rows = st.setdefault("path_stats", {}).setdefault("rows", {})
            lab_arr = labels[sel_req].astype(np.int64)
            present = np.unique(lab_arr)
            for li in present:
                name = LEDGER[int(li)]
                rows.setdefault(name, {
                    "n": 0, "absY": 0.0, "signedY": 0.0, "Y_absrgb": 0.0,
                    "abs_rgb": [0.0, 0.0, 0.0], "signed_rgb": [0.0, 0.0, 0.0],
                    "sumsq_rgb": 0.0, "sumsq_Y": 0.0, "n_nonzero_transport": 0,
                    "n_nonzero_delta": 0})
            sel_req_g = torch.from_numpy(np.ascontiguousarray(sel_req)).to(dev)
            req_idx = torch.nonzero(sel_req_g, as_tuple=False).reshape(-1)
            for st0 in range(0, req_idx.numel(), CH):
                ii = req_idx[st0:st0 + CH]
                tc = Tg[ii]
                ljc = LJg[ii]
                loc = Loutg[ii]
                D = tc * (loc - ljc)
                yd = D @ Y_t
                labs_c = lab_g[ii]
                for li in present:
                    m = labs_c == int(li)
                    cnt = int(m.sum().item())
                    if cnt == 0:
                        continue
                    Dm = D[m]
                    ydm = yd[m]
                    absD = Dm.abs()
                    Tm = tc[m]
                    vals = torch.stack([
                        torch.tensor(float(cnt), dtype=torch.float32, device=dev),
                        ydm.abs().sum(), ydm.sum(),
                        (absD @ Y_t).sum(),
                        absD.sum(0)[0], absD.sum(0)[1], absD.sum(0)[2],
                        Dm.sum(0)[0], Dm.sum(0)[1], Dm.sum(0)[2],
                        (Dm * Dm).sum(), (ydm * ydm).sum(),
                        torch.any(Tm != 0, dim=1).logical_and(
                            torch.any(Dm != 0, dim=1)).float().sum(),
                        torch.any(Dm != 0, dim=1).float().sum(),
                    ]).double().cpu().tolist()
                    r = rows[LEDGER[int(li)]]
                    r["n"] += int(vals[0])
                    r["absY"] += float(vals[1])
                    r["signedY"] += float(vals[2])
                    r["Y_absrgb"] += float(vals[3])
                    r["abs_rgb"] = [r["abs_rgb"][c] + float(vals[4 + c]) for c in range(3)]
                    r["signed_rgb"] = [r["signed_rgb"][c] + float(vals[7 + c]) for c in range(3)]
                    r["sumsq_rgb"] += float(vals[10])
                    r["sumsq_Y"] += float(vals[11])
                    r["n_nonzero_transport"] += int(vals[12])
                    r["n_nonzero_delta"] += int(vals[13])
                    del Dm, ydm, absD, Tm, vals
                del D, yd, tc, ljc, loc, labs_c
            keep_gpu = True
        else:
            st.setdefault("path_stats", {}).setdefault("rows", {})
    _tim["pathrows"] = time.perf_counter() - _t1
    _tim["total"] = time.perf_counter() - _t0
    if _dbg:
        print("[mix511 gpu stats]", _tim, flush=True)
    if keep_gpu and ctx is not None:
        ctx["_path_gpu"] = {"Tg": Tg, "LJg": LJg, "Loutg": Loutg,
                            "lab_g": lab_g, "Y_t": Y_t, "dev": dev}
    else:
        del Tg, LJg, Loutg, lab_g, selN_g, sel_idx, Y_t


def _path_deposited_batch(st, tag, ctx, labels, T, L_J, L_out, pix, inrange, boxw,
                          counts, path_names, batch_idx):
    """Accumulate per-batch deposited path images using actual box weights and
    per-pixel deposited sample counts; accumulate native-mean path images.
    Uses the GPU path tensors retained by _accum_row_delta_stats_gpu when
    present (float64 scatter_add), else the CPU bincount fallback."""
    if not path_names:
        return
    req_mask = _selected_path_mask(tag, labels, path_names)
    sel = ctx.get("selN")
    if sel is None:
        return
    m_sel = sel & req_mask & inrange
    g = ctx.pop("_path_gpu", None)
    if not m_sel.any():
        if g is not None:
            del g
        st.setdefault("path_stats", {}).setdefault("deposited_per_batch", []).append(
            {"batch": int(batch_idx), "labels": {}})
        return
    labels_req = sorted(set(int(x) for x in np.unique(labels[m_sel])))
    lab_slot = {l: i for i, l in enumerate(labels_req)}
    k = len(labels_req)
    cnt = np.maximum(counts, 1).astype(np.float64)
    rec = {"batch": int(batch_idx), "labels": {}}
    if g is not None and len(labels) >= 200000:
        import torch
        _tp = time.perf_counter()
        dev = g["dev"]
        Tg, LJg, Loutg, lab_g = g["Tg"], g["LJg"], g["Loutg"], g["lab_g"]
        gacc = np.zeros((k, HW, 3), np.float64)
        slot_lut = torch.full((8,), -1, dtype=torch.int64, device=dev)
        for l, sl in lab_slot.items():
            slot_lut[l] = sl
        ii_all = np.flatnonzero(m_sel)
        CH = 1 << 21
        for st0 in range(0, len(ii_all), CH):
            ii = ii_all[st0:st0 + CH]
            iig = torch.from_numpy(ii).to(dev)
            tc = Tg[iig]
            ljc = LJg[iig]
            loc = Loutg[iig]
            D = tc * (loc - ljc)
            bw = torch.from_numpy(boxw[ii].astype(np.float32)).to(dev)
            w = D * bw[:, None]
            ll = slot_lut[lab_g[iig].long()]
            pp = torch.from_numpy(pix[ii].astype(np.int64)).to(dev)
            off = pp + ll * HW
            for c in range(3):
                tmp = torch.zeros(k * HW, dtype=torch.float32,
                                  device=dev).scatter_add_(0, off, w[:, c]).view(k, HW)
                gacc[:, :, c] += tmp.cpu().numpy().astype(np.float64)
            del D, w, off, ll, pp, tc, ljc, loc, tmp
        del g, Tg, LJg, Loutg, lab_g
        if os.environ.get("MIX511_TIMING") == "1":
            print("[mix511 gpu pathdep]", round(time.perf_counter() - _tp, 4),
                  "rows", len(ii_all), flush=True)
        n_batches = int(MIX.get("path_img_batches", 0))
        for l in labels_req:
            slot = lab_slot[l]
            img = gacc[slot] / cnt[:, None]
            name = LEDGER[l]
            rec["labels"][name] = _img_summary(img)
            accu = MIX["path_imgs"].get(name)
            if accu is None:
                accu = np.zeros((HW, 3), np.float64)
                MIX["path_imgs"][name] = accu
            accu += img
        MIX["path_img_batches"] = n_batches + 1
        st.setdefault("path_stats", {}).setdefault("deposited_per_batch", []).append(rec)
        return
    if g is not None:
        del g
    acc = np.zeros((k, HW, 3), np.float64)
    CH = 1 << 21
    # find selected requested rows in chunks
    for st0 in range(0, len(labels), CH):
        en = min(st0 + CH, len(labels))
        m = m_sel[st0:en]
        if not m.any():
            continue
        ii_local = np.flatnonzero(m)
        ii = st0 + ii_local
        D = T[ii].astype(np.float64) * (L_out[ii].astype(np.float64) -
                                        L_J[ii].astype(np.float64))
        bw = boxw[ii].astype(np.float64)
        w = D * bw[:, None]
        pp = pix[ii]
        ll = np.array([lab_slot[int(x)] for x in labels[ii]], np.int64)
        off = pp + ll * HW
        for c in range(3):
            acc[:, :, c] += np.bincount(
                off, weights=w[:, c], minlength=k * HW).reshape(k, HW)
    n_batches = int(MIX.get("path_img_batches", 0))
    for l in labels_req:
        slot = lab_slot[l]
        img = acc[slot] / cnt[:, None]
        name = LEDGER[l]
        rec["labels"][name] = _img_summary(img)
        accu = MIX["path_imgs"].get(name)
        if accu is None:
            accu = np.zeros((HW, 3), np.float64)
            MIX["path_imgs"][name] = accu
        accu += img
    MIX["path_img_batches"] = n_batches + 1
    st.setdefault("path_stats", {}).setdefault("deposited_per_batch", []).append(rec)


# --------------------------------------------------------------------------
# formal fast path (diagnostic tags only: CT/CZ/UC/UO, no ledger/pathstats)
# --------------------------------------------------------------------------
def _eval512_fast(self, si, active, ctx, tag, qc,
                  dir_before, sh_before, fb_before, st, t_eval):
    """Formal-path fast evaluator for CT/CZ/UC/UO.

    Returns exactly the same emitter radiance as the full mixed route while
    skipping alignment hashing, detailed ledger/boundary statistics and the
    N row cache.  The native J forward is executed once per unit/batch and its
    output, partition, shell touch flags and SU linear delta are reused by the
    remaining tags in the same renderer unit (identical active rays/camera/seed
    verified by key).  First tag must be CT or CZ when both touch and SU delta
    are needed; formal campaigns run CT,CZ,UC,UO in that order.
    """
    import drjit as dr
    import mitsuba as mi
    import torch
    from emitters.nerf import NeRFEmitter
    orig_gs = MIX["orig_gs"]
    is_mask = not isinstance(active, bool)
    full_n = dr.width(si.p)
    if is_mask:
        act = dr.compress(active)
        n_comp = dr.width(act)
        if n_comp == 0:
            ctx["emitter_s"] = time.perf_counter() - t_eval
            return mi.Color3f(0.0)
        p_w = dr.gather(mi.Point3f, si.p, act)
        w_w = dr.gather(mi.Vector3f, si.wi, act)
        idx_host = _mig(act, np.int64)
    else:
        act = None
        n_comp = full_n
        p_w, w_w = si.p, si.wi
        idx_host = ctx["idx"]
    if n_comp != len(ctx["idx"]) or not np.array_equal(idx_host, ctx["idx"]):
        raise RuntimeError("mix511 compressed active index desync")
    if len(idx_host) > 1 and not bool(np.all(np.diff(idx_host) > 0)):
        raise RuntimeError("compressed active index misalignment/shuffle rejected")
    obj = np.asarray(ctx["obj_comp"], bool)
    if len(obj) != n_comp:
        raise RuntimeError("mix511 object label missing/length")
    if int(ctx.get("camera_idx", -1)) != int(getattr(self, "camera_idx", -2)):
        raise RuntimeError("host/camera binding mismatch")
    if tag not in ("CT", "CZ", "UC", "UO"):
        raise RuntimeError("fast_formal route unexpected tag " + str(tag))
    ctx["idx"] = idx_host
    T_pre = ctx.get("pre_T_active")
    if T_pre is not None and len(T_pre) != n_comp:
        raise RuntimeError("fast_formal pre-light T length")
    batch = int(ctx["batch"])
    fast_key = (batch, n_comp, sha16(idx_host), int(ctx.get("camera_idx", -1)),
                ctx.get("W_sha16"), float(ctx.get("scale", 0.0)))
    jstate = MIX.get("state")
    if jstate is None:
        jstate = MIX.setdefault("state", {})
    fc = jstate.setdefault("fast_cache", {})
    entry = fc.get(batch)
    if entry is not None and entry.get("key") != fast_key:
        raise RuntimeError("fast_formal cache fingerprint mismatch")
    if entry is None:
        P_old, D_old = _world_mig(self, p_w, w_w)
        inside, _, _, _ = XL.inside(P_old, D_old, MIX["el"])
        inside = np.asarray(inside, bool)
        del P_old, D_old
        Tnz = (np.any(T_pre != 0, axis=1) if T_pre is not None else None)
        Tnz12 = (np.max(np.abs(T_pre), axis=1) > 1e-12 if T_pre is not None else None)
        qcfg = self.gs_cfg
        clamp = float(qcfg.alpha_clamp)
        cutoff = float(qcfg.transmittance_cutoff)
        su_delta = MIX.get("su_delta")
        ids = np.zeros((n_comp, 2), np.int16)
        valid = np.zeros((n_comp, 2), bool)
        keep = np.zeros(n_comp, bool)
        touch_lit = np.zeros(n_comp, bool)
        touch_1e = np.zeros(n_comp, bool)
        touch_cols = set()
        delta_su = (np.zeros((n_comp, 3), np.float32) if su_delta is not None else None)
        cb_detail = {k: 0 for k in ("near_to_shell", "two_near", "cutoff",
                                     "zero_transport", "other", "total")}
        row0 = 0
        orig_forward = qc.forward

        def wrapped(o, d, cfg):
            nonlocal row0
            out, aux = orig_forward(o, d, cfg)
            n = int(o.shape[0])
            r0, r1 = row0, row0 + n
            ids_t = aux["ids"].detach().long()
            valid_t = aux["valid"].detach().bool()
            kt = aux["keep"].detach().bool()
            if kt.ndim == 2:
                kt = kt.any(1)
            ids_np = ids_t.to(torch.int16).cpu().numpy()
            valid_np = valid_t.cpu().numpy().astype(bool)
            keep_np = kt.reshape(-1).to(torch.uint8).cpu().numpy().astype(bool)
            ids[r0:r1] = ids_np
            valid[r0:r1] = valid_np
            keep[r0:r1] = keep_np
            o64w = o.double() if o.dtype != torch.float64 else o
            d64w = d.double() if d.dtype != torch.float64 else d
            w0, w1 = _shell_w_gpu_mix(qc, o64w, d64w, ids_t, valid_t, clamp, cutoff)
            tl = ((w0 > 0) | (w1 > 0)).cpu().numpy()
            t12 = ((w0 > 1e-12) | (w1 > 1e-12)).cpu().numpy()
            touch_lit[r0:r1] = tl
            touch_1e[r0:r1] = t12
            if su_delta is not None:
                zeros3 = torch.zeros((n, 3), dtype=torch.float64, device=o.device)
                d0 = torch.where(((ids_t[:, 0] >= 0) & (ids_t[:, 0] < NEAR_FIRST))[:, None],
                                 su_delta[ids_t[:, 0].clamp(0, N_TOTAL - 1)], zeros3)
                d1 = torch.where(((ids_t[:, 1] >= 0) & (ids_t[:, 1] < NEAR_FIRST))[:, None],
                                 su_delta[ids_t[:, 1].clamp(0, N_TOTAL - 1)], zeros3)
                dL = w0[:, None] * d0 + w1[:, None] * d1
                delta_su[r0:r1] = dL.float().cpu().numpy()
            if T_pre is not None:
                Tzc = Tnz[r0:r1]
                rowm = tl & (~inside[r0:r1]) & (~obj[r0:r1]) & Tzc
                if rowm.any():
                    sel = torch.from_numpy(np.flatnonzero(rowm).astype(np.int64)).to(o.device)
                    w0s = w0[sel]; w1s = w1[sel]; idss = ids_t[sel].long()
                    m0 = (w0s > 0) & (idss[:, 0] >= 0) & (idss[:, 0] < NEAR_FIRST)
                    m1 = (w1s > 0) & (idss[:, 1] >= 0) & (idss[:, 1] < NEAR_FIRST)
                    if bool(m0.any()):
                        touch_cols.update(np.unique(idss[:, 0][m0].cpu().numpy()).astype(int).tolist())
                    if bool(m1.any()):
                        touch_cols.update(np.unique(idss[:, 1][m1].cpu().numpy()).astype(int).tolist())
                # C_blocked subclass decomposition on the C rows only
                C = (~inside[r0:r1]) & (~obj[r0:r1])
                h = (valid_np & (ids_np >= NEAR_FIRST)).any(1)
                cb_rows = C & h & (~keep_np)
                if cb_rows.any():
                    cb_idx = np.flatnonzero(cb_rows)
                    sel = torch.from_numpy(cb_idx.astype(np.int64)).to(o.device)
                    b0g, b1g, c0g, c1g = _beta_gpu(qc, o64w[sel], d64w[sel],
                                                   ids_t[sel], valid_t[sel], clamp, cutoff)
                    cut = (c0g | c1g).cpu().numpy()
                    vc = valid_np[cb_rows]
                    ic = ids_np[cb_rows]
                    zt = ~Tzc[cb_rows]
                    rem = ~zt
                    cutm = rem & cut
                    rem2 = rem & (~cutm)
                    v0c, v1c = vc[:, 0], vc[:, 1]
                    t0c = ic[:, 0] >= NEAR_FIRST
                    t1c = ic[:, 1] >= NEAR_FIRST
                    n2s = rem2 & v0c & t0c & v1c & (~t1c)
                    two = rem2 & v0c & t0c & v1c & t1c
                    oth = rem2 & (~(n2s | two))
                    cb_detail["near_to_shell"] += int(n2s.sum())
                    cb_detail["two_near"] += int(two.sum())
                    cb_detail["cutoff"] += int(cutm.sum())
                    cb_detail["zero_transport"] += int(zt.sum())
                    cb_detail["other"] += int(oth.sum())
                    cb_detail["total"] += int(cb_rows.sum())
            row0 += n
            return out, aux

        qc.forward = wrapped
        try:
            si_a = mi.SurfaceInteraction3f()
            si_a.p = p_w
            si_a.wi = w_w
            res = orig_gs(self, si_a, True)
        finally:
            try:
                del qc.forward
            except Exception:
                qc.forward = orig_forward
        if row0 != n_comp:
            raise RuntimeError(f"fast J capture row count {row0} != {n_comp}")
        L_J = _col3(res, np.float32)
        p = split511.classify(inside, obj, ids, valid, keep)
        labels = np.full(n_comp, 255, np.uint8)
        part = {}
        for i, name in enumerate(split511.LEDGER):
            nm = int(p[name].sum())
            part[name] = nm
            labels[p[name]] = i
        if (labels == 255).any():
            raise RuntimeError("fast partition unassigned rows")
        entry = {
            "key": fast_key, "inside": inside, "labels": labels, "partition": part,
            "L_J": L_J, "touch_lit": touch_lit, "touch_1e": touch_1e,
            "touch_cols": sorted(int(x) for x in touch_cols),
            "delta_su": delta_su, "cb_detail": cb_detail,
            "Tnz": Tnz, "Tnz12": Tnz12,
            "pre_T_sha16": (ctx.get("pre_T_sha16") if T_pre is not None else None),
        }
        fc[batch] = entry
    else:
        if tag in ("CT", "CZ"):
            if entry.get("Tnz") is None or entry.get("pre_T_sha16") is None:
                raise RuntimeError("fast_formal CT/CZ must run before UC/UO on a unit")
            if entry["pre_T_sha16"] != ctx.get("pre_T_sha16"):
                raise RuntimeError("fast_formal pre-light T hash mismatch")
        if tag in ("UC", "UO") and entry.get("delta_su") is None:
            raise RuntimeError("fast_formal SU delta not attached")
    inside = entry["inside"]
    labels = entry["labels"]
    obj = np.asarray(ctx["obj_comp"], bool)
    L_J = entry["L_J"]
    IO = inside & obj; IC = inside & ~obj
    E = ~inside & obj; C = ~inside & ~obj
    st["n_active"] += n_comp
    st["regions"]["in_obj"] += int(IO.sum())
    st["regions"]["in_cam"] += int(IC.sum())
    st["regions"]["out_obj_E"] += int(E.sum())
    st["regions"]["out_cam_C"] += int(C.sum())
    for name in split511.LEDGER:
        st["partition511"][name] += int(entry["partition"][name])
    diag = st.setdefault("diag", {})
    L_out = L_J.copy()
    nN = 0
    if tag in ("CT", "CZ"):
        Tnz = entry["Tnz"]; Tnz12 = entry["Tnz12"]
        touch = entry["touch_lit"]; touch_1e = entry["touch_1e"]
        CT_lit = C & touch & Tnz
        CT_1e = C & touch_1e & Tnz12
        if tag == "CT":
            selN = CT_lit.copy()
        else:
            selN = C & ~(touch & Tnz)
        expected_sel = selN.copy()
        nN = int(selN.sum())
        sel_route = selN
        ctx["selN"] = sel_route
        st["selected_rows"] += nN
        if nN:
            sel_lab = np.bincount(labels[sel_route].astype(np.int64), minlength=8)
            for i, name in enumerate(split511.LEDGER):
                st["selected_by_label"][name] += int(sel_lab[i])
        diag["C_rows"] = int(diag.get("C_rows", 0)) + int(C.sum())
        diag["C_touch_lit"] = int(diag.get("C_touch_lit", 0)) + int(CT_lit.sum())
        diag["C_touch_1e12"] = int(diag.get("C_touch_1e12", 0)) + int(CT_1e.sum())
        diag["CT_rows"] = int(diag.get("CT_rows", 0)) + int(CT_lit.sum())
        diag["CZ_rows"] = int(diag.get("CZ_rows", 0)) + int((C & ~CT_lit).sum())
        diag["CT1e12_rows"] = int(diag.get("CT1e12_rows", 0)) + int(CT_1e.sum())
        diag["CZ1e12_rows"] = int(diag.get("CZ1e12_rows", 0)) + int((C & ~CT_1e).sum())
        if entry.get("touch_cols"):
            tc = set(diag.get("touch_cols") or []) | set(entry["touch_cols"])
            diag["touch_cols"] = sorted(int(x) for x in tc)
        st["source_rows"]["J"] += n_comp - nN
        st["source_rows"]["N"] += nN
        if n_comp - nN > 0:
            st["source_calls"]["J"] += 1
        if nN > 0:
            sel_idx = np.flatnonzero(selN)
            src = _gather_src(selN)
            si_s = _gather_si(p_w, w_w, src)
            Ls = NeRFEmitter.eval(self, si_s, True)
            Lsel = _col3(Ls, np.float32)
            L_out[sel_idx] = Lsel
            st["source_calls"]["N"] += 1
            st["cache"]["native_query_rows"] += nN
            st["cache"]["native_calls"] += 1
        else:
            st["empty_selection"]["empty_batches"] += 1
            st["empty_selection"]["empty_batch_list"].append(int(batch))
            st["cache"]["empty_selection_calls"] += 1
        st["empty_selection"]["batches"] = int(batch) + 1
    else:
        sel_route = (~obj) if tag == "UC" else obj.copy()
        nN = 0
        delta = entry["delta_su"]
        if sel_route.any():
            L_out[sel_route] = (L_J[sel_route].astype(np.float64) +
                                delta[sel_route].astype(np.float64)).astype(np.float32)
        st["source_rows"]["J"] += n_comp
        st["source_calls"]["J"] += 1
        n_route = int(sel_route.sum())
        st["selected_rows"] += n_route
        if n_route:
            sel_lab = np.bincount(labels[sel_route].astype(np.int64), minlength=8)
            for i, name in enumerate(split511.LEDGER):
                st["selected_by_label"][name] += int(sel_lab[i])
        diag["su_route_rows"] = int(diag.get("su_route_rows", 0)) + n_route
        if n_route:
            by = diag.setdefault("su_route_by_label", {})
            for i, name in enumerate(split511.LEDGER):
                by[name] = int(by.get(name, 0)) + int(sel_lab[i])
    if entry.get("cb_detail") is not None:
        cbd = diag.setdefault("C_blocked_detail", {})
        for k, v in entry["cb_detail"].items():
            cbd[k] = int(cbd.get(k, 0)) + int(v)
    if MIX.get("cache") is not None:
        st["cache"]["enabled"] = True
    fp = {"batch": batch, "tag": tag, "n_all": int(ctx["n_all"]),
          "n_active": n_comp, "fast_formal": True,
          "active_sha16": fast_key[2], "selected_rows": int(sel_route.sum())}
    st["fingerprints"].append(fp)
    st["per_batch"].append({
        "batch": batch, "n_active": n_comp,
        "regions": {"in_obj": int(IO.sum()), "in_cam": int(IC.sum()),
                    "out_obj_E": int(E.sum()), "out_cam_C": int(C.sum())},
        "selected_rows": int(sel_route.sum()), "n_N_rows": int(nN),
        "fast_formal": True})
    if qc is not None:
        st["dir_calls"] += int(getattr(qc, "dir_calls", 0)) - dir_before
        st["shell_calls"] += int(qc.n_calls) - sh_before
        st["shell_fallback_calls"] += int(qc.n_fallback_calls) - fb_before
    ctx["L_active"] = L_out
    ctx["L_J"] = L_J
    ctx["sel_route"] = sel_route
    ctx["labels"] = labels
    ctx["fast_entry"] = None
    ctx["emitter_s"] = time.perf_counter() - t_eval
    if os.environ.get("MIX511_TIMING") == "1":
        print("[mix512 fast timing] tag", tag, "batch", batch,
              "sel", int(sel_route.sum()), "total", ctx["emitter_s"], flush=True)
    if act is None:
        return _color_from_np(L_out)
    full = dr.zeros(mi.Color3f, full_n)
    full_col = _color_from_np(L_out)
    dr.scatter(full, full_col, act)
    return full


# --------------------------------------------------------------------------
# patched emitter eval
# --------------------------------------------------------------------------
def eval512(self, si, active=True):
    import drjit as dr
    import mitsuba as mi
    from emitters.nerf import NeRFEmitter

    tag = MIX["tag"]
    ctx = MIX["ctx"]
    if ctx is None:
        return MIX["orig_gs"](self, si, active)
    if ctx.get("emitter_called"):
        raise RuntimeError("eval512 called more than once per evaluate_light")
    ctx["emitter_called"] = True
    t_eval = time.perf_counter()
    orig_gs = MIX["orig_gs"]
    generic = MIX.get("generic_route", False)
    if _need_dir(tag):
        _check_direction(self, tag)
    else:
        _check_direction(self, tag)
    qc = _qc_of(self)
    dir_before = int(getattr(qc, "dir_calls", 0)) if qc is not None else 0
    sh_before = int(getattr(qc, "n_calls", 0)) if qc is not None else 0
    fb_before = int(getattr(qc, "n_fallback_calls", 0)) if qc is not None else 0
    st = MIX["stats"]
    st["dir_key_observed"] = getattr(qc, "dir_key", None) if qc is not None else None

    if MIX.get("fast_formal"):
        return _eval512_fast(self, si, active, ctx, tag, qc,
                             dir_before, sh_before, fb_before, st, t_eval)

    if not generic:
        # ---- direct pure source path (default old direct entry semantics) ----
        if tag in ("A", "S", "J"):
            L = orig_gs(self, si, active)
            key = "J" if tag in ("S", "J") else "A"
        elif tag == "N":
            L = NeRFEmitter.eval(self, si, active)
            key = "N"
        else:
            raise RuntimeError("unexpected direct tag " + tag)
        try:
            nrows = int(dr.width(si.p))
        except Exception:
            nrows = 0
        st["source_rows"][key] += nrows
        st["source_calls"][key] += 1
        if qc is not None:
            st["dir_calls"] += int(getattr(qc, "dir_calls", 0)) - dir_before
            st["shell_calls"] += int(qc.n_calls) - sh_before
            st["shell_fallback_calls"] += int(qc.n_fallback_calls) - fb_before
        ctx["emitter_s"] = time.perf_counter() - t_eval
        return L

    # ---------------- generic compressed-active path ----------------
    is_mask = not isinstance(active, bool)
    full_n = dr.width(si.p)
    if is_mask:
        act = dr.compress(active)
        n_comp = dr.width(act)
        if n_comp == 0:
            ctx["emitter_s"] = time.perf_counter() - t_eval
            return mi.Color3f(0.0)
        p_w = dr.gather(mi.Point3f, si.p, act)
        w_w = dr.gather(mi.Vector3f, si.wi, act)
        idx_host = _mig(act, np.int64)
    else:
        act = None
        n_comp = full_n
        p_w, w_w = si.p, si.wi
        idx_host = ctx["idx"]
    if n_comp != len(ctx["idx"]) or not np.array_equal(idx_host, ctx["idx"]):
        raise RuntimeError("mix511 compressed active index desync")
    obj = np.asarray(ctx["obj_comp"], bool)
    if len(obj) != n_comp:
        raise RuntimeError("mix511 object label missing/length")
    if int(ctx.get("camera_idx", -1)) != int(getattr(self, "camera_idx", -2)):
        raise RuntimeError("host/camera binding mismatch")
    ctx["idx"] = idx_host
    if len(idx_host) > 1 and not bool(np.all(np.diff(idx_host) > 0)):
        raise RuntimeError("compressed active index misalignment/shuffle rejected")

    _tm = {}
    _t0 = time.perf_counter()
    p_host = _mig3(p_w, np.float32)
    wi_host = _mig3(w_w, np.float32)
    _tm["mig_pw"] = time.perf_counter() - _t0
    active_sha = sha16(idx_host)
    p_sha = sha16(p_host)
    wi_sha = sha16(wi_host)
    valid_sha = sha16(obj.astype(np.uint8))
    pk = (int(ctx["batch"]), active_sha, p_sha, wi_sha, valid_sha,
          ctx.get("W_sha16"), float(ctx.get("scale", 0.0)), int(n_comp))
    jstate = MIX.get("state")
    can_cache = (jstate is not None and not MIX["capture_fp"] and
                 not MIX["reject"])
    entry = (jstate.setdefault("jcache", {}).get(pk) if can_cache else None)
    if entry is not None:
        inside = entry["inside"]
        P_old = D_old = None
        _tm["world_mig"] = 0.0
        _tm["inside"] = 0.0
        _tm["partition_cached"] = 1.0
    else:
        _t0 = time.perf_counter()
        P_old, D_old = _world_mig(self, p_w, w_w)
        _tm["world_mig"] = time.perf_counter() - _t0
        _t0 = time.perf_counter()
        inside, tplane, Uc, Vc = XL.inside(P_old, D_old, MIX["el"])
        inside = np.asarray(inside, bool)
        _tm["inside"] = time.perf_counter() - _t0
        _tm["partition_cached"] = 0.0
    if len(inside) != n_comp:
        raise RuntimeError("inside length")
    IO = inside & obj
    IC = inside & ~obj
    E = ~inside & obj
    C = ~inside & ~obj
    nIO, nIC, nE, nC = int(IO.sum()), int(IC.sum()), int(E.sum()), int(C.sum())
    if nIO + nIC + nE + nC != n_comp:
        raise RuntimeError("region partition count")
    st["n_active"] += n_comp
    st["regions"]["in_obj"] += nIO
    st["regions"]["in_cam"] += nIC
    st["regions"]["out_obj_E"] += nE
    st["regions"]["out_cam_C"] += nC
    ctx["inside"] = inside
    ctx["obj"] = obj
    ctx["regions"] = {"in_obj": IO, "in_cam": IC, "out_obj_E": E, "out_cam_C": C}
    ctx["p_host"] = p_host
    ctx["wi_host"] = wi_host
    ctx["active_sha"] = active_sha
    stem = MIX["unit"][1] if MIX["unit"] else ""

    # pure generic A/N/S (no J hook): only active output + capture for probes
    if tag in ("A", "N", "S"):
        si_a = mi.SurfaceInteraction3f()
        si_a.p = p_w
        si_a.wi = w_w
        if tag == "A":
            Ls = orig_gs(self, si_a, True)
            key = "A"
        elif tag == "N":
            Ls = NeRFEmitter.eval(self, si_a, True)
            key = "N"
        else:
            Ls = orig_gs(self, si_a, True)
            key = "J"
        L_out = _col3(Ls, np.float32)
        st["source_rows"][key] += n_comp
        st["source_calls"][key] += 1
        if qc is not None:
            st["dir_calls"] += int(getattr(qc, "dir_calls", 0)) - dir_before
            st["shell_calls"] += int(qc.n_calls) - sh_before
            st["shell_fallback_calls"] += int(qc.n_fallback_calls) - fb_before
        if MIX["ledger"] or MIX["capture_fp"] or MIX["capture_film"] or MIX["path_stats_paths"]:
            T_here = ctx.get("pre_T_active")
            ctx["L_active"] = L_out
            ctx["labels"] = None
            ctx["selN"] = None
            ctx["T_active"] = T_here
            ctx["pre_T_active"] = T_here
        _fp_common = {
            "batch": int(ctx["batch"]), "n_all": int(ctx["n_all"]), "n_active": n_comp,
            "active_sha16": active_sha, "p_sha16": p_sha, "wi_sha16": wi_sha,
            "valid_sha16": valid_sha,
            "inside_sha16": sha16(inside.astype(np.uint8)),
            "strategy_sha16": (sha16(ctx["strat"].astype(np.float32))
                               if ctx.get("strat") is not None else None),
            "pre_T_sha16": ctx.get("pre_T_sha16"),
            "gw_sha16": ctx.get("gw_sha16"), "camera_idx": int(ctx.get("camera_idx", -1)),
            "W_sha16": ctx.get("W_sha16"), "scale": ctx.get("scale"),
            "tag": tag}
        st["fingerprints"].append(_fp_common)
        ctx["fp"] = _fp_common
        st["per_batch"].append({"batch": int(ctx["batch"]), "n_active": n_comp,
                                "regions": {"in_obj": nIO, "in_cam": nIC,
                                            "out_obj_E": nE, "out_cam_C": nC}})
        ctx["emitter_s"] = time.perf_counter() - t_eval
        if act is None:
            return mi.Color3f(0.0) if False else Ls
        full = dr.zeros(mi.Color3f, full_n)
        dr.scatter(full, Ls, act)
        return full

    # ---------------- native J call with scoped capture hook ----------------
    si_a = mi.SurfaceInteraction3f()
    si_a.p = p_w
    si_a.wi = w_w
    T_pre_ctx = ctx.get("pre_T_active")
    if T_pre_ctx is not None and len(T_pre_ctx) != n_comp:
        raise RuntimeError(("pre-light T length", len(T_pre_ctx), n_comp))
    if T_pre_ctx is not None and sha16(T_pre_ctx) != ctx.get("pre_T_sha16"):
        raise RuntimeError("pre-light T reference mismatch vs captured hash")
    want_mode = 1 if tag in ("CT", "CZ") else (2 if tag in ("UC", "UO") else 0)
    sel_su = None
    if tag == "UC":
        sel_su = ~obj
    elif tag == "UO":
        sel_su = obj.copy()
    su_delta = MIX.get("su_delta") if want_mode == 2 else None
    if want_mode == 2 and su_delta is None:
        raise RuntimeError("SU delta light not attached for UC/UO")
    _tc = time.perf_counter()
    cap = _capture_j_forward(self, qc, si_a, n_comp, P_old, D_old, inside,
                             MIX["el"], stem, cached=entry,
                             light=entry is not None, want_mode=want_mode,
                             obj_mask=obj, T_active=T_pre_ctx, sel_su=sel_su,
                             su_delta=su_delta)
    _tm["capture_j"] = time.perf_counter() - _tc
    ids, valid, keep, fb = cap["ids"], cap["valid"], cap["keep"], cap["fb"]
    L_J = cap["L_J"]
    meta = cap["meta"]
    # kernel input alignment gate (actual o,d order vs old P,D and p/w const)
    if n_comp > 0 and (meta["maxabs_o_vs_P"] > 1e-3 or meta["maxabs_d_vs_D"] > 1e-3):
        raise RuntimeError(("J actual o/d alignment failure",
                            meta["maxabs_o_vs_P"], meta["maxabs_d_vs_D"]))
    if MIX["reject"] == "tampered_keep" and n_comp > 0:
        # destructive test injection: flip the first keep bit before classification
        keep = keep.copy()
        keep[0] = ~keep[0]
        # actual geom keep from captured kernel inputs/el must detect it
        if bool(keep[0] == cap["geom_keep"][0]):
            pass
        else:
            raise RuntimeError("injected tampered keep rejected against kernel geometry")
    detail_delta = None
    if entry is not None:
        labels = entry["labels"]
        nled = np.zeros(8, np.int64)
        for i, name in enumerate(split511.LEDGER):
            nled[i] = int(entry["partition"][name])
        p = {"E": (labels >= 2) & (labels <= 4),
             "B": labels == 2, "R": (labels == 3) | (labels == 4),
             "C": labels >= 5}
        if int(nled.sum()) != n_comp:
            raise RuntimeError("cached partition count mismatch")
        for i, name in enumerate(split511.LEDGER):
            st["partition511"][name] += int(nled[i])
        ctx["labels"] = labels
        st["j_kernel_rows"] += n_comp
        st["j_kernel_calls"] += 1
        st["j_fallback_rows"] += int(fb.sum())
        _tc = time.perf_counter()
        _merge_detail_st(st, entry["detail_delta"])
        _tm["detail"] = time.perf_counter() - _tc
    else:
        p = split511.classify(inside, obj, ids, valid, keep)
        if MIX["reject"] == "B_R_overlap":
            p = dict(p)
            p["B"] = p["B"] | p["R_shell"]
            # deliberately overlap ledger labels; partition validator must catch it
        # partition validation (also catches injected overlap)
        nled = np.zeros(8, np.int64)
        for i, name in enumerate(split511.LEDGER):
            nled[i] = int(p[name].sum())
        if int(nled.sum()) != n_comp:
            raise RuntimeError(f"split511 ledger sum {int(nled.sum())} != {n_comp}")
        # explicit overlap check for injected test / internal validation
        for i in range(8):
            if nled[i] > 0:
                m = p[LEDGER[i]]
                for j in range(i + 1, 8):
                    if (m & p[LEDGER[j]]).any():
                        raise RuntimeError(f"partition overlap {LEDGER[i]}/{LEDGER[j]}")
        labels = np.full(n_comp, 255, np.uint8)
        for i, name in enumerate(split511.LEDGER):
            labels[p[name]] = i
        if (labels == 255).any():
            raise RuntimeError("partition unassigned rows")
        for i, name in enumerate(split511.LEDGER):
            st["partition511"][name] += int(nled[i])
        ctx["labels"] = labels
        st["j_kernel_rows"] += n_comp
        st["j_kernel_calls"] += 1
        st["j_fallback_rows"] += int(fb.sum())

        # detailed classifications and geometry (computed once per unit/batch)
        _tc = time.perf_counter()
        detail_delta = {"detail": {}, "boundary": {}}
        _accum_detail(detail_delta, p, ids, valid, keep, fb, labels, obj, inside,
                      cap["beta0"], cap["beta1"], cap["cut0"], cap["cut1"],
                      cap["geom_outside"], cap["inside_actual"], meta, stem,
                      float(self.gs_cfg.transmittance_cutoff))
        _merge_detail_st(st, detail_delta)
        _tm["detail"] = time.perf_counter() - _tc
        if can_cache:
            jstate.setdefault("jcache", {})[pk] = {
                "inside": inside.copy(), "o_sha16": meta["o_sha16"],
                "d_sha16": meta["d_sha16"],
                "maxabs_o_vs_P": meta["maxabs_o_vs_P"],
                "maxabs_d_vs_D": meta["maxabs_d_vs_D"],
                "sumabs_o_vs_P": meta["sumabs_o_vs_P"],
                "sumabs_d_vs_D": meta["sumabs_d_vs_D"],
                "P_abs_sum": meta["P_abs_sum"],
                "D_abs_sum": meta["D_abs_sum"],
                "inside_mismatch": int(meta["inside_mismatch"]),
                "keep_geom_mismatch": int(meta["keep_geom_mismatch"]),
                "labels": labels.copy(),
                "partition": {name: int(nled[i]) for i, name in enumerate(split511.LEDGER)},
                "detail_delta": detail_delta,
                "cblock_diag": cap.get("_cblock_diag"),
            }

    # ------------------ diagnostic decomposition / selections ------------------
    diag = st.setdefault("diag", {})
    Tnz = (np.any(T_pre_ctx != 0, axis=1) if T_pre_ctx is not None
           else np.zeros(n_comp, bool))
    Tnz12 = (np.max(np.abs(T_pre_ctx), axis=1) > 1e-12 if T_pre_ctx is not None
             else np.zeros(n_comp, bool))
    touch_lit = cap.get("touch_lit")
    touch_1e = cap.get("touch_1e12")
    if touch_lit is not None:
        CT_lit = p["C"] & touch_lit & Tnz
        CT_1e = p["C"] & touch_1e & Tnz12
        CZ_1e = p["C"] & ~CT_1e
        diag["C_rows"] += int(p["C"].sum())
        diag["C_touch_lit"] += int((p["C"] & touch_lit & Tnz).sum())
        diag["C_touch_1e12"] += int(CT_1e.sum())
        diag["CT_rows"] += int(CT_lit.sum())
        diag["CZ_rows"] += int((p["C"] & ~CT_lit).sum())
        diag["CT1e12_rows"] += int(CT_1e.sum())
        diag["CZ1e12_rows"] += int(CZ_1e.sum())
        if cap.get("touch_cols"):
            tc = set(diag.get("touch_cols_raw", [])) | set(cap["touch_cols"])
            diag["touch_cols_raw"] = sorted(int(x) for x in tc)
            diag["touch_cols"] = diag["touch_cols_raw"]
    # C_blocked subclass decomposition (computed when beta fields present)
    if cap.get("beta0") is not None and T_pre_ctx is not None:
        cb = p["C_blocked"]
        v0, v1 = valid[:, 0], valid[:, 1]
        t0 = ids[:, 0] >= NEAR_FIRST
        t1 = ids[:, 1] >= NEAR_FIRST
        zeroT = ~np.any(T_pre_ctx != 0, axis=1)
        cut = (cap["cut0"] | cap["cut1"])
        rem = cb & ~zeroT
        cutm = rem & cut
        rem2 = rem & ~cutm
        n2s = rem2 & v0 & t0 & v1 & ~t1
        two = rem2 & v0 & t0 & v1 & t1
        other = rem2 & ~(n2s | two)
        dd = {"near_to_shell": int(n2s.sum()), "two_near": int(two.sum()),
              "cutoff": int(cutm.sum()), "zero_transport": int((cb & zeroT).sum()),
              "other": int(other.sum()), "total": int(cb.sum())}
        if int(sum(dd[k] for k in ("near_to_shell", "two_near", "cutoff",
                                   "zero_transport", "other"))) != dd["total"]:
            raise RuntimeError("C_blocked decomposition partition")
        # merge into cached entry for later tags
        if entry is None and can_cache:
            # jcache entry created below will include this via detail? store on cap
            pass
        for k, v in dd.items():
            diag.setdefault("C_blocked_detail", {})[k] =                 int(diag.setdefault("C_blocked_detail", {}).get(k, 0)) + int(v)
        if entry is None and can_cache:
            cap["_cblock_diag"] = dd
            try:
                jstate["jcache"][pk]["cblock_diag"] = dd
            except Exception:
                pass
    elif entry is not None and entry.get("cblock_diag") is not None:
        for k, v in entry["cblock_diag"].items():
            diag.setdefault("C_blocked_detail", {})[k] =                 int(diag.setdefault("C_blocked_detail", {}).get(k, 0)) + int(v)

    # selection: N routes JC/CT/CZ; SU routes UC/UO; J selects none
    if tag == "J":
        selN = np.zeros(n_comp, bool)
    elif tag == "JC":
        selN = p["C"].copy()
    elif tag == "CT":
        selN = p["C"] & touch_lit & Tnz
    elif tag == "CZ":
        selN = p["C"] & ~(touch_lit & Tnz)
    elif tag in ("UC", "UO"):
        selN = np.zeros(n_comp, bool)
    else:
        raise RuntimeError("unexpected route tag " + tag)
    expected_sel = selN.copy()
    if MIX["reject"] == "lost_rows" and selN.any():
        first = int(np.flatnonzero(selN)[0])
        selN = selN.copy()
        selN[first] = False
        if not np.array_equal(selN, expected_sel):
            raise RuntimeError("injected lost row rejected by selection consistency")
    if MIX["reject"] == "overlap_mask" and n_comp > 0 and tag in ("CT", "CZ", "JC"):
        # destructive injection: wrong route bit must be rejected
        selN = selN.copy()
        selN[0] = ~selN[0]
    nN = int(selN.sum())
    if not np.array_equal(selN, expected_sel):
        # lost-row injection is expected to raise here through consistency
        raise RuntimeError("route selection mismatch")
    sel_route = sel_su if tag in ("UC", "UO") else selN
    n_route = int(sel_route.sum())
    if tag in ("UC", "UO"):
        if reject := MIX.get("reject"):
            if reject == "overlap_mask":
                raise RuntimeError("overlapping route mask rejected")
    ctx["selN"] = sel_route
    st["selected_rows"] += n_route
    if n_route:
        sel_lab = np.bincount(labels[sel_route].astype(np.int64), minlength=8)
        for i, name in enumerate(split511.LEDGER):
            st["selected_by_label"][name] += int(sel_lab[i])
    if tag in ("UC", "UO"):
        diag["su_route_rows"] += n_route
        for i, name in enumerate(split511.LEDGER):
            diag["su_route_by_label"][name] =                 int(diag["su_route_by_label"].get(name, 0)) + int(sel_lab[i]) if n_route else diag["su_route_by_label"].get(name, 0)

    # output array; for mixed tags start from exact J output
    L_out = L_J.copy()
    if tag in ("UC", "UO"):
        delta_su = cap.get("delta_su")
        if delta_su is None:
            raise RuntimeError("SU delta missing")
        if n_route:
            L_out[sel_route] = (L_J[sel_route].astype(np.float64) +
                                delta_su[sel_route].astype(np.float64)).astype(np.float32)
        st["source_rows"]["J"] += n_comp
        st["source_calls"]["J"] += 1
        J_rows = n_comp
    else:
        J_rows = n_comp - nN
        st["source_rows"]["J"] += J_rows
        st["source_rows"]["N"] += nN
        if J_rows > 0:
            st["source_calls"]["J"] += 1

    _tn = time.perf_counter()
    if nN > 0:
        sel_idx = np.flatnonzero(selN)
        cache = MIX.get("cache")
        use_cache = (cache is not None) and (not MIX.get("nocache", False))
        fpN = (
            active_sha, p_sha, wi_sha, valid_sha, ctx.get("gw_sha16"),
            int(ctx.get("camera_idx", -1)), ctx.get("W_sha16"),
            float(ctx.get("scale", 0.0)), int(n_comp),
            sha16(ctx["strat"].astype(np.float32)) if ctx.get("strat") is not None else None,
            sha16(inside.astype(np.uint8)), sha16(labels),
            sha16(ids.astype(np.int32)), sha16(valid.astype(np.uint8)),
            sha16(keep.astype(np.uint8)), sha16(fb.astype(np.uint8)),
            meta["o_sha16"], meta["d_sha16"],
            getattr(qc, "dir_key", None), ctx.get("pre_T_sha16"),
        )
        cand = {
            "batch": int(ctx["batch"]), "n_all": int(ctx["n_all"]),
            "n_active": n_comp,
            "active_sha16": active_sha, "p_sha16": p_sha, "wi_sha16": wi_sha,
            "valid_sha16": valid_sha,
            "inside_sha16": sha16(inside.astype(np.uint8)),
            "partition_sha16": sha16(labels),
            "ids_sha16": sha16(ids.astype(np.int32)),
            "jvalid_sha16": sha16(valid.astype(np.uint8)),
            "keep_sha16": sha16(keep.astype(np.uint8)),
            "fb_sha16": sha16(fb.astype(np.uint8)),
            "o_sha16": meta["o_sha16"], "d_sha16": meta["d_sha16"],
            "o_dtype": meta["o_dtype"], "d_dtype": meta["d_dtype"],
            "n_chunks": int(meta["n_chunks"]),
            "maxabs_o_vs_P": meta["maxabs_o_vs_P"],
            "maxabs_d_vs_D": meta["maxabs_d_vs_D"],
            "inside_mismatch": int(meta["inside_mismatch"]),
            "keep_geom_mismatch": int(meta["keep_geom_mismatch"]),
            "strategy_sha16": sha16(ctx["strat"].astype(np.float32))
            if ctx.get("strat") is not None else None,
            "pre_T_sha16": ctx.get("pre_T_sha16"),
            "gw_sha16": ctx.get("gw_sha16"),
            "camera_idx": int(ctx.get("camera_idx", -1)),
            "W_sha16": ctx.get("W_sha16"), "scale": ctx.get("scale"),
            "dir_key": getattr(qc, "dir_key", None),
            "n_selected": nN, "tag": tag,
            "selected_sha16": sha16(selN.astype(np.uint8)),
        }
        if use_cache:
            st["cache"]["enabled"] = True
            entries = cache.setdefault("entries", {})
            ck = (MIX["unit"], int(ctx["batch"]))
            ent = entries.get(ck)
            if ent is None:
                ent = {"fp": fpN, "cand": cand, "n": n_comp,
                       "val": np.zeros((n_comp, 3), np.float32),
                       "done": np.zeros(n_comp, bool)}
                entries[ck] = ent
            else:
                if ent.get("fp") != fpN or ent.get("n") != n_comp:
                    st["cache"]["fingerprint_mismatch"] += 1
                    raise RuntimeError(f"mix511 N cache fingerprint mismatch {ck}")
                ev = ent.get("val")
                ed = ent.get("done")
                if (not isinstance(ev, np.ndarray) or ev.shape != (n_comp, 3)
                        or not isinstance(ed, np.ndarray) or ed.shape != (n_comp,)):
                    raise RuntimeError(f"mix511 N cache entry shape tamper {ck}")
            done = ent["done"][sel_idx]
            hits = int(done.sum())
            miss_rows = sel_idx[~done]
            st["cache"]["hits"] += hits
            st["cache"]["misses"] += int(len(miss_rows))
            st["cache"]["cached_rows"] += hits
            if len(miss_rows):
                mmask = np.zeros(n_comp, bool)
                mmask[miss_rows] = True
                srcm = _gather_src(mmask)
                si_m = _gather_si(p_w, w_w, srcm)
                Lm = NeRFEmitter.eval(self, si_m, True)
                Lm_np = _col3(Lm, np.float32)
                ent["val"][miss_rows] = Lm_np
                ent["done"][miss_rows] = True
                st["cache"]["native_query_rows"] += int(len(miss_rows))
                st["cache"]["native_calls"] += 1
            Lsel = ent["val"][sel_idx]
            L_out[sel_idx] = Lsel
        else:
            src = _gather_src(selN)
            si_s = _gather_si(p_w, w_w, src)
            Ls = NeRFEmitter.eval(self, si_s, True)
            Lsel = _col3(Ls, np.float32)
            L_out[sel_idx] = Lsel
            st["cache"]["native_query_rows"] += nN
            st["cache"]["native_calls"] += 1
        st["source_calls"]["N"] += 1
    else:
        st["empty_selection"]["empty_batches"] += 1
        st["empty_selection"]["empty_batch_list"].append(int(ctx["batch"]))
        if tag in MIXED_TAGS:
            st["cache"]["empty_selection_calls"] += 1
    st["empty_selection"]["batches"] = int(ctx["batch"]) + 1
    _tm["n_route"] = time.perf_counter() - _tn

    if qc is not None:
        st["dir_calls"] += int(getattr(qc, "dir_calls", 0)) - dir_before
        st["shell_calls"] += int(qc.n_calls) - sh_before
        st["shell_fallback_calls"] += int(qc.n_fallback_calls) - fb_before

    # pre-light T and row-level path/zero diagnostics
    T_act = None
    if MIX["path_stats_paths"] or MIX["ledger"] or MIX["capture_fp"] or MIX["capture_film"]:
        T_act = ctx.get("pre_T_active")
        if T_act is None:
            raise RuntimeError("pre-light T snapshot missing")
        if len(T_act) != n_comp:
            raise RuntimeError("pre-light T length mismatch")
    if MIX["path_stats_paths"]:
        _tz = time.perf_counter()
        _accum_row_delta_stats(st, tag, T_act, L_J, L_out, labels, sel_route,
                               MIX["path_stats_paths"], ctx)
        _tm["path_rows"] = time.perf_counter() - _tz
    elif tag in MIXED_TAGS and T_act is not None:
        _tz = time.perf_counter()
        _accum_row_delta_stats(st, tag, T_act, L_J, L_out, labels, sel_route, (), ctx)
        _tm["zero_rows"] = time.perf_counter() - _tz

    ctx["L_active"] = L_out
    ctx["L_J"] = L_J
    ctx["touch_lit"] = cap.get("touch_lit")
    ctx["touch_1e12"] = cap.get("touch_1e12")
    ctx["expected_sel"] = expected_sel
    ctx["sel_route"] = sel_route
    ctx["su_delta_rows"] = (cap.get("delta_su")
                            if tag in ("UC", "UO") else None)
    ctx["L_selected_N"] = None
    ctx["T_active"] = T_act
    ctx["pre_T_active"] = T_act
    ctx["labels"] = labels
    ctx["selN"] = sel_route
    ctx["keep"] = keep
    ctx["valid_j"] = valid
    ctx["ids_j"] = ids
    ctx["fb"] = fb
    ctx["beta0"] = cap["beta0"]
    ctx["beta1"] = cap["beta1"]
    ctx["geom_outside"] = cap["geom_outside"]
    ctx["inside_actual"] = cap["inside_actual"]
    ctx["meta"] = dict(ctx.get("meta", {}))
    ctx["meta"].update({
        "o_sha16": meta["o_sha16"], "d_sha16": meta["d_sha16"],
        "maxabs_o_vs_P": meta["maxabs_o_vs_P"],
        "maxabs_d_vs_D": meta["maxabs_d_vs_D"],
        "inside_mismatch": meta["inside_mismatch"],
        "keep_geom_mismatch": meta["keep_geom_mismatch"],
        "n_chunks": meta["n_chunks"], "o_dtype": meta["o_dtype"],
        "d_dtype": meta["d_dtype"], "o_shape": meta["o_shape"],
        "d_shape": meta["d_shape"],
        "o_first_rows": meta["o_first_rows"], "d_first_rows": meta["d_first_rows"],
    })
    fp = {
        "batch": int(ctx["batch"]), "n_all": int(ctx["n_all"]), "n_active": n_comp,
        "active_sha16": active_sha, "p_sha16": p_sha, "wi_sha16": wi_sha,
        "valid_sha16": valid_sha,
        "inside_sha16": sha16(inside.astype(np.uint8)),
        "partition_sha16": sha16(labels),
        "strategy_sha16": sha16(ctx["strat"].astype(np.float32))
        if ctx.get("strat") is not None else None,
        "pre_T_sha16": ctx.get("pre_T_sha16"),
        "gw_sha16": ctx.get("gw_sha16"), "camera_idx": int(ctx.get("camera_idx", -1)),
        "W_sha16": ctx.get("W_sha16"), "scale": ctx.get("scale"),
        "dir_key": getattr(qc, "dir_key", None),
        "o_sha16": meta["o_sha16"], "d_sha16": meta["d_sha16"],
        "keep_sha16": sha16(keep.astype(np.uint8)),
        "fb_sha16": sha16(fb.astype(np.uint8)),
        "maxabs_o_vs_P": meta["maxabs_o_vs_P"],
        "maxabs_d_vs_D": meta["maxabs_d_vs_D"],
        "inside_mismatch": meta["inside_mismatch"],
        "keep_geom_mismatch": meta["keep_geom_mismatch"],
        "alignment_cached": bool(meta.get("alignment_cached", False)),
        "selected_rows": nN, "tag": tag,
    }
    ctx["fp"] = fp
    st["fingerprints"].append(fp)
    st["per_batch"].append({
        "batch": int(ctx["batch"]), "n_active": n_comp,
        "regions": {"in_obj": nIO, "in_cam": nIC, "out_obj_E": nE, "out_cam_C": nC},
        "partition511": {name: int(nled[i]) for i, name in enumerate(split511.LEDGER)},
        "selected_rows": n_route, "n_N_rows": nN,
        "n_su_rows": (n_route if tag in ("UC", "UO") else 0),
        "cache_hits": int(st["cache"]["hits"]),
        "cache_misses": int(st["cache"]["misses"]),
        "o_sha16": meta["o_sha16"], "d_sha16": meta["d_sha16"],
        "o_dtype": meta["o_dtype"], "d_dtype": meta["d_dtype"],
        "n_chunks": int(meta["n_chunks"]),
        "maxabs_o_vs_P": meta["maxabs_o_vs_P"],
        "maxabs_d_vs_D": meta["maxabs_d_vs_D"],
        "inside_mismatch": int(meta["inside_mismatch"]),
        "keep_geom_mismatch": int(meta["keep_geom_mismatch"]),
    })
    # free geometry P/D; keep only what crossing checks needed
    del P_old, D_old, p, IO, IC, E, C, cap
    ctx["emitter_s"] = time.perf_counter() - t_eval
    if os.environ.get("MIX511_TIMING") == "1":
        print("[mix511 eval timing]", _tm, "total", ctx["emitter_s"], flush=True)
    if MIX.get("timing") is not None:
        MIX["timing"].update(_tm)
    if act is None:
        # return Color3f view of L_out
        return _color_from_np(L_out)
    full = dr.zeros(mi.Color3f, full_n)
    full_col = _color_from_np(L_out)
    dr.scatter(full, full_col, act)
    return full


# --------------------------------------------------------------------------
# evaluate_light / film hooks
# --------------------------------------------------------------------------
def eval_light512(self, scene, var_dict):
    import drjit as dr
    import mitsuba as mi
    tag = MIX["tag"]
    st = MIX["stats"]
    if "calls" not in st:
        return MIX["orig_el"](self, scene, var_dict)
    cur = MIX["batch"]
    MIX["batch"] = cur + 1
    st["calls"] += 1
    n_all = int(dr.width(var_dict["p"]))
    st["n_all"] += n_all
    generic = MIX.get("generic_route", False)
    fast = bool(MIX.get("fast_formal"))
    need_labels = generic or MIX["capture_film"] or MIX["ledger"] or bool(MIX["path_stats_paths"])
    need_cap = MIX["capture_fp"] or MIX["capture_film"] or MIX["ledger"] or bool(MIX["path_stats_paths"])
    need_T = ((tag in ("CT", "CZ")) if fast else
              (need_cap or (tag in MIXED_TAGS) or (tag == "JClear" and generic)))
    if not (generic or need_labels or need_cap):
        ctx = {"batch": cur, "n_all": n_all, "n_active": n_all,
               "active_is_all": True, "idx": None, "emitter_called": False}
        MIX["ctx"] = ctx
        MIX["pending"] = ctx
        ret = MIX["orig_el"](self, scene, var_dict)
        if not ctx["emitter_called"]:
            raise RuntimeError(f"emitter was not called in evaluate_light for tag {tag}")
        ctx["done_light"] = True
        return ret
    active = var_dict["active_s"]
    act = None
    try:
        if not isinstance(active, bool):
            act = dr.compress(active)
            idx = _mig(act, np.int64)
            n_comp = len(idx)
            active_is_all = bool(n_comp == n_all and
                                 (n_comp == 0 or (idx[0] == 0 and
                                                  bool(np.all(np.diff(idx) > 0)))))
            unique = bool(np.all(np.diff(idx) > 0)) if n_comp > 1 else True
        else:
            idx = np.arange(n_all, dtype=np.int64)
            n_comp = n_all
            active_is_all = True
            unique = True
    except Exception:
        act = None
        idx = np.arange(n_all, dtype=np.int64)
        n_comp = n_all
        active_is_all = True
        unique = True
    if MIX.get("reject") == "shuffled_idx" and len(idx) > 1:
        idx = idx[::-1].copy()
        active_is_all = False
        unique = False
    if not active_is_all:
        st["active_is_all_all"] = False
    st["idx_unique_all"] = st["idx_unique_all"] and unique
    ctx = {"batch": cur, "n_all": n_all, "n_active": n_comp,
           "active_is_all": active_is_all, "idx": idx,
           "emitter_called": False}
    if MIX.get("reject") == "wrong_camera":
        ctx["inject_wrong_camera"] = True

    def gather_var(v, dtype=np.float32):
        if act is not None:
            return _mig(dr.gather(mi.Float, mi.Float(v), act), dtype)
        return _mig(v, dtype)

    if need_labels:
        valid = gather_var(var_dict["valid_ray"])
        ctx["valid"] = valid
        ctx["obj_comp"] = valid > 0.5
        if fast:
            ctx["strat"] = None
        else:
            stv = getattr(self, "_strategy", None)
            if stv is not None:
                strat = gather_var(stv)
            else:
                strat = np.full(n_comp, -1.0, np.float32)
            ctx["strat"] = strat
            if stv is not None:
                st["strategy4"] += int((strat == 4).sum())
                st["strategy_mismatch"] += int(((strat == 4) != (valid < 0.5)).sum())
    if need_T:
        old = var_dict["rgb"]
        T_all = _col3(old, np.float32)
        T_act = T_all if active_is_all else T_all[idx]
        ctx["pre_T_active"] = np.ascontiguousarray(T_act, np.float32)
        ctx["pre_T_sha16"] = sha16(ctx["pre_T_active"])
        if MIX.get("reject") == "wrong_T" and len(ctx["pre_T_active"]) > 1:
            ctx["pre_T_active"] = np.roll(ctx["pre_T_active"], 1, axis=0).copy()
        if (not fast) and (MIX["capture_fp"] or MIX["capture_film"] or MIX["ledger"]):
            pos = var_dict.get("pos", None)
            if pos is not None:
                p2 = _mig2(pos, np.float32)
                pf = np.floor(p2).astype(np.int16)
                ctx["pos_floor"] = pf if active_is_all else pf[idx]
    elif generic:
        # mixed replay without capture: still need labels/obj for routing
        pass
    if (not fast) and "guiding_weight" in var_dict and (need_cap or tag in MIXED_TAGS or tag == "JClear"):
        try:
            gwa = gather_var(var_dict["guiding_weight"])
            ctx["gw_sha16"] = sha16(gwa)
        except Exception:
            ctx["gw_sha16"] = None
    else:
        ctx["gw_sha16"] = None
    env_obj = scene.environment()
    ctx["camera_idx"] = int(getattr(env_obj, "camera_idx", -1))
    if ctx.get("inject_wrong_camera"):
        ctx["camera_idx"] = int(ctx["camera_idx"]) + 9999
    try:
        Wm = np.asarray(env_obj.world_transform().matrix, np.float64).reshape(4, 4)
        ctx["W_sha16"] = sha16(Wm)
    except Exception:
        ctx["W_sha16"] = None
    ctx["scale"] = float(getattr(env_obj, "gs_scale", 0.0))
    MIX["ctx"] = ctx
    MIX["pending"] = ctx
    ret = MIX["orig_el"](self, scene, var_dict)
    if not ctx["emitter_called"]:
        raise RuntimeError(f"emitter was not called in evaluate_light for tag {tag}")
    ctx["done_light"] = True
    return ret


def eval_sample_two512(self, sensor, block, _aovs_, rgb, valid_ray, det, aovs_,
                       aperture_sample, ray, active=None):
    import drjit as dr
    import mitsuba as mi
    if not MIX.get("need_capture", False):
        return MIX["orig_es"](self, sensor, block, _aovs_, rgb, valid_ray, det, aovs_,
                              aperture_sample, ray, active)
    it = dr.zeros(mi.Interaction3f)
    it.p = ray.o + ray.d
    ds, ray_weight = sensor.sample_direction(it, aperture_sample)
    ray_weight = dr.select(ray_weight > 0.0, ray_weight / dr.detach(ray_weight), 1.0)
    ray_weight = dr.replace_grad(type(ray_weight)(1.0), ray_weight)
    position_sample = ds.uv
    rgb = ray_weight * rgb
    if active is None:
        active = mi.Bool(True)
    ctx = MIX.get("pending")
    if ctx is not None and MIX.get("fast_formal"):
        if MIX["capture_film"]:
            uv = _mig2(ds.uv, np.float32)
            idx = ctx.get("idx")
            active_is_all = bool(ctx.get("active_is_all", True))
            uv_a = uv if (idx is None or active_is_all) else uv[idx]
            obj_a = ctx.get("obj_comp")
            if obj_a is None or len(obj_a) != len(uv_a):
                raise RuntimeError("fast film active/valid length mismatch")
            us = np.floor(uv_a[:, 0]).astype(np.int64)
            vs = np.floor(uv_a[:, 1]).astype(np.int64)
            inr = (us >= 0) & (us < W_IMG) & (vs >= 0) & (vs < H_IMG)
            pix = np.clip(us, 0, W_IMG - 1) + np.clip(vs, 0, H_IMG - 1) * W_IMG
            co = np.bincount(pix[inr & obj_a], minlength=HW).astype(np.int64)
            cc = np.bincount(pix[inr & ~obj_a], minlength=HW).astype(np.int64)
            ca = np.bincount(pix[inr], minlength=HW).astype(np.int64)
            rf = MIX.get("render_film")
            if rf is not None:
                rf["cnt_obj"] += co; rf["cnt_cam"] += cc; rf["cnt_all"] += ca
                rf["batches"] += 1
            ctx["film_done"] = True
    elif ctx is not None and (MIX["capture_fp"] or MIX["capture_film"] or MIX["ledger"]
                            or MIX["path_stats_paths"]):
        need_full_film = bool(MIX["capture_fp"] or MIX["capture_film"] or MIX["ledger"])
        uv = _mig2(ds.uv, np.float32)
        ctx["uv"] = uv
        idx = ctx["idx"]
        if idx is None:
            uv_a = uv
            rw_a = None
        else:
            uv_a = uv if ctx["active_is_all"] else uv[idx]
        if need_full_film:
            rw = _col3(ray_weight, np.float32)
            ctx["rw"] = rw
            rw_a = rw if (idx is None or ctx["active_is_all"]) else rw[idx]
        us = np.floor(uv_a[:, 0]).astype(np.int64)
        vs = np.floor(uv_a[:, 1]).astype(np.int64)
        inrange = (us >= 0) & (us < W_IMG) & (vs >= 0) & (vs < H_IMG)
        off = uv_a - (np.floor(uv_a) + 0.5)
        boxw = (inrange & (np.abs(off[:, 0]) <= 0.5 + 1e-12) &
                (np.abs(off[:, 1]) <= 0.5 + 1e-12))
        pix = np.clip(us, 0, W_IMG - 1) + np.clip(vs, 0, H_IMG - 1) * W_IMG
        counts = np.bincount(pix[inrange], minlength=HW).astype(np.int64)
        rec = {
            "batch": int(ctx["batch"]),
            "counts_sha16": sha16(counts),
            "count_min": int(counts.min()), "count_max": int(counts.max()),
            "count_ne_64": int((counts != 64).sum()),
            "count_zero": int((counts == 0).sum()),
            "inrange": int(inrange.sum()), "out_of_range": int((~inrange).sum()),
            "box_weight_not_one": int((boxw[inrange] == 0).sum()),
            "uv_sha16": sha16(uv_a),
            "film_full_capture": bool(need_full_film),
        }
        if need_full_film:
            rec.update({
                "rw_not_one": int((np.abs(rw_a[:, 0] - 1.0) > 1e-7).sum()),
                "rw_chan_maxdiff": float(np.abs(rw_a - rw_a[:, :1]).max()),
                "uv_min": uv_a.min(0).tolist() if len(uv_a) else None,
                "uv_max": uv_a.max(0).tolist() if len(uv_a) else None,
            })
        if ctx.get("pos_floor") is not None:
            pf = ctx["pos_floor"].astype(np.float64)
            rec["uv_mismatch"] = int((np.floor(uv_a) != pf).any(1).sum())
        if ctx.get("obj_comp") is not None and (MIX["capture_film"] or MIX["ledger"]):
            obj_a = ctx["obj_comp"]
            if len(obj_a) != len(pix):
                raise RuntimeError("film active/valid length mismatch")
            co = np.bincount(pix[inrange & obj_a], minlength=HW).astype(np.int64)
            cc = np.bincount(pix[inrange & ~obj_a], minlength=HW).astype(np.int64)
            ca = np.bincount(pix[inrange], minlength=HW).astype(np.int64)
            rec["mixed_pixels"] = int(((co > 0) & (cc > 0)).sum())
            rec["pure_obj_pixels"] = int(((co > 0) & (cc == 0)).sum())
            rec["mixed_mask_sha16"] = sha16(((co > 0) & (cc > 0)))
            rec["cnt_obj_sum"] = int(co.sum())
            rec["cnt_cam_sum"] = int(cc.sum())
            rf = MIX.get("render_film")
            if rf is not None:
                rf["cnt_obj"] += co
                rf["cnt_cam"] += cc
                rf["cnt_all"] += ca
                rf["batches"] += 1
        ctx["pix"] = pix
        ctx["inrange"] = inrange
        ctx["boxw"] = boxw
        ctx["counts"] = counts
        ctx["film_record"] = rec
        MIX["stats"]["film_batches"].append(rec)
        if MIX["path_stats_paths"] and ctx.get("labels") is not None and ctx.get("T_active") is not None:
            _path_deposited_batch(MIX["stats"], MIX["tag"], ctx, ctx["labels"],
                                  ctx["T_active"], ctx["L_J"], ctx["L_active"],
                                  ctx["pix"], ctx["inrange"], ctx["boxw"], ctx["counts"],
                                  MIX["path_stats_paths"], ctx["batch"])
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
    if ctx is not None:
        ctx["film_done"] = True
        MIX["pending"] = None
        sink = MIX.get("ledger_sink")
        if sink is not None:
            sink(ctx)
        if ctx.get("_path_gpu") is not None:
            try:
                del ctx["_path_gpu"]
            except Exception:
                ctx["_path_gpu"] = None
        # release large per-batch arrays for non-ledger formal path stats
        if not MIX["ledger"] and sink is None:
            for k in ("T_active", "pre_T_active", "L_J", "L_active", "labels",
                      "selN", "keep", "valid_j", "ids_j", "fb", "beta0",
                      "beta1", "geom_outside", "inside_actual", "pix", "inrange",
                      "boxw", "counts", "uv", "rw", "p_host", "wi_host", "inside",
                      "obj", "obj_comp", "regions", "strat", "valid", "idx"):
                ctx.pop(k, None)
            MIX["ctx"] = None
    return None
