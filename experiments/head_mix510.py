"""§5.10 native four-region emitter routing and diagnostic ledger.

Active light queries are compressed once (`dr.compress(active_s)`); the object
label is `valid_ray > 0.5`; the ellipse label is `cross57_lib.inside(P, D, el_A)`
(du>1e-6, t>0, r^2<=1).  Every compressed active row belongs to exactly one of
four disjoint regions (in_obj, in_cam, out_obj_E, out_cam_C) and each mode table
maps a region to source A / J / N / Q (codes 0/1/2/3 via `q510.sources`).

Pure J/Q use the direction kernel through orig_gs; mixed J modes JE/JC/JEC
install the J direction kernel and route outside rows to N.  Direction key state
is checked in every call so orig_gs cannot silently run A when J/Q is required.

Optional N row cache (formal throughput only) reuses per-row NeRF outputs keyed
by (host, frame, seed, batch) with a per-row input fingerprint (active index, p,
wi, valid, guiding weight, camera idx, world transform, scale); any mismatch
raises instead of reusing.
"""
import hashlib
import sys
import time

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_10")
import cross57_lib as XL  # noqa: E402
from q510 import sources  # noqa: E402

Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
H_IMG = 512
W_IMG = 512
MIX_TAGS = ("O", "M", "ME", "MC", "JE", "JC", "JEC")
PURE_TAGS = ("A", "N", "J", "D", "S", "Q")
ALL_TAGS = PURE_TAGS + MIX_TAGS

MIX = {
    "installed": False, "orig_gs": None, "orig_el": None, "orig_es": None,
    "tag": "A", "el": None, "table": None,
    "expected_dir_key": None, "dir_kind": None,
    "unit": None, "cache": None, "state": None, "nocache": False,
    "stats": {}, "call": 0, "batch": 0, "ctx": None, "pending": None,
    "capture_fp": False, "capture_film": False, "ledger": False,
    "render_film": None, "ledger_sink": None, "reject": None,
}


def sha16(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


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


def _check_direction(self, tag):
    qc = _qc_of(self)
    key = qc.dir_key if qc is not None else None
    exp = MIX.get("expected_dir_key")
    if tag in ("J", "JE", "JC", "JEC", "D", "S", "Q"):
        if qc is None or key is None or key != exp:
            raise RuntimeError(f"direction key mismatch for {tag}: got {key} expected {exp}")
    else:
        if key is not None:
            raise RuntimeError(f"direction kernel unexpectedly active in {tag}: key {key}")


def install(env, table_path):
    """Patch emitter/evaluate_light/eval_sample_two once, saving true originals."""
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
    VonMisesFisherEmitter.eval = eval510
    ReparamSplitLightIntegrator.evaluate_light = eval_light510
    ReparamSplitLightIntegrator.eval_sample_two = eval_sample_two510


def restore():
    if not MIX["installed"]:
        return
    from emitters.vMF import VonMisesFisherEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    VonMisesFisherEmitter.eval = MIX["orig_gs"]
    ReparamSplitLightIntegrator.evaluate_light = MIX["orig_el"]
    ReparamSplitLightIntegrator.eval_sample_two = MIX["orig_es"]
    MIX["installed"] = False


def begin_unit(host, stem, seed, cache=None):
    MIX["unit"] = (str(host), str(stem), int(seed))
    MIX["cache"] = cache
    MIX["state"] = {"partition": {}}


def set_tag(tag, expected_dir_key=None, dir_kind=None, capture_fp=False,
            capture_film=False, ledger=False, nocache=False, ledger_sink=None):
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
    MIX["call"] = 0
    MIX["batch"] = 0
    MIX["ctx"] = None
    MIX["pending"] = None
    MIX["render_film"] = {"cnt_obj": np.zeros(H_IMG * W_IMG, np.int64),
                          "cnt_cam": np.zeros(H_IMG * W_IMG, np.int64),
                          "cnt_all": np.zeros(H_IMG * W_IMG, np.int64),
                          "batches": 0}
    MIX["stats"] = {
        "tag": tag, "calls": 0, "n_all": 0, "n_active": 0,
        "active_is_all_all": True, "idx_unique_all": True,
        "strategy4": 0, "strategy_mismatch": 0,
        "regions": {"in_obj": 0, "in_cam": 0, "out_obj_E": 0, "out_cam_C": 0},
        "source_rows": {"A": 0, "J": 0, "N": 0, "Q": 0},
        "source_calls": {"A": 0, "J": 0, "N": 0, "Q": 0},
        "cache": {"enabled": False, "hits": 0, "misses": 0,
                  "native_query_rows": 0, "cached_rows": 0,
                  "fingerprint_mismatch": 0, "part_cache_hits": 0,
                  "part_cache_miss": 0},
        "dir_calls": 0, "dir_key_expected": expected_dir_key,
        "dir_kind": dir_kind,
        "shell_calls": 0, "shell_fallback_calls": 0,
        "per_batch": [], "fingerprints": [], "film_batches": [],
        "ledger": None,
    }


def take_render_outputs():
    """Called by the renderer after one render_aggregate (4 batches)."""
    rf = MIX.get("render_film")
    if rf is None or rf["batches"] == 0:
        return None
    co, cc, ca = rf["cnt_obj"], rf["cnt_cam"], rf["cnt_all"]
    mixed = (co > 0) & (cc > 0)
    pure_obj = (co > 0) & (cc == 0)
    return {"mixed_mask": mixed.reshape(H_IMG, W_IMG),
            "pure_obj_mask": pure_obj.reshape(H_IMG, W_IMG),
            "batches": int(rf["batches"]),
            "mixed_pixels": int(mixed.sum()),
            "pure_obj_pixels": int(pure_obj.sum()),
            "fg_pixels": int((co > 0).sum()),
            "cam_only_pixels": int((cc > 0).sum()) - int(mixed.sum()),
            "cnt_obj_sum": int(co.sum()), "cnt_cam_sum": int(cc.sum()),
            "mixed_mask_sha16": sha16(mixed)}


def _world_mig(self, p_w, w_w):
    """Canonical GL P,D (float64 host), identical to §5.9 world_gl."""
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


def _ledger_region_agg(T, Lv, mask, codes, name):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    Tt = T[mask].astype(np.float64)
    Ll = Lv[mask].astype(np.float64)
    TL = Tt * Ll
    yT = Tt @ Y
    yTL = TL @ Y
    T0 = np.all(Tt == 0, 1)
    rec = {
        "n": n,
        "T_abs_rgb": np.abs(Tt).sum(0).tolist(),
        "T_signed_rgb": Tt.sum(0).tolist(),
        "T_Y_abs": float(np.abs(yT).sum()), "T_Y_signed": float(yT.sum()),
        "TL_abs_rgb": np.abs(TL).sum(0).tolist(),
        "TL_signed_rgb": TL.sum(0).tolist(),
        "TL_Y_abs": float(np.abs(yTL).sum()), "TL_Y_signed": float(yTL.sum()),
        "T0_rows": int(T0.sum()), "T0_share": float(T0.mean()),
        "T0_L_nonzero_rows": int((T0 & np.any(Ll != 0, 1)).sum()),
    }
    for code, cname in ((0, "A"), (1, "J"), (2, "N"), (3, "Q")):
        m = codes[mask] == code
        if m.any():
            TLc = TL[m]
            yc = TLc @ Y
            rec["src_" + cname] = {
                "n": int(m.sum()),
                "TL_abs_rgb": np.abs(TLc).sum(0).tolist(),
                "TL_signed_rgb": TLc.sum(0).tolist(),
                "TL_Y_abs": float(np.abs(yc).sum()),
                "TL_Y_signed": float(yc.sum()),
            }
    return rec


def _ledger_stats(T, Lv, inside, obj, codes, strat):
    n = len(T)
    labels = np.where(inside, np.where(obj, 0, 1), np.where(obj, 2, 3)).astype(np.int8)
    names = ("in_obj", "in_cam", "out_obj_E", "out_cam_C")
    if int((labels >= 0).sum()) != n:
        raise RuntimeError("ledger partition count")
    # non-overlap/no-omission check via counts
    rc = np.bincount(labels, minlength=4)
    if int(rc.sum()) != n:
        raise RuntimeError("ledger partition count")
    rec = {}
    for ri, nm in enumerate(names):
        rec[nm] = {"n": int(rc[ri]), "T_abs_rgb": np.zeros(3), "T_signed_rgb": np.zeros(3),
                   "T_Y_abs": 0.0, "T_Y_signed": 0.0,
                   "TL_abs_rgb": np.zeros(3), "TL_signed_rgb": np.zeros(3),
                   "TL_Y_abs": 0.0, "TL_Y_signed": 0.0,
                   "T0_rows": 0, "T0_L_nonzero_rows": 0,
                   "src": {cn: {"n": 0, "TL_abs_rgb": np.zeros(3),
                                "TL_signed_rgb": np.zeros(3),
                                "TL_Y_abs": 0.0, "TL_Y_signed": 0.0}
                           for cn in ("A", "J", "N", "Q")}}
    cn_map = {0: "A", 1: "J", 2: "N", 3: "Q"}
    t0_rows = 0
    t0_ln = 0
    CH = 1 << 21
    for st in range(0, n, CH):
        en = min(st + CH, n)
        Tc = T[st:en].astype(np.float64)
        Lc = Lv[st:en].astype(np.float64)
        TLc = Tc * Lc
        yT = Tc @ Y
        yTL = TLc @ Y
        lab = labels[st:en]
        cod = codes[st:en]
        T0 = np.all(Tc == 0, 1)
        Lnz = np.any(Lc != 0, 1)
        t0_rows += int(T0.sum())
        t0_ln += int((T0 & Lnz).sum())
        for ri, nm in enumerate(names):
            m = lab == ri
            if not m.any():
                continue
            r = rec[nm]
            r["T_abs_rgb"] += np.abs(Tc[m]).sum(0)
            r["T_signed_rgb"] += Tc[m].sum(0)
            r["T_Y_abs"] += float(np.abs(yT[m]).sum())
            r["T_Y_signed"] += float(yT[m].sum())
            r["TL_abs_rgb"] += np.abs(TLc[m]).sum(0)
            r["TL_signed_rgb"] += TLc[m].sum(0)
            r["TL_Y_abs"] += float(np.abs(yTL[m]).sum())
            r["TL_Y_signed"] += float(yTL[m].sum())
            r["T0_rows"] += int(T0[m].sum())
            r["T0_L_nonzero_rows"] += int((T0[m] & Lnz[m]).sum())
            for ci, cn in enumerate(("A", "J", "N", "Q")):
                ms = m & (cod == ci)
                if not ms.any():
                    continue
                rs = r["src"][cn]
                rs["n"] += int(ms.sum())
                rs["TL_abs_rgb"] += np.abs(TLc[ms]).sum(0)
                rs["TL_signed_rgb"] += TLc[ms].sum(0)
                rs["TL_Y_abs"] += float(np.abs(yTL[ms]).sum())
                rs["TL_Y_signed"] += float(yTL[ms].sum())
    out_regions = {}
    for nm in names:
        r = rec[nm]
        rr = {"n": r["n"],
              "T_abs_rgb": r["T_abs_rgb"].tolist(), "T_signed_rgb": r["T_signed_rgb"].tolist(),
              "T_Y_abs": float(r["T_Y_abs"]), "T_Y_signed": float(r["T_Y_signed"]),
              "TL_abs_rgb": r["TL_abs_rgb"].tolist(),
              "TL_signed_rgb": r["TL_signed_rgb"].tolist(),
              "TL_Y_abs": float(r["TL_Y_abs"]), "TL_Y_signed": float(r["TL_Y_signed"]),
              "T0_rows": int(r["T0_rows"]), "T0_share": float(r["T0_rows"] / max(r["n"], 1)),
              "T0_L_nonzero_rows": int(r["T0_L_nonzero_rows"])}
        for cn in ("A", "J", "N", "Q"):
            rs = r["src"][cn]
            if rs["n"] > 0:
                rr["src_" + cn] = {"n": int(rs["n"]),
                                   "TL_abs_rgb": rs["TL_abs_rgb"].tolist(),
                                   "TL_signed_rgb": rs["TL_signed_rgb"].tolist(),
                                   "TL_Y_abs": float(rs["TL_Y_abs"]),
                                   "TL_Y_signed": float(rs["TL_Y_signed"])}
        out_regions[nm] = rr
    return {
        "n": int(n),
        "regions": out_regions,
        "zero_path": {"T0_all_rows": int(t0_rows),
                      "T0_share": float(t0_rows / max(n, 1)),
                      "T0_L_nonzero_rows": int(t0_ln),
                      "note": "pre-light T copy taken before evaluate_light"},
        "strategy4_frac": (float((strat == 4).mean()) if strat is not None else None),
        "obj_frac": float(obj.mean()),
        "inside_frac": float(inside.mean()),
    }


def eval510(self, si, active=True):
    import drjit as dr
    import mitsuba as mi
    from emitters.nerf import NeRFEmitter

    tag = MIX["tag"]
    ctx = MIX["ctx"]
    if ctx is None:
        return MIX["orig_gs"](self, si, active)
    if ctx.get("emitter_called"):
        raise RuntimeError("eval510 called more than once per evaluate_light")
    ctx["emitter_called"] = True
    t_eval = time.perf_counter()
    orig_gs = MIX["orig_gs"]
    generic = (tag in MIX_TAGS or MIX["ledger"] or MIX["capture_fp"])
    if tag in ("J", "JE", "JC", "JEC", "D", "S", "Q"):
        _check_direction(self, tag)
    elif tag in ("A", "O", "M", "ME", "MC") and generic:
        _check_direction(self, "A")
    qc = _qc_of(self)
    dir_before = int(getattr(qc, "dir_calls", 0)) if qc is not None else 0
    sh_before = int(getattr(qc, "n_calls", 0)) if qc is not None else 0
    fb_before = int(getattr(qc, "n_fallback_calls", 0)) if qc is not None else 0
    st = MIX["stats"]

    if not generic:
        if tag == "A":
            L = orig_gs(self, si, active)
            key = "A"
        elif tag == "N":
            L = NeRFEmitter.eval(self, si, active)
            key = "N"
        elif tag in ("J", "D", "S", "Q"):
            L = orig_gs(self, si, active)
            key = "Q" if tag == "Q" else "J"
        else:
            raise RuntimeError("unexpected direct tag " + tag)
        st["source_rows"][key] += int(dr.width(si.p))
        st["source_calls"][key] += 1
        if qc is not None:
            st["dir_calls"] += int(getattr(qc, "dir_calls", 0)) - dir_before
            st["shell_calls"] += int(qc.n_calls) - sh_before
            st["shell_fallback_calls"] += int(qc.n_fallback_calls) - fb_before
        ctx["emitter_s"] = time.perf_counter() - t_eval
        if MIX.get("timing"):
            ctx.setdefault("timing", {})["direct_total"] = ctx["emitter_s"]
        return L

    # ---------------- generic compressed-active path ----------------
    is_mask = not isinstance(active, bool)
    full_n = dr.width(si.p)
    if is_mask:
        act = dr.compress(active)
        n_comp = dr.width(act)
        if n_comp == 0:
            return mi.Color3f(0.0) if hasattr(mi, "Colorf") else mi.Color3f(0.0)
        p_w = dr.gather(mi.Point3f, si.p, act)
        w_w = dr.gather(mi.Vector3f, si.wi, act)
        idx_host = _mig(act, np.int64)
    else:
        act = None
        n_comp = full_n
        p_w, w_w = si.p, si.wi
        idx_host = ctx["idx"]
    if n_comp != len(ctx["idx"]) or not np.array_equal(idx_host, ctx["idx"]):
        raise RuntimeError("mix510 compressed active index desync")
    obj = np.asarray(ctx["obj_comp"], bool)
    if len(obj) != n_comp:
        raise RuntimeError("mix510 object label missing/length")

    _tm = {}
    _t0 = time.perf_counter()
    p_host = _mig3(p_w, np.float32)
    wi_host = _mig3(w_w, np.float32)
    _tm["mig_pw"] = time.perf_counter() - _t0
    _t0 = time.perf_counter()
    active_sha = sha16(ctx["idx"])
    p_sha = sha16(p_host)
    wi_sha = sha16(wi_host)
    valid_sha = sha16(obj.astype(np.uint8))
    _tm["hash_path"] = time.perf_counter() - _t0
    pk = (active_sha, p_sha, wi_sha, valid_sha)
    state = MIX["state"]
    part = state["partition"].get(pk) if (state is not None and not MIX["ledger"]) else None
    if part is not None:
        inside = part["inside"]
        P = D = None
        st["cache"]["part_cache_hits"] += 1
        _tm["partition"] = 0.0
    else:
        _t0 = time.perf_counter()
        P, D = _world_mig(self, p_w, w_w)
        _tm["world_mig"] = time.perf_counter() - _t0
        _t0 = time.perf_counter()
        ok, tplane, Uc, Vc = XL.inside(P, D, MIX["el"])
        inside = np.asarray(ok, bool)
        _tm["inside"] = time.perf_counter() - _t0
        _tm["partition"] = _tm["world_mig"] + _tm["inside"]
        if state is not None and not MIX["ledger"]:
            state["partition"][pk] = {"inside": inside}
            st["cache"]["part_cache_miss"] += 1
    if len(inside) != n_comp:
        raise RuntimeError("inside length")
    codes = sources(tag, inside, obj)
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
    st["per_batch"].append({"in_obj": nIO, "in_cam": nIC, "out_obj_E": nE,
                            "out_cam_C": nC, "n_active": n_comp})
    ctx["inside"] = inside
    ctx["regions"] = {"in_obj": IO, "in_cam": IC, "out_obj_E": E, "out_cam_C": C}

    if MIX["capture_fp"]:
        fp = {
            "batch": int(ctx["batch"]),
            "n_all": int(ctx["n_all"]), "n_active": int(n_comp),
            "idx_is_all": bool(ctx["active_is_all"]),
            "active_sha16": active_sha, "p_sha16": p_sha, "wi_sha16": wi_sha,
            "valid_sha16": valid_sha,
            "map_sha16": sha16(np.packbits(np.stack(
                [obj, inside, IO, IC, E, C], 0).astype(np.uint8), axis=1)),
            "strategy_sha16": (sha16(ctx["strat"].astype(np.float32))
                               if ctx.get("strat") is not None else None),
            "pre_T_sha16": ctx.get("pre_T_sha16"),
            "gw_sha16": ctx.get("gw_sha16"),
            "camera_idx": int(ctx.get("camera_idx", -1)),
            "W_sha16": ctx.get("W_sha16"), "scale": ctx.get("scale"),
            "n_obj": int(obj.sum()), "n_inside": int(inside.sum()),
            "n_E": nE, "n_C": nC,
        }
        if ctx.get("pos_floor") is not None:
            fp["pos_sha16"] = sha16(ctx["pos_floor"].astype(np.int16))
        ctx["fp"] = fp
        st["fingerprints"].append(fp)

    col = dr.zeros(mi.Color3f, n_comp)
    tag_names = {0: "A", 1: "J", 2: "N", 3: "Q"}
    for code in (0, 1, 3):
        mask = codes == code
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        name = tag_names[code]
        src = _gather_src(mask)
        si_s = _gather_si(p_w, w_w, src)
        Ls = orig_gs(self, si_s, True)
        dr.scatter(col, Ls, src)
        st["source_rows"][name] += cnt
        st["source_calls"][name] += 1
    maskN = codes == 2
    nN = int(maskN.sum())
    if nN:
        selN = np.flatnonzero(maskN)
        cache = MIX.get("cache")
        use_cache = (cache is not None) and (not MIX.get("nocache", False))
        if not use_cache:
            src = _gather_src(maskN)
            si_s = _gather_si(p_w, w_w, src)
            Ls = NeRFEmitter.eval(self, si_s, True)
            dr.scatter(col, Ls, src)
            st["cache"]["native_query_rows"] += nN
        else:
            st["cache"]["enabled"] = True
            entries = cache.setdefault("entries", {})
            ck = (MIX["unit"], int(ctx["batch"]))
            fpN = (active_sha, p_sha, wi_sha, valid_sha, ctx.get("gw_sha16"),
                   int(ctx.get("camera_idx", -1)), ctx.get("W_sha16"),
                   float(ctx.get("scale", 0.0)), int(n_comp))
            ent = entries.get(ck)
            if ent is None:
                ent = {"fp": fpN, "n": n_comp,
                       "val": np.zeros((n_comp, 3), np.float32),
                       "done": np.zeros(n_comp, bool)}
                entries[ck] = ent
            else:
                if ent["fp"] != fpN or ent["n"] != n_comp:
                    st["cache"]["fingerprint_mismatch"] += 1
                    raise RuntimeError(f"mix510 N cache fingerprint mismatch {ck}")
            done = ent["done"][selN]
            hits = int(done.sum())
            miss_rows = selN[~done]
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
            Lnp = ent["val"][selN]
            Ls = _color_from_np(Lnp)
            src = _gather_src(maskN)
            dr.scatter(col, Ls, src)
        st["source_rows"]["N"] += nN
        st["source_calls"]["N"] += 1

    if qc is not None:
        st["dir_calls"] += int(getattr(qc, "dir_calls", 0)) - dir_before
        st["shell_calls"] += int(qc.n_calls) - sh_before
        st["shell_fallback_calls"] += int(qc.n_fallback_calls) - fb_before

    if MIX["ledger"] or MIX["capture_fp"]:
        L_active = _col3(col, np.float32)
        ctx["L_active"] = L_active
    if MIX["ledger"]:
        Tt = ctx["pre_T_active"]
        ctx["T_active"] = Tt
        ctx["p_host"] = p_host
        ctx["wi_host"] = wi_host
        ctx["P_host"] = P
        ctx["D_host"] = D
        ctx["codes"] = codes
        st["ledger"] = _ledger_stats(Tt, L_active, inside, obj, codes,
                                     ctx.get("strat"))
    ctx["emitter_s"] = time.perf_counter() - t_eval
    if MIX.get("timing"):
        ctx.setdefault("timing", {}).update(_tm)
    if act is None:
        return col
    full = dr.zeros(mi.Color3f, full_n)
    dr.scatter(full, col, act)
    return full


def eval_light510(self, scene, var_dict):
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
    generic = (tag in MIX_TAGS or MIX["ledger"] or MIX["capture_fp"])
    if not (generic or MIX["capture_film"] or MIX["ledger"]):
        # pure direct delegation: no label migration, identical overhead to old dir/gs modes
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
        # deliberate rejection test: corrupt compressed active index order
        idx = idx[::-1].copy()
        active_is_all = False
        unique = False
    if not active_is_all:
        st["active_is_all_all"] = False
    st["idx_unique_all"] = st["idx_unique_all"] and unique

    ctx = {"batch": cur, "n_all": n_all, "n_active": n_comp,
           "active_is_all": active_is_all, "idx": idx,
           "emitter_called": False}

    def gather_var(v, dtype=np.float32):
        if act is not None:
            return _mig(dr.gather(mi.Float, mi.Float(v), act), dtype)
        return _mig(v, dtype)

    need_labels = generic or MIX["capture_film"] or MIX["ledger"]
    if need_labels:
        valid = gather_var(var_dict["valid_ray"])
        ctx["valid"] = valid
        ctx["obj_comp"] = valid > 0.5
        stv = getattr(self, "_strategy", None)
        if stv is not None:
            strat = gather_var(stv)
        else:
            strat = np.full(n_comp, -1.0, np.float32)
        ctx["strat"] = strat
        if stv is not None:
            st["strategy4"] += int((strat == 4).sum())
            st["strategy_mismatch"] += int(((strat == 4) != (valid < 0.5)).sum())
    # pre-light T copy BEFORE original evaluate_light mutates var_dict['rgb']
    if MIX["ledger"] or MIX["capture_fp"] or MIX["capture_film"]:
        old = var_dict["rgb"]
        T_all = _col3(old, np.float32)
        T_act = T_all if active_is_all else T_all[idx]
        ctx["pre_T_active"] = T_act
        if MIX["capture_fp"]:
            ctx["pre_T_sha16"] = sha16(T_act)
    if MIX["capture_fp"] or MIX["capture_film"]:
        pos = var_dict.get("pos", None)
        if pos is not None and (MIX["capture_fp"] or MIX["ledger"]):
            p2 = _mig2(pos, np.float32)
            pf = np.floor(p2).astype(np.int16)
            ctx["pos_floor"] = pf if active_is_all else pf[idx]
    if "guiding_weight" in var_dict and (MIX["capture_fp"] or tag in MIX_TAGS):
        try:
            gwa = gather_var(var_dict["guiding_weight"])
            ctx["gw_sha16"] = sha16(gwa)
        except Exception:
            ctx["gw_sha16"] = None
    env_obj = scene.environment()
    ctx["camera_idx"] = int(getattr(env_obj, "camera_idx", -1))
    try:
        Wm = np.asarray(env_obj.world_transform().matrix, np.float64).reshape(4, 4)
        ctx["W_sha16"] = sha16(Wm)
    except Exception:
        ctx["W_sha16"] = None
    ctx["scale"] = float(getattr(env_obj, "gs_scale", 0.0))
    MIX["ctx"] = ctx
    MIX["pending"] = ctx
    orig_el = MIX["orig_el"]
    ret = orig_el(self, scene, var_dict)
    if not ctx["emitter_called"]:
        raise RuntimeError(f"emitter was not called in evaluate_light for tag {tag}")
    ctx["done_light"] = True
    return ret


def eval_sample_two510(self, sensor, block, _aovs_, rgb, valid_ray, det, aovs_,
                       aperture_sample, ray, active=None):
    import drjit as dr
    import mitsuba as mi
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
    if ctx is not None and (MIX["capture_fp"] or MIX["capture_film"] or MIX["ledger"]):
        uv = _mig2(ds.uv, np.float32)
        rw = _col3(ray_weight, np.float32)
        ctx["uv"] = uv
        ctx["rw"] = rw
        idx = ctx["idx"]
        uv_a = uv if ctx["active_is_all"] else uv[idx]
        rw_a = rw if ctx["active_is_all"] else rw[idx]
        us = np.floor(uv_a[:, 0]).astype(np.int64)
        vs = np.floor(uv_a[:, 1]).astype(np.int64)
        inrange = (us >= 0) & (us < W_IMG) & (vs >= 0) & (vs < H_IMG)
        off = uv_a - (np.floor(uv_a) + 0.5)
        boxw = (inrange & (np.abs(off[:, 0]) <= 0.5 + 1e-12) &
                (np.abs(off[:, 1]) <= 0.5 + 1e-12))
        pix = np.clip(us, 0, W_IMG - 1) + np.clip(vs, 0, H_IMG - 1) * W_IMG
        counts = np.bincount(pix[inrange], minlength=H_IMG * W_IMG).astype(np.int64)
        rec = {
            "batch": int(ctx["batch"]),
            "counts_sha16": sha16(counts),
            "count_min": int(counts.min()), "count_max": int(counts.max()),
            "count_ne_64": int((counts != 64).sum()),
            "count_zero": int((counts == 0).sum()),
            "inrange": int(inrange.sum()), "out_of_range": int((~inrange).sum()),
            "box_weight_not_one": int((boxw[inrange] == 0).sum()),
            "rw_not_one": int((np.abs(rw_a[:, 0] - 1.0) > 1e-7).sum()),
            "rw_chan_maxdiff": float(np.abs(rw_a - rw_a[:, :1]).max()),
            "uv_min": uv_a.min(0).tolist() if len(uv_a) else None,
            "uv_max": uv_a.max(0).tolist() if len(uv_a) else None,
        }
        if ctx.get("pos_floor") is not None:
            pf = ctx["pos_floor"].astype(np.float64)
            rec["uv_mismatch"] = int((np.floor(uv_a) != pf).any(1).sum())
        if ctx.get("obj_comp") is not None:
            obj_a = ctx["obj_comp"]
            if len(obj_a) != len(pix):
                raise RuntimeError("film active/valid length mismatch")
            co = np.bincount(pix[inrange & obj_a], minlength=H_IMG * W_IMG).astype(np.int64)
            cc = np.bincount(pix[inrange & ~obj_a], minlength=H_IMG * W_IMG).astype(np.int64)
            ca = np.bincount(pix[inrange], minlength=H_IMG * W_IMG).astype(np.int64)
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
    return None
