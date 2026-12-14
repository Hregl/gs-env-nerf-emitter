"""§5.7 light modes inside the fixed ellipse.

Modes (first letter = position source, second = direction source):
  A    original GS everywhere
  M    every active query inside the ellipse -> NeRF (reproduces §5.6)
  O    object-hit queries inside the ellipse -> NeRF; camera-direct -> A
  W    covered object-hit queries inside the ellipse -> NeRF; others -> A
  K    covered object-hit ellipse queries -> A * gain_K
  AA/NA/AN/NN  covered object-hit ellipse queries -> gain * P*D product

Camera-direct vs object-hit comes from the integrator's `valid_ray`
(object_hit = valid_ray > 0.5), cross-checked with strategy_id == 4.
Labels are gathered on the compressed active mask in evaluate_light and
consumed inside the emitter eval in the same compressed order.
"""
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
import cross57_lib as L  # noqa: E402

MIX = {"mode": "A", "stats": {}, "obj_comp": None, "strat_comp": None,
       "table": None, "gains": None, "el": None, "Pm": None, "Dm": None,
       "max_chord": 2 * np.sin(np.deg2rad(1.5))}


def install(table_path, gains_path=None, host="gs"):
    import drjit as dr
    import mitsuba as mi
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator

    t = dict(np.load(table_path))
    el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    xy = t["pos_xy"].astype(np.float64)
    Pm = {"A": L.Marginal(xy, t["PA"]), "N": L.Marginal(xy, t["PN"])}
    om = -t["dirs"]
    Dm = {"A": L.Marginal(om, t["DA"], max_dist=MIX["max_chord"]),
          "N": L.Marginal(om, t["DN"], max_dist=MIX["max_chord"])}
    gains = {}
    if gains_path is not None:
        gz = np.load(gains_path)
        gains = {k[len("gain_") + len(host) + 1:]: np.asarray(gz[k], np.float64)
                 for k in gz.files if k.startswith(f"gain_{host}_")}
    MIX.update(table=t, el=el, Pm=Pm, Dm=Dm, gains=gains)
    orig_gs = VonMisesFisherEmitter.eval

    def world_gl(self, p_w, w_w):
        inv = self.world_transform().inverse()
        pc = inv.transform_affine(p_w)
        dc = inv.transform_affine(-w_w)
        s = self.gs_scale
        P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                      (np.asarray(pc.y) * 2 - 1) * s], 1).astype(np.float64)
        D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1).astype(np.float64)
        return P, D

    def eval57(self, si, active=True):
        mode = MIX["mode"]
        if mode == "A":
            return orig_gs(self, si, active)
        # `active` is either the Python literal True or a mi.Bool mask.  Only a
        # mask may be compressed; treating True as a mask would evaluate the
        # full wavefront and desynchronise the per-sample labels.
        is_mask = not isinstance(active, bool)
        full_n = dr.width(si.p)
        if is_mask:
            idx_all = dr.compress(active)
            if dr.width(idx_all) == 0:
                return mi.Color3f(0.0)
            p_w = dr.gather(mi.Point3f, si.p, idx_all)
            w_w = dr.gather(mi.Vector3f, si.wi, idx_all)
        else:
            idx_all = None
            p_w, w_w = si.p, si.wi
        P, D = world_gl(self, p_w, w_w)
        n = len(P)
        ok_all, _, U_all, V_all = L.inside(P, D, MIX["el"])
        ins = ok_all
        obj = MIX["obj_comp"]
        if idx_all is not None and MIX.get("idx_comp") is not None:
            idx_host = np.asarray(dr.migrate(dr.detach(idx_all), dr.AllocType.Host))
            if not np.array_equal(idx_host, MIX["idx_comp"]):
                stx = MIX.setdefault("stats", {})
                stx["desync"] = stx.get("desync", 0) + 1
                obj = None
        if obj is None or len(obj) != n:
            st = MIX.get("strat_comp")
            obj = (np.asarray(st) != 4) if (st is not None and len(st) == n) else np.ones(n, bool)
        sup = np.zeros(n, bool)
        if mode in ("W", "K", "AA", "NA", "AN", "NN"):
            # coverage is only needed for inside object-hit candidates; querying
            # the marginals on the full wavefront is both slow and pointless
            cand = np.flatnonzero(ins & obj)
            if len(cand):
                xyn_c = np.stack([U_all[cand] / MIX["el"]["a"],
                                  V_all[cand] / MIX["el"]["b"]], 1)
                _, pcov = MIX["Pm"]["A"](xyn_c)
                _, dcov = MIX["Dm"]["A"](-D[cand])
                sup[cand[pcov & dcov]] = True
        if mode == "M":
            main = ins
        elif mode == "O":
            main = ins & obj
        else:
            main = ins & obj & sup
        st = MIX.setdefault("call_stats", {})
        st[mode] = st.get(mode, 0.0) + float(main.mean())
        st["inside"] = st.get("inside", 0.0) + float(ins.mean())
        st["inside_obj"] = st.get("inside_obj", 0.0) + float((ins & obj).mean())
        st["obj_all"] = st.get("obj_all", 0.0) + float(obj.mean())
        if mode in ("W", "K", "AA", "NA", "AN", "NN"):
            sel_all = ins & obj
            if sel_all.any():
                src_all = dr.compress(mi.Bool(sel_all))
                si_a = mi.SurfaceInteraction3f()
                si_a.p = dr.gather(mi.Point3f, p_w, src_all)
                si_a.wi = dr.gather(mi.Vector3f, w_w, src_all)
                La = np.asarray(orig_gs(self, si_a, True), np.float64)
                lum = np.maximum(La, 0) @ np.array([0.2126, 0.7152, 0.0722])
                st["bright_total"] = st.get("bright_total", 0.0) + float(lum.sum())
                st["bright_cov"] = st.get("bright_cov", 0.0) + float(lum[sup[sel_all]].sum())
        col = dr.zeros(mi.Color3f, n)
        if mode in ("K", "AA", "NA", "AN", "NN"):
            # products: no native eval needed
            if main.any():
                sel = np.flatnonzero(main)
                Pn, Dn = P[sel], D[sel]
                ok, xyn, _ = L.norm_coords(Pn, Dn, MIX["el"])
                om = -Dn
                pA, _ = MIX["Pm"]["A"](xyn)
                pN, _ = MIX["Pm"]["N"](xyn)
                dA, _ = MIX["Dm"]["A"](om)
                dN, _ = MIX["Dm"]["N"](om)
                fields = {"AA": pA * dA, "NA": pN * dA, "AN": pA * dN, "NN": pN * dN}
                g = MIX["gains"].get(mode)
                if g is None:
                    raise ValueError("missing gain_" + mode)
                src = dr.compress(mi.Bool(main))
                si_s = mi.SurfaceInteraction3f()
                si_s.p = dr.gather(mi.Point3f, p_w, src)
                si_s.wi = dr.gather(mi.Vector3f, w_w, src)
                if mode == "K":
                    v = np.asarray(orig_gs(self, si_s, True), np.float64)
                else:
                    v = fields[mode]
                Lsel = mi.Color3f(*(mi.Float((v * g[None, :])[:, i].astype(np.float32))
                                    for i in range(3)))
                dr.scatter(col, Lsel, src)
        elif main.any():
            src = dr.compress(mi.Bool(main))
            si_s = mi.SurfaceInteraction3f()
            si_s.p = dr.gather(mi.Point3f, p_w, src)
            si_s.wi = dr.gather(mi.Vector3f, w_w, src)
            Lsel = NeRFEmitter.eval(self, si_s, True)
            dr.scatter(col, Lsel, src)
        rest = ~main
        if rest.any():
            src = dr.compress(mi.Bool(rest))
            si_r = mi.SurfaceInteraction3f()
            si_r.p = dr.gather(mi.Point3f, p_w, src)
            si_r.wi = dr.gather(mi.Vector3f, w_w, src)
            Lr = orig_gs(self, si_r, True)
            dr.scatter(col, Lr, src)
        if idx_all is None:
            return col
        full = dr.zeros(mi.Color3f, full_n)
        dr.scatter(full, col, idx_all)
        return full

    orig_eval = ReparamSplitLightIntegrator.evaluate_light

    def eval_light57(self, scene, var_dict):
        if not MIX.get("_seen_hook"):
            MIX["_seen_hook"] = True
            print("[mix57] evaluate_light hook active", flush=True)
        try:
            act = dr.compress(var_dict["active_s"])
            valid = np.asarray(dr.migrate(
                dr.detach(dr.gather(mi.Float, mi.Float(var_dict["valid_ray"]), act)),
                dr.AllocType.Host))
            stv = getattr(self, "_strategy", None)
            strat = (np.asarray(dr.migrate(
                dr.detach(dr.gather(mi.Float, mi.Float(stv), act)), dr.AllocType.Host))
                     if stv is not None else np.full(len(valid), -1.0))
            MIX["obj_comp"] = valid > 0.5
            MIX["strat_comp"] = strat
            try:
                MIX["idx_comp"] = np.asarray(dr.migrate(
                    dr.detach(dr.compress(var_dict["active_s"])), dr.AllocType.Host))
            except Exception:
                MIX["idx_comp"] = None
            MIX["strategy"] = strat
            MIX["valid"] = valid
            st = MIX["stats"]
            st["calls"] = st.get("calls", 0) + 1
            st["n"] = st.get("n", 0) + int(len(valid))
            st["obj"] = st.get("obj", 0) + int((valid > 0.5).sum())
            st["cam"] = st.get("cam", 0) + int((strat == 4).sum())
            st["mismatch"] = st.get("mismatch", 0) + int(((strat == 4) != (valid < 0.5)).sum())
        except Exception as exc:
            print("[mix57] label gather failed:", repr(exc)[:160], flush=True)
            MIX["obj_comp"] = None
            MIX["strat_comp"] = None
        return orig_eval(self, scene, var_dict)

    VonMisesFisherEmitter.eval = eval57
    ReparamSplitLightIntegrator.evaluate_light = eval_light57
