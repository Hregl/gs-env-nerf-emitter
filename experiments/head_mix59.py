"""§5.9 native diagnostic light modes Z/L (and O reference) inside the ellipse.

U = active & object_hit (valid_ray>0.5) & inside ellipse.
  O: U -> N, else A
  Z: U & (native A RGB exactly zero on all three channels) -> N, else A
  L: U & (native A RGB not all zero) -> N, else A
  A: original A; N: full NeRF.
Classification uses only native A values (orig_gs) and the A-metadata ellipse.
"""
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
import cross57_lib as L  # noqa: E402

MIX = {"mode": "A", "obj_comp": None, "strat_comp": None, "idx_comp": None,
       "el": None, "stats": {}, "call_stats": {}, "table": None}


def install(table_path, host="gs"):
    import drjit as dr
    import mitsuba as mi
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator

    t = dict(np.load(table_path))
    el = dict(cen=t["ell_cen"].astype(np.float64), u=t["ell_u"].astype(np.float64),
              f1=t["ell_f1"].astype(np.float64), f2=t["ell_f2"].astype(np.float64),
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    for k in ("u", "f1", "f2"):
        el[k] = el[k] / np.linalg.norm(el[k])
    MIX.update(el=el, table=t, obj_comp=None, idx_comp=None, stats={}, call_stats={})
    orig_gs = VonMisesFisherEmitter.eval

    def mig(x, dtype=np.float64):
        return np.asarray(dr.migrate(dr.detach(x), dr.AllocType.Host), dtype=dtype).reshape(-1).copy()

    def world_gl(self, p_w, w_w):
        inv = self.world_transform().inverse()
        pc = inv.transform_affine(p_w)
        dc = inv.transform_affine(-w_w)
        s = self.gs_scale
        P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                      (np.asarray(pc.y) * 2 - 1) * s], 1).astype(np.float64)
        D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1).astype(np.float64)
        return P, D

    def eval59(self, si, active=True):
        mode = MIX["mode"]
        if mode == "A":
            return orig_gs(self, si, active)
        if mode == "N":
            return NeRFEmitter.eval(self, si, active)
        is_mask = not isinstance(active, bool)
        full_n = dr.width(si.p)
        if is_mask:
            idx_all = dr.compress(active)
            n_comp = dr.width(idx_all)
            if n_comp == 0:
                return mi.Colorf(0.0) if hasattr(mi, "Colorf") else mi.Color3f(0.0)
            p_w = dr.gather(mi.Point3f, si.p, idx_all)
            w_w = dr.gather(mi.Vector3f, si.wi, idx_all)
            idx_host = mig(idx_all, np.int64)
        else:
            idx_all = None
            p_w, w_w = si.p, si.wi
            idx_host = None
            n_comp = full_n
        if MIX["idx_comp"] is None or len(MIX["idx_comp"]) != n_comp or (
                idx_host is not None and not np.array_equal(idx_host, MIX["idx_comp"])):
            raise RuntimeError("mix59 compressed active index desync")
        if MIX["obj_comp"] is None or len(MIX["obj_comp"]) != n_comp:
            raise RuntimeError("mix59 object label missing")
        P, D = world_gl(self, p_w, w_w)
        ok, _, _, _ = L.inside(P, D, MIX["el"])
        obj = np.asarray(MIX["obj_comp"], bool)
        U = ok & obj
        # native A on every compressed active row (same orig_gs path as A mode)
        si_a = mi.SurfaceInteraction3f()
        si_a.p = p_w
        si_a.wi = w_w
        A_all = orig_gs(self, si_a, True)
        st = MIX.setdefault("stats", {})
        st["calls"] = st.get("calls", 0) + 1
        st["n_active_comp"] = st.get("n_active_comp", 0) + int(n_comp)
        st["U"] = st.get("U", 0) + int(U.sum())
        sel = np.zeros(0, np.int64)
        zero_n = 0
        if U.any():
            subU = np.flatnonzero(U)
            srcU = dr.compress(mi.Bool(U))
            A_U = dr.gather(mi.Color3f, A_all, srcU)
            zb = dr.eq(A_U.x, mi.Float(0)) & dr.eq(A_U.y, mi.Float(0)) & dr.eq(A_U.z, mi.Float(0))
            zero_np = mig(zb, bool)
            zero_n = int(zero_np.sum())
            st["U_zero"] = st.get("U_zero", 0) + zero_n
            st["U_nonzero"] = st.get("U_nonzero", 0) + int(len(subU) - zero_n)
            if mode == "O":
                sel = subU
            elif mode == "Z":
                sel = subU[zero_np]
            elif mode == "L":
                sel = subU[~zero_np]
            else:
                raise ValueError("unknown mode " + str(mode))
        st["N_queries"] = st.get("N_queries", 0) + int(len(sel))
        st["partitions_complete"] = bool(
            int(st.get("U_zero", 0)) + int(st.get("U_nonzero", 0)) == int(st.get("U", 0)))
        col = dr.zeros(mi.Color3f, n_comp)
        dr.scatter(col, A_all, dr.arange(mi.UInt32, 0, n_comp))
        if len(sel):
            nmask = np.zeros(n_comp, bool)
            nmask[sel] = True
            srcN = dr.compress(mi.Bool(nmask))
            si_s = mi.SurfaceInteraction3f()
            si_s.p = dr.gather(mi.Point3f, p_w, srcN)
            si_s.wi = dr.gather(mi.Vector3f, w_w, srcN)
            Lsel = NeRFEmitter.eval(self, si_s, True)
            dr.scatter(col, Lsel, srcN)
        if idx_all is None:
            return col
        full = dr.zeros(mi.Color3f, full_n)
        dr.scatter(full, col, idx_all)
        return full

    orig_eval = ReparamSplitLightIntegrator.evaluate_light

    def eval_light59(self, scene, var_dict):
        if not MIX.get("_seen_hook"):
            MIX["_seen_hook"] = True
            print("[mix59] evaluate_light hook active", flush=True)
        act = dr.compress(var_dict["active_s"])
        valid = mig(dr.gather(mi.Float, mi.Float(var_dict["valid_ray"]), act))
        stv = getattr(self, "_strategy", None)
        strat = (mig(dr.gather(mi.Float, mi.Float(stv), act)) if stv is not None
                 else np.full(len(valid), -1.0))
        MIX["obj_comp"] = valid > 0.5
        MIX["strat_comp"] = strat
        MIX["idx_comp"] = mig(act, np.int64)
        return orig_eval(self, scene, var_dict)

    VonMisesFisherEmitter.eval = eval59
    ReparamSplitLightIntegrator.evaluate_light = eval_light59
