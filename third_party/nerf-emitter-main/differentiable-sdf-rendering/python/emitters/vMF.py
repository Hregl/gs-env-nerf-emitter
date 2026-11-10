from typing import List

import drjit as dr
import mitsuba as mi
from emitters.nerf import NeRFEmitter

GS_EVAL_STATS = {"calls": 0, "N": 0, "active": 0}


class VonMisesFisherEmitter(NeRFEmitter):
    def __init__(self, props: mi.Properties):
        super().__init__(props)
        self.position = mi.Point3f(0.)
        self.weight = mi.Float(1.)
        self.std = mi.Float(1.)
        self.weight_warp = mi.DiscreteDistribution(self.weight)
        self.inv_var = 1.0 / dr.sqr(self.std)
        # Optional Gaussian-splat environment: when set, eval() queries the
        # GS radiance L_GS(x, w) instead of the NeRF emitter.  Sampling/pdf
        # stay the vMF proposal.
        self.gs_env = None
        self.gs_cfg = None
        self.gs_index = None
        self.gs_scale = 1.0

    def set_gs(self, gs, cfg, scene_scale: float, index=None):
        self.gs_env = gs
        self.gs_cfg = cfg
        self.gs_index = index
        self.gs_scale = float(scene_scale)

    def eval(self, si: mi.SurfaceInteraction3f, active: bool = True):
        if self.gs_env is None:
            return super().eval(si, active)
        from emitters.gs_env_op import gs_env_op
        from emitters.nerf import vector3f_2_tensor
        try:
            n = dr.width(si.p)
            na = int(dr.count(active))
            GS_EVAL_STATS["calls"] += 1
            GS_EVAL_STATS["N"] += n
            GS_EVAL_STATS["active"] += na
            c = GS_EVAL_STATS["calls"]
            if c <= 5 or c % 100 == 0:
                print(f"[gseval] call {c} N={n} active={na} "
                      f"total={GS_EVAL_STATS['N']} active_total={GS_EVAL_STATS['active']}",
                      flush=True)
        except Exception as exc:
            print(f"[gseval] stat fail: {exc}", flush=True)
        # canonical frame (undo the per-frame environment rotation)
        inv = self.world_transform().inverse()
        p = inv.transform_affine(si.p)
        d = inv.transform_affine(-si.wi)      # toward the light
        s = self.gs_scale
        # MI [0,1] -> GL [-s, s], then the mi2gl axis permutation
        px = (p.x * 2.0 - 1.0) * s
        py = (p.y * 2.0 - 1.0) * s
        pz = (p.z * 2.0 - 1.0) * s
        p_gl = mi.Point3f(pz, px, py)
        d_gl = mi.Vector3f(d.z, d.x, d.y)
        # Query only the active samples; the upstream evaluate_light calls
        # eval() on the whole wavefront before masking, so without this
        # gather/scatter almost all GS work is on inactive samples.
        is_mask = hasattr(active, 'IsDynamic')
        if is_mask:
            idx = dr.compress(active)
            n_act = dr.width(idx)
            if n_act == 0:
                return mi.Color3f(0.0)
            p_act = dr.gather(mi.Point3f, p_gl, idx)
            d_act = dr.gather(mi.Vector3f, d_gl, idx)
        else:
            idx = None
            p_act, d_act = p_gl, d_gl
        o_t = vector3f_2_tensor(p_act)
        d_t = vector3f_2_tensor(d_act)
        res = gs_env_op(o_t, d_t, self.gs_env, self.gs_cfg, self.gs_index)
        col_act = dr.unravel(mi.Color3f, res, order='F')
        if idx is None:
            return col_act
        col = dr.zeros(mi.Color3f, dr.width(si.p))
        dr.scatter(col, col_act, idx)
        return col

    def parameters_changed(self, keys: List[str] = []) -> None:
        if len(keys) == 0 or 'weight' in keys:
            self.weight_warp = mi.DiscreteDistribution(self.weight)
        if len(keys) == 0 or 'std' in keys:
            self.inv_var = 1.0 / dr.sqr(self.std)
        super().parameters_changed(keys)

    def sample_direction(self, it: mi.SurfaceInteraction3f, sample: mi.Point2f, active: bool = True):
        p = self.world_transform().inverse().transform_affine(it.p)
        index, sample_x_re = self.weight_warp.sample_reuse(sample.x, active=active)
        sample.x = sample_x_re
        sel_pos = dr.gather(mi.Point3f, self.position, index, active=active)
        sel_inv_var = dr.gather(mi.Float, self.inv_var, index, active=active)
        lobe = sel_pos - p
        lobe_norm = dr.norm(lobe)
        mu = lobe / lobe_norm
        frame = mi.Frame3f(mu)
        kappa = lobe_norm * sel_inv_var
        d = mi.warp.square_to_von_mises_fisher(sample, kappa)
        d = frame.to_world(d)
        d = self.world_transform().transform_affine(d)
        d = dr.normalize(d)

        # Needed when the reference point is on the sensor, which is not part of the bbox
        radius = dr.maximum(self.m_bsphere.radius, dr.norm(it.p - self.m_bsphere.center))
        dist = 2. * radius

        ds = mi.DirectionSample3f()
        ds.p = it.p + d * dist
        ds.n = -d
        ds.uv = 0.
        ds.time = it.time
        ds.delta = False
        ds.emitter = mi.EmitterPtr(self)
        ds.d = d
        ds.dist = dist
        ds.pdf = self.pdf_direction(it, ds, active=active)

        weight = mi.Spectrum(0.)
        return ds, weight & active

    def traverse(self, callback: mi.TraversalCallback) -> None:
        super().traverse(callback)
        callback.put_parameter('position', self.position, flags=mi.ParamFlags.Differentiable)
        callback.put_parameter('weight', self.weight, flags=mi.ParamFlags.Differentiable)
        callback.put_parameter('std', self.std, flags=mi.ParamFlags.Differentiable)

    def pdf_direction(self, it: mi.Interaction3f, ds: mi.DirectionSample3f, active: bool = True) -> mi.Float:
        d = self.world_transform().inverse().transform_affine(ds.d)
        d = dr.normalize(d)
        p = self.world_transform().inverse().transform_affine(it.p)
        i = mi.Int(0)
        pdf_sum = mi.Float(0.)
        loop = mi.Loop("Mixture PDF", state=lambda: (i, pdf_sum))
        while loop(i < self.weight_warp.size()):
            lobe = dr.gather(mi.Point3f, self.position, i) - p
            lobe_norm = dr.norm(lobe)
            mu = lobe / lobe_norm
            # TODO handle the case when lobe_norm equals 0
            frame = mi.Frame3f(mu)
            kappa = lobe_norm * dr.gather(mi.Float, self.inv_var, i)
            pdf_sum += mi.warp.square_to_von_mises_fisher_pdf(
                frame.to_local(d), kappa) * self.weight_warp.eval_pmf_normalized(i, active=active)
            i += 1
        return pdf_sum & active
