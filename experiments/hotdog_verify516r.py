"""§5.16R Hotdog light verification and lights516.json freeze.

Checks on the frozen calibration object (CAL, step 2319) and the built
A0/HJ/HU assets before formal training:
  1. native kernel closure on frames 0002/0052/0102/0152: actual camera rays,
     actual object/light-evaluation rays from the native render wavefront,
     far origins (fallback), angular poles, angular-bin / support / radius
     boundaries; against an independent full traversal over all 4608
     Gaussians in float64.  No missed hits, equal valid non-tied IDs, radiance
     relative L1 <= 1e-8.
  2. direction coefficients set to a constant DC (all four columns equal to
     the A0 near emission) reproduce A0.
  3. smooth non-tied fixed-hit analytic VJP vs autograd rel L1 <= 1e-6 and
     vs central differences <= 1e-4 (direction J path and A0/C4 path).
  4. response prediction vs native raw RGB under separate near and shell
     perturbations (zero, 0.8x, fixed random nonnegative) on the four frames,
     full image and foreground rel L1 <= 1e-4; near-zero denominators listed
     separately; light/state switch-back round trips.
  5. native light-switch cache/fallback round trip, pure-GS routing (zero
     neural emitter calls during GS query/VJP/render), forward/backward timing
     and finite gradients.
  6. no test frame, no NeRF supervision, no Head/Teapot light is read/used.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, sys, time
from pathlib import Path

T0 = time.time()
import hotdog_common516r as C
C.setup_runtime()
import numpy as np
import torch
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr
import hotdog_guard516r as G
import hotdog_light516r as L
import bedroom516 as B16
from gs_env.query import QueryConfig

FRAMES = ["0002", "0052", "0102", "0152"]
N = 4608
VER_SPP = 64
VER_NB = 1
VER_SEED = 2001
TOL_CLOSURE = 1e-8
TOL_VJP = 1e-6
TOL_FD = 1e-4
TOL_PERT = 1e-4
RAND_SHELL_SEED = 51604
RAND_NEAR_SEED = 51603
Y = np.array([0.2126, 0.7152, 0.0722], np.float64)
HEAD_DKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
NEURAL = {"calls": 0, "rays": 0}


def rel_l1(a, b, mask=None):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if mask is not None:
        a = a[mask]
        b = b[mask]
    den = float(np.abs(b).sum())
    num = float(np.abs(a - b).sum())
    return {"rel_l1": (num / den) if den > 1e-300 else None,
            "abs_sum": num, "den_l1": den,
            "max_abs": float(np.abs(a - b).max()) if a.size else 0.0}


def rel_l1_t(a, b):
    a = a.detach().double()
    b = b.detach().double()
    den = float(b.abs().sum())
    num = float((a - b).abs().sum())
    return {"rel_l1": (num / den) if den > 1e-300 else None,
            "abs_sum": num, "den_l1": den,
            "max_abs": float((a - b).abs().max()) if a.numel() else 0.0}


def install_neural_counter():
    from emitters.nerf import NeRFEmitter
    if getattr(NeRFEmitter.eval, "_verify516r_counted", False):
        return
    orig = NeRFEmitter.eval

    def counted(self, si, active=True):
        NEURAL["calls"] += 1
        try:
            NEURAL["rays"] += int(dr.width(si.p))
        except Exception:
            pass
        return orig(self, si, active)

    counted._verify516r_counted = True
    NeRFEmitter.eval = counted


def canonical_from_camera_rays(o_w, d_w, Wmat, s):
    """World camera rays -> canonical GL (P,D), same convention as A0 build."""
    inv = np.linalg.inv(Wmat)
    ph = np.concatenate([np.asarray(o_w, np.float64),
                         np.ones((len(o_w), 1))], 1) @ inv.T
    dh = np.concatenate([np.asarray(d_w, np.float64),
                         np.zeros((len(d_w), 1))], 1) @ inv.T
    pc, dc = ph[:, :3], dh[:, :3]
    P = np.stack([(pc[:, 2] * 2 - 1) * s, (pc[:, 0] * 2 - 1) * s,
                  (pc[:, 1] * 2 - 1) * s], 1)
    D = np.stack([dc[:, 2], dc[:, 0], dc[:, 1]], 1)
    return P, D


class Verify:
    def __init__(self, args):
        self.args = args
        self.geom_t, self.geom_meta = C.load_geometry_meta()
        self.ns = int(self.geom_t["n_shell"])
        self.nl = int(self.geom_t["n_local"])
        if self.ns + self.nl != N:
            raise RuntimeError(("geometry split", self.ns, self.nl))
        self.a0_path = C.LIGHT_DIR / "A0.pt"
        self.hu_path = C.LIGHT_DIR / "HU.pt"
        self.j_path = C.LIGHT_DIR / "J.npz"
        for p in (self.a0_path, self.hu_path, self.j_path):
            if not p.exists():
                raise RuntimeError(("missing frozen light asset", str(p)))
        self.a0_sha = C.sha256_file(self.a0_path)
        self.hu_sha = C.sha256_file(self.hu_path)
        self.jfile_sha = C.sha256_file(self.j_path)
        self.a0_ck = torch.load(str(self.a0_path), map_location="cpu", weights_only=False)
        self.hu_ck = torch.load(str(self.hu_path), map_location="cpu", weights_only=False)
        z = np.load(str(self.j_path), allow_pickle=False)
        self.Cj = np.asarray(z["C"], np.float64)
        self.f1 = np.asarray(z["f1"], np.float64).reshape(3)
        self.f2 = np.asarray(z["f2"], np.float64).reshape(3)
        self.wdir = float(z["width"])
        self.dkey = C.direction_key(self.Cj, self.f1, self.f2, self.wdir)
        if self.dkey == HEAD_DKEY:
            raise RuntimeError("Head direction key reused")
        if self.Cj.shape != (self.nl, 4, 3) or not np.isfinite(self.Cj).all() or self.Cj.min() < 0:
            raise RuntimeError(("direction coeff shape", self.Cj.shape))
        if abs(np.linalg.norm(self.f1) - 1) > 1e-9 or abs(np.linalg.norm(self.f2) - 1) > 1e-9 \
                or abs(float(self.f1 @ self.f2)) > 1e-9 or abs(self.wdir - C.WIDTH) > 1e-12:
            raise RuntimeError("direction axes/width")
        # geometry and near preservation
        for k in ("centers", "scales", "quats", "opacities"):
            if not torch.equal(self.a0_ck[k].cpu(), self.hu_ck[k].cpu()) or \
                    not torch.equal(self.hu_ck[k].cpu(), self.geom_t[k].cpu()):
                raise RuntimeError(("light geometry mismatch", k))
        sh_a = self.a0_ck["sh"].double()
        sh_h = self.hu_ck["sh"].double()
        if not torch.equal(sh_a[self.ns:], sh_h[self.ns:]):
            raise RuntimeError("HU changed near SH rows")
        if sh_a.shape[1] > 1 and not torch.equal(sh_a[:self.ns, 1:], sh_h[:self.ns, 1:]):
            raise RuntimeError("HU changed non-DC SH rows")
        self.e_a0 = np.maximum(0.5 + C.C0 * sh_a[:, 0, :].numpy(), 0.0)
        self.e_hu = np.maximum(0.5 + C.C0 * sh_h[:, 0, :].numpy(), 0.0)
        if not np.array_equal(self.e_a0[self.ns:], self.e_hu[self.ns:]):
            raise RuntimeError("HU changed near emission")
        self.cal_cfg = Path(args.cal_config).resolve()
        if not self.cal_cfg.exists():
            raise RuntimeError(("missing calibration config", str(self.cal_cfg)))
        self.cal_ckpt = self.cal_cfg.parent / "nerfstudio_models" / "step-000002319.ckpt"
        if not self.cal_ckpt.exists():
            raise RuntimeError(("missing calibration checkpoint", str(self.cal_ckpt)))
        install_neural_counter()
        self.neural_render_calls = 0

    # ------------------------------------------------------------- setup
    def setup(self):
        t_s = time.time()
        entry = L.load_analysis_pipeline(
            self.cal_cfg, 2319, light_path=self.a0_path,
            direction_path=self.j_path, expected_light_sha=self.a0_sha,
            expected_dir_key=self.dkey, geom_t=self.geom_t, guard_mode="train")
        self.entry = entry
        self.pipeline = entry["pipeline"]
        self.scene = entry["scene"]
        self.dm = entry["dm"]
        self.rot = entry["rot"]
        self.env = entry["env"]
        self.qc = entry["qc"]
        self.qcfg = self.env.gs_cfg
        if self.qc is None or self.qc is not getattr(self.env.gs_env, "_shell_cuda", None):
            raise RuntimeError("query object is not the attached ShellCuda")
        if self.qc.dir_key != self.dkey:
            raise RuntimeError("direction key not installed")
        if self.qc.keep_all is not True:
            raise RuntimeError("keep_all boundary not active")
        if int(self.qc.near_min) != self.ns or int(self.qc.n_s) != self.ns:
            raise RuntimeError(("ShellCuda near/shell split", self.qc.near_min,
                                self.qc.n_s, self.ns))
        if not torch.equal(self.qc.shell_global.long(),
                           torch.arange(self.ns, device="cuda")):
            raise RuntimeError("ShellCuda shell id order")
        if not torch.equal(self.qc.near_global.long(),
                           torch.arange(self.ns, N, device="cuda")):
            raise RuntimeError("ShellCuda near id order")
        self.bf = self.qc.bf
        self.sensor_gen = L.sensor_setup(entry)
        self.setup_s = time.time() - t_s
        self.e_hu_shell_t = torch.as_tensor(self.e_hu[:self.ns], dtype=torch.float64,
                                            device="cuda")
        self.e_a0_shell_t = torch.as_tensor(self.e_a0[:self.ns], dtype=torch.float64,
                                            device="cuda")
        self.e_a0_near_t = torch.as_tensor(self.e_a0[self.ns:], dtype=torch.float64,
                                           device="cuda")
        self.e_hu_near_t = torch.as_tensor(self.e_hu[self.ns:], dtype=torch.float64,
                                           device="cuda")
        self.cj_t = torch.as_tensor(self.Cj, dtype=torch.float64, device="cuda")
        # HU differs from A0 only in shell DC (verified in __init__); install the
        # frozen HU shell emission into the loaded A0-bound query.
        self.set_shell_e(self.e_hu[:self.ns])
        self.e_s_orig = self.qc.e_s.detach().clone()
        self.bf_e_orig = self.bf.e.detach().clone()
        if not torch.equal(self.e_s_orig, self.e_hu_shell_t):
            raise RuntimeError("qc shell emission != HU shell")
        if not torch.equal(self.qc.e_n, self.e_a0_near_t):
            raise RuntimeError("loaded qc near emission != A0 near")
        # source/path record
        self.setup_rec = {
            "cal_config": str(self.cal_cfg),
            "cal_config_sha256": C.sha256_file(self.cal_cfg),
            "cal_checkpoint": str(self.cal_ckpt),
            "cal_checkpoint_sha256": C.sha256_file(self.cal_ckpt),
            "light_path": str(self.a0_path), "light_sha256": self.a0_sha,
            "hu_shell_overlay_sha256": self.hu_sha,
            "direction_path": str(self.j_path), "direction_file_sha256": self.jfile_sha,
            "direction_key": self.dkey,
            "A0_sha256": self.a0_sha,
            "n_shell": self.ns, "n_local": self.nl,
            "keep_all": bool(self.qc.keep_all), "near_min": int(self.qc.near_min),
            "n_s": int(self.qc.n_s), "qcfg": {
                "max_depth": int(self.qcfg.max_depth),
                "alpha_clamp": float(self.qcfg.alpha_clamp),
                "transmittance_cutoff": float(self.qcfg.transmittance_cutoff)},
            "setup_s": self.setup_s,
            "guard": G.summary(),
            "neural_calls_during_setup": int(NEURAL["calls"]),
        }

    # ------------------------------------------------------- state helpers
    def set_shell_e(self, e_np):
        t = torch.as_tensor(np.ascontiguousarray(e_np), dtype=torch.float64, device="cuda")
        self.qc.e_s.copy_(t)
        self.bf.e[:self.ns].copy_(t)

    def restore_hu_j(self):
        self.set_shell_e(self.e_hu[:self.ns])
        self.qc.set_direction(self.Cj, self.f1, self.f2, self.wdir, key=self.dkey)
        if self.qc.dir_key != self.dkey:
            raise RuntimeError("direction restore failed")
        self.qc.bf.e[self.ns:].copy_(self.e_a0_near_t)

    # -------------------------------------------------- reference kernels
    def _emission(self, ids, ids_for_e, is_local, B, shell_e_t, near_coef_t, near_e_t):
        """Per-hit emission [m,2,3] from fixed ids and (optionally) B [m,4]."""
        ns = self.ns
        safe_n = (ids_for_e - ns).clamp(0, self.nl - 1)
        safe_s = ids_for_e.clamp(0, ns - 1)
        e_shell = shell_e_t[safe_s]
        if near_coef_t is not None:
            e_near = torch.einsum("mk,mnkc->mnc", B, near_coef_t[safe_n])
        else:
            e_near = near_e_t[safe_n]
        return torch.where(is_local[:, :, None], e_near[:, :, :], e_shell[:, :, :])

    def ref_compose(self, o, d, ids2, valid_raw, keep, shell_e_t, near_coef_t=None,
                    near_e_t=None, axes=None, width=None):
        """Differentiable float64 two-hit reference matching the native kernel."""
        m = o.shape[0]
        ids = ids2.long()
        valid_raw = valid_raw.bool()
        keep = keep.bool()
        a = (d * d).sum(1).clamp_min(1e-30)
        is_local = ids >= self.ns
        safe = torch.where(valid_raw, ids, torch.zeros_like(ids))
        loc_n = (safe - self.ns).clamp(0, self.nl - 1)
        loc_s = safe.clamp(0, self.ns - 1)
        c = torch.where(is_local[:, :, None],
                        self.qc.cen_n[loc_n], self.qc.cen_s[loc_s])
        s2 = torch.where(is_local, self.qc.sig2_n[loc_n], self.qc.sig2_s[loc_s])
        op = torch.where(is_local, self.qc.opac_n[loc_n], self.qc.opac_s[loc_s])
        v = o[:, None, :] - c
        b = (v * d[:, None, :]).sum(-1)
        tp = -b / a[:, None]
        p = v + tp[..., None] * d[:, None, :]
        dens = torch.exp(-0.5 * (p * p).sum(-1) / s2)
        alpha = torch.clamp(op * dens, max=float(self.qcfg.alpha_clamp))
        if near_coef_t is not None:
            ax = axes if axes is not None else torch.as_tensor(
                np.stack([self.f1, self.f2]), dtype=torch.float64, device=o.device)
            wdt = float(width if width is not None else self.wdir)
            dn = d.norm(dim=1, keepdim=True).clamp_min(1e-30)
            u = d / dn
            s = torch.tanh(-(u @ ax[0]) / wdt)
            t = torch.tanh(-(u @ ax[1]) / wdt)
            B = 0.25 * torch.stack([(1 - s) * (1 - t), (1 - s) * (1 + t),
                                    (1 + s) * (1 - t), (1 + s) * (1 + t)], 1)
        else:
            B = None
        e_hit = self._emission(ids, safe, is_local, B, shell_e_t, near_coef_t, near_e_t)
        beta = torch.ones(m, dtype=torch.float64, device=o.device)
        alive = torch.ones(m, dtype=torch.bool, device=o.device)
        Lout = torch.zeros(m, 3, dtype=torch.float64, device=o.device)
        vout = torch.zeros(m, 2, dtype=torch.bool, device=o.device)
        cutoff = float(self.qcfg.transmittance_cutoff)
        for s in (0, 1):
            ok = valid_raw[:, s] & alive & (ids[:, s] >= 0)
            w = beta * alpha[:, s]
            w = torch.where(ok & (~is_local[:, s] | keep), w,
                            torch.zeros_like(w))
            Lout = Lout + w[:, None] * e_hit[:, s]
            vout[:, s] = ok
            beta_new = torch.where(ok, beta * (1.0 - alpha[:, s]), beta)
            alive = alive & ~(ok & (beta_new <= cutoff))
            beta = beta_new
        return Lout, vout, alpha

    def brute_reference(self, O, D, shell_e_t, near_coef_t=None, near_e_t=None,
                        chunk=256, want_details=False):
        m = O.shape[0]
        dev = O.device
        Lref = torch.empty((m, 3), dtype=torch.float64, device=dev)
        vref = torch.zeros((m, 2), dtype=torch.bool, device=dev)
        vraw = torch.zeros((m, 2), dtype=torch.bool, device=dev)
        idref = torch.zeros((m, 2), dtype=torch.long, device=dev)
        tie = torch.zeros(m, dtype=torch.bool, device=dev)
        gap = torch.full((m,), float("inf"), dtype=torch.float64, device=dev)
        disc_margin = torch.full((m,), float("inf"), dtype=torch.float64, device=dev)
        keep_ref = torch.ones(m, dtype=torch.bool, device=dev)
        bf = self.bf
        for st in range(0, m, chunk):
            en = min(st + chunk, m)
            oc, dc = O[st:en], D[st:en]
            c = bf.centers[None].expand(en - st, -1, -1)
            t, v = bf._hit(oc, dc, c, bf.sigma2[None].expand(en - st, -1),
                           bf.support2[None].expand(en - st, -1))
            tinf = torch.where(v, t, torch.full_like(t, float("inf")))
            vals, idx = torch.topk(tinf, 3, dim=1, largest=False, sorted=True)
            valid2 = torch.isfinite(vals[:, :2])
            ids2 = torch.where(valid2, idx[:, :2], torch.zeros_like(idx[:, :2]))
            tie_c = (valid2[:, 0] & (vals[:, 0] == vals[:, 1]))
            tie_c = tie_c | (valid2[:, 1] & torch.isfinite(vals[:, 2])
                             & (vals[:, 1] == vals[:, 2]))
            # third-vs-second finite gap (inf when fewer than 2 finite hits)
            gap_c = torch.where(valid2[:, 1] & torch.isfinite(vals[:, 2]),
                                (vals[:, 2] - vals[:, 1]) / vals[:, 1].clamp_min(1e-30),
                                torch.full((en - st,), float("inf"),
                                           dtype=torch.float64, device=dev))
            keep = self.qc._keep(oc, dc)
            Lc, vc, alpha = self.ref_compose(
                oc, dc, ids2, valid2, keep, shell_e_t, near_coef_t=near_coef_t,
                near_e_t=near_e_t)
            # disc margin for selected raw hits
            a = (dc * dc).sum(1).clamp_min(1e-30)
            ids_safe = torch.where(valid2, ids2, torch.zeros_like(ids2))
            cen_all = bf.centers[ids_safe]
            sup_all = bf.support2[ids_safe]
            vv = oc[:, None, :] - cen_all
            bb = (vv * dc[:, None, :]).sum(-1)
            cc = (vv * vv).sum(-1) - sup_all
            disc = bb * bb - a[:, None] * cc
            rel_disc = disc / (bb * bb + (a[:, None] * cc).abs() + 1e-30)
            rel_disc = torch.where(valid2, rel_disc,
                                   torch.full_like(rel_disc, float("inf")))
            dm_c = torch.where(valid2, rel_disc, torch.full_like(rel_disc, float("inf")))
            dm_min = dm_c.min(dim=1).values
            Lref[st:en] = Lc
            vref[st:en] = vc
            vraw[st:en] = valid2
            idref[st:en] = ids2
            tie[st:en] = tie_c
            gap[st:en] = gap_c
            disc_margin[st:en] = dm_min
            keep_ref[st:en] = keep
        if want_details:
            return {"L": Lref, "valid": vref, "raw_valid": vraw,
                    "ids": idref, "tie": tie, "gap": gap,
                    "disc_margin": disc_margin, "keep": keep_ref}
        return Lref, vref, idref, tie, keep_ref

    # -------------------------------------------------------- closure suite
    def closure_compare(self, O, D, shell_e_t, near_coef_t=None, near_e_t=None):
        out, aux = self.qc.forward(O, D, self.qcfg)
        ref = self.brute_reference(O, D, shell_e_t, near_coef_t=near_coef_t,
                                   near_e_t=near_e_t, want_details=True)
        ker_ids = aux["ids"].long()
        ker_valid = aux["valid"].bool()
        ker_keep = aux["keep"].bool()
        ker_fb = aux["fb"].bool()
        vref = ref["valid"]; idref = ref["ids"]; tie = ref["tie"]
        vraw = ref["raw_valid"]
        # native fallback reports raw top-2 validity; main kernel reports
        # cutoff-processed validity.  Reference mirrors the chosen native path.
        exp_valid = torch.where(ker_fb[:, None], vraw, vref)
        nt = ~tie
        valid_mismatch_all = (ker_valid != exp_valid).any(1)
        valid_mismatch_nt = valid_mismatch_all & nt
        id_mismatch = ((ker_valid != exp_valid).any(1)
                       | (ker_valid & (ker_ids != idref)).any(1))
        id_mismatch_nt = id_mismatch & nt
        miss0 = exp_valid[:, 0] & ~ker_valid[:, 0]
        miss1 = exp_valid[:, 1] & ~ker_valid[:, 1]
        miss_nt = (miss0 | miss1) & nt
        keep_mismatch = (ker_keep != ref["keep"])
        rad_all = rel_l1_t(out, ref["L"])
        rad_nt = rel_l1_t(out[nt], ref["L"][nt]) if bool(nt.any()) else {
            "rel_l1": None, "max_abs": 0.0, "abs_sum": 0.0, "den_l1": 0.0}
        rad_fb = (rel_l1_t(out[ker_fb], ref["L"][ker_fb]) if bool(ker_fb.any())
                  else {"rel_l1": None, "max_abs": 0.0, "abs_sum": 0.0, "den_l1": 0.0})
        rec = {
            "n_rays": int(len(O)),
            "n_tied": int(tie.sum()), "n_non_tied": int(nt.sum()),
            "n_fallback": int(ker_fb.sum()),
            "missed_hit0": int(miss0.sum()), "missed_hit1": int(miss1.sum()),
            "missed_non_tied": int(miss_nt.sum()),
            "valid_mismatch_non_tied": int(valid_mismatch_nt.sum()),
            "id_mismatch_non_tied": int(id_mismatch_nt.sum()),
            "keep_mismatch": int(keep_mismatch.sum()),
            "radiance_all": rad_all, "radiance_non_tied": rad_nt,
            "radiance_fallback": rad_fb,
            "dir_calls_delta": int(self.qc.dir_calls),
            "pass": bool(int(miss0.sum()) == 0 and int(miss1.sum()) == 0
                         and int(valid_mismatch_nt.sum()) == 0
                         and int(id_mismatch_nt.sum()) == 0
                         and int(keep_mismatch.sum()) == 0
                         and rad_all["rel_l1"] is not None
                         and rad_all["rel_l1"] <= TOL_CLOSURE),
        }
        return rec

    def generate_synthetic_rays(self, rng, n_each=1024):
        ns = self.ns
        # far / boundary origins, including fallback region beyond 0.6 and 1.5
        radii = np.array([0.0, 0.05, 0.3, 0.55, 0.59, 0.5999, 0.6, 0.6001,
                          0.61, 0.8, 1.1, 1.45, 1.4999, 1.5, 1.5001, 2.0, 3.0],
                         np.float64)
        rad = rng.choice(radii, size=n_each)
        u = rng.normal(size=(n_each, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        O_far = u * rad[:, None]
        # directions: half random, half aimed at random Gaussian centres
        D_far = rng.normal(size=(n_each, 3))
        D_far /= np.linalg.norm(D_far, axis=1, keepdims=True)
        cen_all = self.geom_t["centers"].detach().cpu().numpy().astype(np.float64)
        aim = rng.integers(0, N, size=n_each)
        dd = cen_all[aim] - O_far
        nd = np.linalg.norm(dd, axis=1, keepdims=True)
        far_cond = ((np.arange(n_each) % 2 == 1) & (nd[:, 0] > 1e-9))[:, None]
        D_far = np.where(far_cond,
                         dd / np.maximum(nd, 1e-9), D_far)
        # poles of angular bins: directions near +/- z
        eps_p = 10.0 ** rng.uniform(-8, -2, size=n_each)
        sign = np.where(np.arange(n_each) % 2 == 0, 1.0, -1.0)
        lat = rng.normal(size=(n_each, 2))
        lat /= np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-12)
        D_pole = np.stack([eps_p * lat[:, 0], eps_p * lat[:, 1], sign], 1)
        D_pole /= np.linalg.norm(D_pole, axis=1, keepdims=True)
        O_in = rng.normal(size=(n_each, 3))
        O_in /= np.linalg.norm(O_in, axis=1, keepdims=True)
        O_in *= (rng.random(n_each) * 0.58)[:, None]
        # angular bin boundaries (azimuth and elevation) and poles exact
        n_az = int(self.qc.n_az); n_el = int(self.qc.n_el)
        ia = rng.integers(0, n_az, size=n_each)
        ie = rng.integers(1, n_el - 1, size=n_each)
        daz = (10.0 ** rng.uniform(-8, -4, size=n_each)) * rng.choice([-1.0, 1.0], size=n_each)
        delv = (10.0 ** rng.uniform(-8, -4, size=n_each)) * rng.choice([-1.0, 1.0], size=n_each)
        az = (ia + 0.5 * 0 + rng.integers(0, 2, size=n_each)) * (2 * math.pi / n_az) + daz
        el = (-math.pi / 2) + ie * (math.pi / n_el) + delv
        el = np.clip(el, -math.pi / 2 + 1e-9, math.pi / 2 - 1e-9)
        D_ang = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                          np.sin(el)], 1)
        O_ang = rng.normal(size=(n_each, 3))
        O_ang /= np.linalg.norm(O_ang, axis=1, keepdims=True)
        O_ang *= (rng.random(n_each) * 0.58)[:, None]
        # Gaussian 3-sigma support boundary rays
        gi = rng.integers(0, N, size=n_each)
        cen_g = cen_all[gi]
        sup = np.sqrt(9.0 * self.bf.sigma2.detach().cpu().numpy().astype(np.float64)[gi])
        O_sup = rng.normal(size=(n_each, 3))
        O_sup /= np.linalg.norm(O_sup, axis=1, keepdims=True)
        O_sup *= (rng.random(n_each) * 0.58)[:, None]
        to_c = cen_g - O_sup
        dist = np.linalg.norm(to_c, axis=1, keepdims=True)
        dir_c = to_c / np.maximum(dist, 1e-9)
        perp = rng.normal(size=(n_each, 3))
        perp -= (perp * dir_c).sum(1, keepdims=True) * dir_c
        perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-12)
        off = (1.0 + rng.choice([-1.0, 1.0], size=n_each)
               * (10.0 ** rng.uniform(-7, -3, size=n_each))) * sup
        targ = cen_g + perp * off[:, None]
        D_sup = targ - O_sup
        D_sup /= np.maximum(np.linalg.norm(D_sup, axis=1, keepdims=True), 1e-12)
        parts = {
            "far_origins": (O_far, D_far),
            "poles": (O_in, D_pole),
            "angular_bins": (O_ang, D_ang),
            "support_edges": (O_sup, D_sup),
        }
        return parts

    # -------------------------------------------------- response capture
    def capture_frame(self, frame, rng):
        j, idx_img, fname = L.train_frame_index(self.entry, frame)
        self.rot.apply_sdf_scene(self.scene, idx_img)
        sensor = self.sensor_gen(j)
        self.rot.apply_mi_sensor(sensor, idx_img)
        cap = L.RenderCapture(self.entry)
        try:
            cap.reset()
            neural0 = int(NEURAL["calls"])
            img = L.mi_render(self.pipeline, self.scene, sensor,
                              VER_SEED, VER_SEED + VER_NB)
            torch.cuda.synchronize()
            self.neural_render_calls += int(NEURAL["calls"] - neural0)
            raw = np.asarray(img, np.float64)[..., :3]
            if raw.shape != (512, 512, 3):
                raise RuntimeError(("capture raw shape", raw.shape))
            ctx = cap.ctx; uv = cap.uv
            cap.ctx = None; cap.uv = None
        finally:
            cap.restore()
        if ctx is None or uv is None:
            raise RuntimeError(("capture hooks missing", frame))
        n_all = ctx["n_all"]
        if uv.shape != (n_all, 2) or ctx["pre"].shape != (n_all, 3) or \
                ctx["p"].shape != (n_all, 3) or ctx["wi"].shape != (n_all, 3) or \
                ctx["active"].shape != (n_all,):
            raise RuntimeError(("capture shapes", frame))
        us = np.floor(uv[:, 0]).astype(np.int64)
        vs = np.floor(uv[:, 1]).astype(np.int64)
        inr = (us >= 0) & (us < 512) & (vs >= 0) & (vs < 512)
        pix = np.clip(us, 0, 511) + np.clip(vs, 0, 511) * 512
        counts = np.bincount(pix[inr], minlength=512 * 512).astype(np.int64)
        act = ctx["active"].astype(bool)
        sel = np.flatnonzero(inr & act)
        if len(sel) == 0:
            raise RuntimeError(("capture selected zero", frame))
        pix_sel = pix[sel].astype(np.int64)
        p_sel = ctx["p"][sel].astype(np.float64)
        wi_sel = ctx["wi"][sel].astype(np.float64)
        T_sel = ctx["pre"][sel].astype(np.float64)
        W = ctx["W"]; scale = float(ctx["scale"])
        P, D = L.gl_bundle(p_sel, wi_sel, W, scale)
        D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-30)
        obj_sel = rng.choice(len(P), size=min(4096, len(P)), replace=False)
        obj_rays = (P[obj_sel].copy(), D[obj_sel].copy())
        # ---- prediction accumulation ----
        e_hu_shell = self.e_hu_shell_t
        e_hu_np = self.e_hu[:self.ns]
        cj_np = self.Cj
        # fixed random nonnegative perturbations
        med_s = np.array([np.median(e_hu_np[e_hu_np[:, c] > 0, c])
                          if (e_hu_np[:, c] > 0).any() else 0.0 for c in range(3)])
        mag_s = np.maximum(3.0 * med_s, 1e-4)
        de_rand = np.random.default_rng(RAND_SHELL_SEED).random((self.ns, 3)) * mag_s[None, :]
        med_n = np.array([np.median(cj_np[cj_np[:, :, c] > 0, c])
                          if (cj_np[:, :, c] > 0).any() else 0.0 for c in range(3)])
        mag_n = np.maximum(3.0 * med_n, 1e-4)
        dC_rand = np.random.default_rng(RAND_NEAR_SEED).random((self.nl, 4, 3)) * mag_n[None, None, :]
        shell_mod = {"zero": np.zeros_like(e_hu_np),
                     "scale08": 0.8 * e_hu_np,
                     "rand": e_hu_np + de_rand}
        near_mod = {"zero": np.zeros_like(cj_np),
                    "scale08": 0.8 * cj_np,
                    "rand": cj_np + dC_rand}
        shell_deltas = {k: torch.as_tensor(v - e_hu_np, dtype=torch.float64,
                                           device="cuda")
                        for k, v in shell_mod.items()}
        near_deltas = {k: torch.as_tensor(v - cj_np, dtype=torch.float64,
                                          device="cuda")
                       for k, v in near_mod.items()}
        pred_base = torch.zeros((512 * 512, 3), dtype=torch.float64, device="cuda")
        pred_shell_delta = {k: torch.zeros_like(pred_base) for k in shell_mod}
        pred_near_delta = {k: torch.zeros_like(pred_base) for k in near_mod}
        bf = self.bf
        clamp = float(self.qcfg.alpha_clamp)
        cutoff = float(self.qcfg.transmittance_cutoff)
        P_t = torch.as_tensor(P, dtype=torch.float64, device="cuda")
        D_t = torch.as_tensor(D, dtype=torch.float64, device="cuda")
        T_t = torch.as_tensor(T_sel, dtype=torch.float64, device="cuda")
        pix_t = torch.as_tensor(pix_sel, dtype=torch.long, device="cuda")
        cnt_t = torch.as_tensor(counts[pix_sel].astype(np.float64), dtype=torch.float64,
                                device="cuda")
        if bool((cnt_t <= 0).any()):
            raise RuntimeError("selected sample with zero film count")
        fac_all = T_t / (cnt_t[:, None] * float(VER_NB))
        CH = 131072
        n_sel = len(P)
        n_fb = 0
        for st in range(0, n_sel, CH):
            en = min(st + CH, n_sel)
            Pc, Dc = P_t[st:en], D_t[st:en]
            out, aux = self.qc.forward(Pc, Dc, self.qcfg)
            n_fb += int(aux["fb"].sum().item())
            ids = aux["ids"].long()
            valid = aux["valid"].bool()
            keep = aux["keep"].bool()
            safe = ids.clamp_min(0)
            alpha = bf._density_alpha(Pc, Dc, bf.centers[safe], bf.sigma2[safe],
                                      bf.opac[safe], clamp)
            alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
            a0 = alpha[:, 0]
            beta0 = 1.0 - a0
            alive1 = beta0 > cutoff
            w0 = torch.where(valid[:, 0], a0, torch.zeros_like(a0))
            w1 = torch.where(valid[:, 1] & alive1, beta0 * alpha[:, 1],
                             torch.zeros_like(a0))
            isn0 = ids[:, 0] >= self.ns; isn1 = ids[:, 1] >= self.ns
            w0 = torch.where(isn0 & ~keep, torch.zeros_like(w0), w0)
            w1 = torch.where(isn1 & ~keep, torch.zeros_like(w1), w1)
            dn = Dc.norm(dim=1, keepdim=True).clamp_min(1e-30)
            u = Dc / dn
            f1t = torch.as_tensor(self.f1, dtype=torch.float64, device="cuda")
            f2t = torch.as_tensor(self.f2, dtype=torch.float64, device="cuda")
            s_ = torch.tanh(-(u @ f1t) / self.wdir)
            t_ = torch.tanh(-(u @ f2t) / self.wdir)
            B = 0.25 * torch.stack([(1 - s_) * (1 - t_), (1 - s_) * (1 + t_),
                                    (1 + s_) * (1 - t_), (1 + s_) * (1 + t_)], 1)
            fac = fac_all[st:en]
            pixc = pix_t[st:en]
            loc_n0 = (ids[:, 0] - self.ns).clamp(0, self.nl - 1)
            loc_n1 = (ids[:, 1] - self.ns).clamp(0, self.nl - 1)
            loc_s0 = ids[:, 0].clamp(0, self.ns - 1)
            loc_s1 = ids[:, 1].clamp(0, self.ns - 1)
            en0 = torch.einsum("mk,mkc->mc", B, self.cj_t[loc_n0])
            en1 = torch.einsum("mk,mkc->mc", B, self.cj_t[loc_n1])
            es0 = self.e_hu_shell_t[loc_s0]
            es1 = self.e_hu_shell_t[loc_s1]
            e0 = torch.where(isn0[:, None], en0, es0)
            e1 = torch.where(isn1[:, None], en1, es1)
            mb0 = w0 > 0
            mb1 = w1 > 0
            if bool(mb0.any()):
                c = (fac[mb0] * w0[mb0, None]) * e0[mb0]
                pred_base.index_add_(0, pixc[mb0], c)
                for k, de in shell_deltas.items():
                    mk = mb0 & (~isn0)
                    if bool(mk.any()):
                        pred_shell_delta[k].index_add_(
                            0, pixc[mk], (fac[mk] * w0[mk, None]) * de[ids[mk, 0]])
                for k, dC in near_deltas.items():
                    mk = mb0 & isn0
                    if bool(mk.any()):
                        ed = torch.einsum("mk,mkc->mc", B[mk], dC[loc_n0[mk]])
                        pred_near_delta[k].index_add_(
                            0, pixc[mk], (fac[mk] * w0[mk, None]) * ed)
            if bool(mb1.any()):
                c = (fac[mb1] * w1[mb1, None]) * e1[mb1]
                pred_base.index_add_(0, pixc[mb1], c)
                for k, de in shell_deltas.items():
                    mk = mb1 & (~isn1)
                    if bool(mk.any()):
                        pred_shell_delta[k].index_add_(
                            0, pixc[mk], (fac[mk] * w1[mk, None]) * de[ids[mk, 1]])
                for k, dC in near_deltas.items():
                    mk = mb1 & isn1
                    if bool(mk.any()):
                        ed = torch.einsum("mk,mkc->mc", B[mk], dC[loc_n1[mk]])
                        pred_near_delta[k].index_add_(
                            0, pixc[mk], (fac[mk] * w1[mk, None]) * ed)
        raw = raw.reshape(-1, 3)
        pb = pred_base.detach().cpu().numpy()
        preds = {}
        for kind, dct in (("near", pred_near_delta), ("shell", pred_shell_delta)):
            for k in ("zero", "scale08", "rand"):
                d = dct[k].detach().cpu().numpy()
                preds[f"{kind}_{k}"] = {
                    "delta": d,
                    "pure": pb + d,
                    "from_native": raw + d,
                }
        # fg mask from actual training mask
        import cv2
        msk = cv2.imread(str(C.DATA / "masks" / f"{frame}.png"), cv2.IMREAD_UNCHANGED)
        if msk is None or msk.shape[:2] != (512, 512):
            raise RuntimeError(("mask read", frame))
        if msk.ndim == 3:
            msk = msk[:, :, 0]
        fg = (msk > 127).reshape(-1)
        return {
            "j": j, "idx_img": idx_img, "sensor": sensor, "raw": raw,
            "counts": counts, "n_sel": int(n_sel), "fallback_rays": int(n_fb),
            "obj_rays": obj_rays, "pred_base": pb, "preds": preds,
            "fg": fg, "shell_mod": shell_mod, "near_mod": near_mod,
            "shell_deltas": shell_deltas, "near_deltas": near_deltas,
            "perturbation": {
                "rand_shell_seed": RAND_SHELL_SEED, "rand_near_seed": RAND_NEAR_SEED,
                "median_positive_shell": med_s.tolist(), "mag_shell": mag_s.tolist(),
                "median_positive_near": med_n.tolist(), "mag_near": mag_n.tolist(),
                "near_delta_formula": "u*max(3*median_positive(C),1e-4) shape (n_local,4,3)",
                "shell_delta_formula": "u*max(3*median_positive(e_shell),1e-4) shape (n_shell,3)",
            },
        }

    def native_render(self, sensor):
        n0 = int(NEURAL["calls"])
        img = L.mi_render(self.pipeline, self.scene, sensor,
                          VER_SEED, VER_SEED + VER_NB)
        torch.cuda.synchronize()
        self.neural_render_calls += int(NEURAL["calls"] - n0)
        return np.asarray(img, np.float64)[..., :3].reshape(-1, 3)

    # ------------------------------------------------------------- VJP
    def smooth_rays(self, O, D, shell_e_t, near_coef_t=None, near_e_t=None,
                    max_n=4096):
        """Select smooth non-tied fixed-hit rays from a candidate pool."""
        out, aux = self.qc.forward(O, D, self.qcfg)
        bf = self.bf
        ids = aux["ids"].long(); valid = aux["valid"].bool()
        keep = aux["keep"].bool(); fb = aux["fb"].bool()
        clamp = float(self.qcfg.alpha_clamp)
        cutoff = float(self.qcfg.transmittance_cutoff)
        safe = ids.clamp_min(0)
        alpha = bf._density_alpha(O, D, bf.centers[safe], bf.sigma2[safe],
                                  bf.opac[safe], clamp)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        ref = self.brute_reference(O, D, shell_e_t, near_coef_t=near_coef_t,
                                   near_e_t=near_e_t, want_details=True)
        tie = ref["tie"]; gap = ref["gap"]; dm = ref["disc_margin"]
        ok = (~fb) & (~tie) & valid[:, 0]
        # both valid or valid_raw1 false
        two = valid[:, 0] & valid[:, 1]
        raw2 = ref["valid"][:, 1]
        beta0 = 1.0 - alpha[:, 0]
        single = valid[:, 0] & (~raw2) & ((beta0 > cutoff) | (beta0 < 0.9 * cutoff))
        ok = ok & (two | single)
        # alpha smooth on valid hits
        a_ok = torch.ones_like(ok)
        for s in (0, 1):
            vs = valid[:, s]
            a_ok = a_ok & (~vs | ((alpha[:, s] > 1e-7)
                                  & (alpha[:, s] < 0.99 * clamp)))
        # for two-hit valid, beta1 well above cutoff
        beta1 = 1.0 - alpha[:, 0]
        ok = ok & a_ok & ((~valid[:, 1]) | (beta1 > cutoff * 1.01))
        ok = ok & (dm > 1e-6) & (gap > 1e-4)
        idx = torch.nonzero(ok).flatten()
        if len(idx) > max_n:
            idx = idx[:max_n]
        return idx, out, aux, alpha, ref

    def vjp_tests(self, O, D, label, state="HU_J"):
        """Autograd VJP and central-difference tests on smooth non-tied rays."""
        if len(O) == 0:
            return {"error": "no candidate rays"}
        if state == "HU_J":
            sh_e, coef_t, ne_t = self.e_hu_shell_t, self.cj_t, None
        else:
            sh_e, coef_t, ne_t = self.e_a0_shell_t, None, self.e_a0_near_t
        idx, out, aux, alpha, ref = self.smooth_rays(
            O, D, sh_e, near_coef_t=coef_t, near_e_t=ne_t)
        if len(idx) < 8:
            return {"error": "too few smooth rays", "n_smooth": int(len(idx))}
        Os = O[idx].contiguous(); Ds = D[idx].contiguous()
        out, aux = self.qc.forward(Os, Ds, self.qcfg)
        n = len(Os)
        gen = torch.Generator(device="cuda"); gen.manual_seed(516)
        G = torch.randn((n, 3), dtype=torch.float64, device="cuda", generator=gen)
        neural0 = int(NEURAL["calls"])
        go, gd = self.qc.backward(Os, Ds, G, aux, self.qcfg)
        neural_bwd = int(NEURAL["calls"] - neural0)
        # autograd reference with fixed kernel ids/valid/keep
        oa = Os.clone().requires_grad_(True)
        da = Ds.clone().requires_grad_(True)
        if state == "HU_J":
            La, _, _ = self.ref_compose(oa, da, aux["ids"], aux["valid"],
                                        aux["keep"], self.e_hu_shell_t,
                                        near_coef_t=self.cj_t)
        else:
            La, _, _ = self.ref_compose(oa, da, aux["ids"], aux["valid"],
                                        aux["keep"], self.e_a0_shell_t,
                                        near_e_t=self.e_a0_near_t)
        gao, gad = torch.autograd.grad(La, (oa, da), G)
        rec = {
            "label": label, "state": state, "n_smooth": int(n),
            "grad_abs_sum": float(G.abs().sum()),
            "analytic_go_finite": bool(torch.isfinite(go).all()),
            "analytic_gd_finite": bool(torch.isfinite(gd).all()),
            "neural_calls_in_backward": int(neural_bwd),
            "vs_autograd_o": rel_l1_t(go, gao),
            "vs_autograd_d": rel_l1_t(gd, gad),
        }
        rec["autograd_pass"] = bool(
            rec["analytic_go_finite"] and rec["analytic_gd_finite"]
            and rec["neural_calls_in_backward"] == 0
            and rec["vs_autograd_o"]["rel_l1"] is not None
            and rec["vs_autograd_o"]["rel_l1"] <= TOL_VJP
            and rec["vs_autograd_d"]["rel_l1"] is not None
            and rec["vs_autograd_d"]["rel_l1"] <= TOL_VJP)
        # central differences on a subset, stability-filtered
        nf = min(64, n)
        of, df = Os[:nf], Ds[:nf]
        gf = G[:nf]
        gen2 = torch.Generator(device="cuda"); gen2.manual_seed(5162)
        uo = torch.randn((nf, 3), dtype=torch.float64, device="cuda", generator=gen2)
        uo = uo / uo.norm(dim=1, keepdim=True)
        ud = torch.randn((nf, 3), dtype=torch.float64, device="cuda", generator=gen2)
        ud = ud / ud.norm(dim=1, keepdim=True)
        eps = 1e-5
        gof, gdf = go[:nf], gd[:nf]
        fd_rec = {}
        for name, u, grad_part in (("o", uo, gof), ("d", ud, gdf)):
            vals = []
            for sgn in (+1.0, -1.0):
                if name == "o":
                    oo, dd = of + sgn * eps * u, df
                else:
                    oo, dd = of, df + sgn * eps * u
                Lp, auxp = self.qc.forward(oo.contiguous(), dd.contiguous(), self.qcfg)
                vals.append((Lp, auxp))
            Lp, auxp = vals[0]; Lm, auxm = vals[1]
            stable = (auxp["ids"] == aux["ids"][:nf]).all(1) & \
                     (auxp["valid"] == aux["valid"][:nf]).all(1) & \
                     (auxp["keep"] == aux["keep"][:nf]).all(0) & \
                     (auxp["fb"] == aux["fb"][:nf]).all(0) & \
                     (auxm["ids"] == aux["ids"][:nf]).all(1) & \
                     (auxm["valid"] == aux["valid"][:nf]).all(1) & \
                     (auxm["keep"] == aux["keep"][:nf]).all(0) & \
                     (auxm["fb"] == aux["fb"][:nf]).all(0)
            fd_deriv = ((Lp - Lm) * gf).sum(1) / (2 * eps)
            an_deriv = (grad_part * u).sum(1)
            if bool(stable.any()):
                err = fd_deriv[stable] - an_deriv[stable]
                den = float(an_deriv[stable].abs().sum())
                r = {"n_stable": int(stable.sum()), "n_unstable": int((~stable).sum()),
                     "rel_l1": float(err.abs().sum() / max(den, 1e-30)),
                     "max_abs": float(err.abs().max()),
                     "analytic_abs_sum": den}
                r["pass"] = bool(r["rel_l1"] <= TOL_FD)
            else:
                r = {"n_stable": 0, "n_unstable": int((~stable).sum()),
                     "rel_l1": None, "max_abs": None, "pass": False}
            fd_rec[name] = r
        rec["central_difference"] = {"eps": eps, "o": fd_rec["o"], "d": fd_rec["d"]}
        rec["fd_pass"] = bool(fd_rec["o"].get("pass") and fd_rec["d"].get("pass"))
        rec["pass"] = bool(rec["autograd_pass"] and rec["fd_pass"])
        return rec

    # ------------------------------------------------------- timing/route
    def timing_checks(self, O, D):
        nt = min(1 << 18, len(O))
        Ot = O[:nt].contiguous(); Dt = D[:nt].contiguous()
        def timed_fwd(on, reps=5):
            if not on:
                self.qc.clear_direction()
            else:
                self.qc.set_direction(self.Cj, self.f1, self.f2, self.wdir, key=self.dkey)
            for _ in range(2):
                self.qc.forward(Ot, Dt, self.qcfg)
            torch.cuda.synchronize()
            nbase = int(NEURAL["calls"])
            e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
            e0.record()
            for _ in range(reps):
                self.qc.forward(Ot, Dt, self.qcfg)
            e1.record(); torch.cuda.synchronize()
            ne = int(NEURAL["calls"]) - nbase
            return float(e0.elapsed_time(e1)) / reps, ne
        off_ms, ne0 = timed_fwd(False)
        on_ms, ne1 = timed_fwd(True)
        # backward timing on direction state
        self.qc.set_direction(self.Cj, self.f1, self.f2, self.wdir, key=self.dkey)
        nb = min(32768, len(Ot))
        Ob, Db = Ot[:nb], Dt[:nb]
        out, aux = self.qc.forward(Ob, Db, self.qcfg)
        G = torch.randn_like(out)
        for _ in range(2):
            self.qc.backward(Ob, Db, G, aux, self.qcfg)
        torch.cuda.synchronize()
        nbase_b = int(NEURAL["calls"])
        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
        e0.record()
        reps = 5
        for _ in range(reps):
            self.qc.backward(Ob, Db, G, aux, self.qcfg)
        e1.record(); torch.cuda.synchronize()
        bwd_ms = float(e0.elapsed_time(e1)) / reps
        ne_bwd = int(NEURAL["calls"]) - nbase_b
        self.restore_hu_j()
        return {
            "n_rays_forward": int(nt), "forward_dir_off_ms": off_ms,
            "forward_dir_on_ms": on_ms, "dir_on_over_off": on_ms / max(off_ms, 1e-9),
            "n_rays_backward": int(nb), "direction_vjp_ms": bwd_ms,
            "neural_calls_fwd_off": ne0, "neural_calls_fwd_on": ne1,
            "neural_calls_bwd": ne_bwd,
            "pass": bool(ne0 == 0 and ne1 == 0 and ne_bwd == 0
                         and math.isfinite(off_ms) and math.isfinite(on_ms)
                         and math.isfinite(bwd_ms)),
        }

    def roundtrip_checks(self, O, D):
        """Light/direction switch-back, cache key changes, fallback path."""
        self.restore_hu_j()
        out0, aux0 = self.qc.forward(O, D, self.qcfg)
        key0 = self.qc.dir_key
        fb0 = aux0["fb"].bool()
        # switch to A0 (shell A0, direction cleared)
        self.set_shell_e(self.e_a0[:self.ns])
        self.qc.clear_direction()
        outA, auxA = self.qc.forward(O, D, self.qcfg)
        # back to HU/J
        self.restore_hu_j()
        out1, aux1 = self.qc.forward(O, D, self.qcfg)
        # alternate direction coefficients then restore
        C_alt = self.Cj.copy()
        C_alt[0, 0, 0] += 0.01
        key_alt = C.direction_key(C_alt, self.f1, self.f2, self.wdir)
        self.qc.set_direction(C_alt, self.f1, self.f2, self.wdir, key=key_alt)
        out_alt, _ = self.qc.forward(O, D, self.qcfg)
        self.qc.set_direction(self.Cj, self.f1, self.f2, self.wdir, key=self.dkey)
        out2, aux2 = self.qc.forward(O, D, self.qcfg)
        # fallback path under direction: force a subset through _fallback
        nf = min(256, len(O))
        sel = torch.arange(nf, device="cuda")
        fbm = torch.zeros(len(O), dtype=torch.bool, device="cuda")
        fbm[sel] = True
        ids_f, valid_f, out_f = self.qc._fallback(
            fbm, O, D, aux0["ids"].clone(), aux0["valid"].clone(), out0.clone(), self.qcfg)
        Lref_fb, vref_fb, idref_fb, tie_fb, keep_fb = self.brute_reference(
            O[sel], D[sel], self.e_hu_shell_t, near_coef_t=self.cj_t)
        # update ids/valid effects: _fallback recomputes exact top2; compare output
        rec = {
            "n_rays": int(len(O)), "n_fallback_hu_j": int(fb0.sum()),
            "key_initial": key0,
            "switch_to_A0_dir_key": self.qc.dir_key if False else None,
            "switch_back_bitwise_out": bool(torch.equal(out0, out1)),
            "switch_back_maxabs": float((out0 - out1).abs().max()),
            "switch_back_ids_equal": bool(torch.equal(aux0["ids"], aux1["ids"])),
            "switch_back_valid_equal": bool(torch.equal(aux0["valid"], aux1["valid"])),
            "switch_back_fb_equal": bool(torch.equal(aux0["fb"], aux1["fb"])),
            "alt_key_differs": bool(key_alt != self.dkey),
            "alt_output_differs": bool(not torch.equal(out0, out_alt)),
            "alt_output_maxabs": float((out0 - out_alt).abs().max()),
            "restore_after_alt_bitwise": bool(torch.equal(out0, out2)),
            "restore_key_matches": bool(self.qc.dir_key == self.dkey),
            "fallback_forced_n": int(nf),
            "fallback_vs_forward_subset_maxabs": float(
                (out_f[sel] - out0[sel]).abs().max()),
            "fallback_vs_reference": rel_l1_t(out_f[sel], Lref_fb),
            "pass": bool(torch.equal(out0, out1) and torch.equal(aux0["ids"], aux1["ids"])
                         and torch.equal(aux0["valid"], aux1["valid"])
                         and key_alt != self.dkey and not torch.equal(out0, out_alt)
                         and torch.equal(out0, out2) and self.qc.dir_key == self.dkey
                         and float((out_f[sel] - out0[sel]).abs().max()) <= 1e-12
                         and float((out_f[sel] - Lref_fb).abs().max()) <= 1e-12),
        }
        return rec

    # ------------------------------------------------------------- main run
    def run(self):
        self.setup()
        out = {
            "plan_sha256": C.sha256_file(C.R / "plan516r.json"),
            "protocol": "Hotdog §5.16R light/direction/shell verification before lights516.json",
            "setup": self.setup_rec,
            "constants": {
                "closure_frames": FRAMES, "ver_spp": VER_SPP, "ver_nb": VER_NB,
                "ver_seed": VER_SEED, "tol_closure": TOL_CLOSURE,
                "tol_vjp": TOL_VJP, "tol_fd": TOL_FD, "tol_pert": TOL_PERT,
                "rand_shell_seed": RAND_SHELL_SEED, "rand_near_seed": RAND_NEAR_SEED,
                "head_dkey": HEAD_DKEY, "direction_key": self.dkey,
            },
            "frames": {},
            "pass": {},
        }
        frame_rays = {}
        vjp_pool_O = []; vjp_pool_D = []
        rng_master = np.random.default_rng(516)
        # pretraining dependency witness
        u0_w = C.R / "logs" / "fit42_u0" / "u0_witness.json"
        if u0_w.exists():
            uw = C.read(u0_w)
            out["pretraining_dependency"] = {
                "note": "fit seed 42 u0 pretraining used to construct analysis pipeline "
                        "and calibration object; no neural emitter in GS query/render",
                "witness_path": str(u0_w),
                "witness_sha256": C.sha256_file(u0_w),
                "checkpoint_sha256": uw.get("checkpoint_sha256"),
                "pretrain_wall_s": uw.get("pretrain_wall_s"),
                "gpu_peak_mib": uw.get("gpu_peak_mib"),
                "host_peak_rss_mib": uw.get("host_peak_rss_mib"),
            }
        for fi, frame in enumerate(FRAMES):
            tf = time.time()
            print(f"[verify] frame {frame} capture start", flush=True)
            rng_f = np.random.default_rng(5160 + fi)
            cap = self.capture_frame(frame, rng_f)
            sensor = cap["sensor"]
            # camera rays for this frame (actual train camera, transformed)
            n_cam = 2048
            px = rng_f.random(n_cam); py = rng_f.random(n_cam)
            rays, _ = sensor.sample_ray(0.0, 0.0,
                                        mi.Point2f(px.astype(np.float32),
                                                   py.astype(np.float32)),
                                        mi.Point2f(0.5, 0.5))
            W = np.asarray(self.env.world_transform().matrix, np.float64).reshape(4, 4)
            s_scale = float(self.pipeline.scene_scale)
            Pc, Dc = canonical_from_camera_rays(
                np.asarray(rays.o).reshape(-1, 3),
                np.asarray(rays.d).reshape(-1, 3), W, s_scale)
            Dc = Dc / np.maximum(np.linalg.norm(Dc, axis=1, keepdims=True), 1e-30)
            # native variants
            raw_base = cap["raw"]
            fg = cap["fg"]
            counts = cap["counts"]
            pred_base = cap["pred_base"]
            pert_rec = {}
            variation_pass = True
            self.restore_hu_j()
            # ensure base state shell is HU + direction J
            raw_restore = None
            for kind in ("shell", "near"):
                mods = cap["shell_mod"] if kind == "shell" else cap["near_mod"]
                for name in ("zero", "scale08", "rand"):
                    if kind == "shell":
                        self.set_shell_e(mods[name])
                        self.qc.set_direction(self.Cj, self.f1, self.f2,
                                              self.wdir, key=self.dkey)
                    else:
                        self.set_shell_e(self.e_hu[:self.ns])
                        C_m = mods[name]
                        k_m = C.direction_key(C_m, self.f1, self.f2, self.wdir)
                        self.qc.set_direction(C_m, self.f1, self.f2,
                                              self.wdir, key=k_m)
                    native_v = self.native_render(sensor)
                    predkey = f"{kind}_{name}"
                    pred = cap["preds"][predkey]
                    validpix = counts > 0
                    nearzero = (counts > 0) & (counts <= 4)
                    tiny = np.abs(native_v).sum(-1) < 1e-8
                    m_full = validpix
                    m_fg = fg & validpix
                    pred_from_native = pred["from_native"]
                    pred_pure = pred["pure"]
                    r = {
                        "native_raw_sha256": C.sha256_arr(native_v.astype(np.float32)),
                        "full": rel_l1(pred_from_native, native_v, m_full),
                        "fg": rel_l1(pred_from_native, native_v, m_fg),
                        "full_all_pixels": rel_l1(pred_from_native, native_v),
                        "pure_response_full": rel_l1(pred_pure, native_v, m_full),
                        "pure_response_fg": rel_l1(pred_pure, native_v, m_fg),
                        "denominators": {
                            "counts_zero_pixels": int((~validpix).sum()),
                            "counts_le4_pixels": int(nearzero.sum()),
                            "tiny_native_pixels": int(tiny.sum()),
                            "counts_min": int(counts[validpix].min()) if validpix.any() else 0,
                            "counts_max": int(counts.max()),
                            "near_zero_full": rel_l1(pred_from_native, native_v, nearzero)
                            if nearzero.any() else None,
                            "near_zero_fg": rel_l1(pred_from_native, native_v,
                                                   fg & nearzero) if (fg & nearzero).any() else None,
                            "tiny_native_full": rel_l1(pred_from_native, native_v, tiny)
                            if tiny.any() else None,
                        },
                        "delta": {
                            "pred_abs_sum": float(np.abs(pred["delta"]).sum()),
                            "native_delta_abs_sum": float(np.abs(native_v - raw_base).sum()),
                            "delta_vs_native_change_full": rel_l1(
                                pred["delta"], native_v - raw_base, m_full),
                            "delta_vs_native_change_fg": rel_l1(
                                pred["delta"], native_v - raw_base, m_fg),
                        },
                    }
                    r["pass"] = bool(
                        r["full"]["rel_l1"] is not None and r["full"]["rel_l1"] <= TOL_PERT
                        and r["fg"]["rel_l1"] is not None and r["fg"]["rel_l1"] <= TOL_PERT
                        and r["full_all_pixels"]["rel_l1"] is not None
                        and r["full_all_pixels"]["rel_l1"] <= TOL_PERT)
                    variation_pass = variation_pass and r["pass"]
                    pert_rec[predkey] = r
                    print(f"[verify] {frame} {predkey} full={r['full']['rel_l1']:.3e} "
                          f"fg={r['fg']['rel_l1']:.3e} pure={r['pure_response_full']['rel_l1']} "
                          f"pass={r['pass']}", flush=True)
            # restore base light and verify native switch-back
            self.restore_hu_j()
            raw_restore = self.native_render(sensor)
            restore_rec = {
                "rel_l1": rel_l1(raw_restore, raw_base),
                "bitwise_equal_frac": float(np.mean(raw_restore == raw_base)),
                "max_abs": rel_l1(raw_restore, raw_base)["max_abs"],
            }
            restore_ok = bool((restore_rec["rel_l1"]["rel_l1"] is not None
                               and restore_rec["rel_l1"]["rel_l1"] <= 1e-7)
                              or restore_rec["max_abs"] <= 1e-7)
            base_pred_rec = {
                "pure_response_vs_native_full": rel_l1(pred_base, raw_base, counts > 0),
                "pure_response_vs_native_fg": rel_l1(pred_base, raw_base, fg & (counts > 0)),
            }
            # ---- closure ray pool for this frame ----
            syn = self.generate_synthetic_rays(rng_f, n_each=1024)
            O_list = [torch.as_tensor(Pc, dtype=torch.float64, device="cuda"),
                      torch.as_tensor(cap["obj_rays"][0], dtype=torch.float64, device="cuda")]
            D_list = [torch.as_tensor(Dc, dtype=torch.float64, device="cuda"),
                      torch.as_tensor(cap["obj_rays"][1], dtype=torch.float64, device="cuda")]
            for k in ("far_origins", "poles", "angular_bins", "support_edges"):
                O_list.append(torch.as_tensor(syn[k][0], dtype=torch.float64, device="cuda"))
                D_list.append(torch.as_tensor(syn[k][1], dtype=torch.float64, device="cuda"))
            Of = torch.cat(O_list, 0).contiguous()
            Df = torch.cat(D_list, 0).contiguous()
            frame_rays[frame] = (Of, Df)
            vjp_pool_O.append(torch.as_tensor(Pc, dtype=torch.float64, device="cuda"))
            vjp_pool_D.append(torch.as_tensor(Dc, dtype=torch.float64, device="cuda"))
            vjp_pool_O.append(torch.as_tensor(cap["obj_rays"][0], dtype=torch.float64,
                                              device="cuda"))
            vjp_pool_D.append(torch.as_tensor(cap["obj_rays"][1], dtype=torch.float64,
                                              device="cuda"))
            # ---- closure: A0 light ----
            cl = {}
            self.restore_hu_j()
            # A0 state
            self.set_shell_e(self.e_a0[:self.ns])
            self.qc.clear_direction()
            cl["A0"] = self.closure_compare(Of, Df, self.e_a0_shell_t,
                                            near_e_t=self.e_a0_near_t)
            # A0 query output saved for DC reproduction
            out_A0, aux_A0 = self.qc.forward(Of, Df, self.qcfg)
            # DC direction coefficients on A0 shell/near
            C_dc = np.repeat(self.e_a0[self.ns:, None, :], 4, axis=1)
            key_dc = C.direction_key(C_dc, self.f1, self.f2, self.wdir)
            self.qc.set_direction(C_dc, self.f1, self.f2, self.wdir, key=key_dc)
            out_dc, aux_dc = self.qc.forward(Of, Df, self.qcfg)
            dc_rec = {
                "key": key_dc,
                "vs_A0": rel_l1_t(out_dc, out_A0),
                "bitwise_equal_frac": float((out_dc == out_A0).double().mean().item()),
                "ids_equal": bool(torch.equal(aux_dc["ids"], aux_A0["ids"])),
                "valid_equal": bool(torch.equal(aux_dc["valid"], aux_A0["valid"])),
                "keep_equal": bool(torch.equal(aux_dc["keep"], aux_A0["keep"])),
            }
            dc_rec["pass"] = bool(
                dc_rec["vs_A0"]["rel_l1"] is not None
                and dc_rec["vs_A0"]["rel_l1"] <= 1e-12)
            cl["direction_DC_reproduces_A0"] = dc_rec
            # HU/J state closure
            self.restore_hu_j()
            cl["HU_J"] = self.closure_compare(Of, Df, self.e_hu_shell_t,
                                              near_coef_t=self.cj_t)
            # objective ray-source breakdown counts
            cl["ray_sources"] = {
                "camera": n_cam, "object_wavefront_subsample": int(len(cap["obj_rays"][0])),
                **{k: int(len(syn[k][0])) for k in syn},
                "total": int(len(Of)),
            }
            frame_ok = bool(all(cl[k]["pass"] for k in ("A0", "HU_J"))
                            and cl["direction_DC_reproduces_A0"]["pass"]
                            and variation_pass and restore_ok)
            out["frames"][frame] = {
                "rays": {"total": int(len(Of)), "camera": n_cam,
                         "object": int(len(cap["obj_rays"][0])),
                         **{k: int(len(syn[k][0])) for k in syn}},
                "capture": {"n_selected": cap["n_sel"],
                            "fallback_rays": cap["fallback_rays"],
                            "counts_min": int(counts[counts > 0].min()),
                            "counts_max": int(counts.max()),
                            "raw_sha256": C.sha256_arr(raw_base.astype(np.float32))},
                "perturbation": pert_rec,
                "homogeneous_pass": bool(variation_pass),
                "base_prediction": base_pred_rec,
                "native_switch_back": restore_rec,
                "native_switch_back_ok": restore_ok,
                "closure": cl,
                "n_neural_during_render": int(self.neural_render_calls),
                "pass": frame_ok,
                "wall_s": float(time.time() - tf),
            }
            print(f"[verify] {frame} DONE pass={frame_ok} A0_rad={cl['A0']['radiance_all']['rel_l1']:.3e} "
                  f"J_rad={cl['HU_J']['radiance_all']['rel_l1']:.3e} "
                  f"DC={dc_rec['vs_A0']['rel_l1']:.3e} wall={time.time()-tf:.1f}s", flush=True)
            # save partial
            C.dump(C.jsonify(out), C.LIGHT_DIR / "verify516r_partial.json")
            del cap, Of, Df, pred_base
            gc.collect(); torch.cuda.empty_cache()
        # ---- VJP pools ----
        self.restore_hu_j()
        Oall = torch.cat(vjp_pool_O, 0).contiguous()
        Dall = torch.cat(vjp_pool_D, 0).contiguous()
        # add some random aimed rays to enrich smooth samples
        rng_v = np.random.default_rng(5161)
        nadd = 4096
        u = rng_v.normal(size=(nadd, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        Oadd = u * (rng_v.random(nadd) * 0.55)[:, None]
        targ = self.geom_t["centers"].numpy().astype(np.float64)[
            rng_v.integers(0, N, size=nadd)]
        Dadd = targ - Oadd
        Dadd /= np.linalg.norm(Dadd, axis=1, keepdims=True)
        Oall = torch.cat([Oall, torch.as_tensor(Oadd, dtype=torch.float64, device="cuda")], 0)
        Dall = torch.cat([Dall, torch.as_tensor(Dadd, dtype=torch.float64, device="cuda")], 0)
        # VJP with J direction active (HU/J light)
        self.restore_hu_j()
        vjp_huj = self.vjp_tests(Oall, Dall, "HU_J", state="HU_J")
        print(f"[verify] VJP HU_J pass={vjp_huj.get('pass')} n={vjp_huj.get('n_smooth')}", flush=True)
        # VJP with A0 light (C4 path)
        self.set_shell_e(self.e_a0[:self.ns])
        self.qc.clear_direction()
        vjp_a0 = self.vjp_tests(Oall, Dall, "A0", state="A0")
        print(f"[verify] VJP A0 pass={vjp_a0.get('pass')} n={vjp_a0.get('n_smooth')}", flush=True)
        self.restore_hu_j()
        out["vjp"] = {"HU_J": vjp_huj, "A0": vjp_a0}
        # ---- timing, pure-GS route ----
        out["timing"] = self.timing_checks(Oall, Dall)
        print(f"[verify] timing {out['timing']}", flush=True)
        # ---- round trips ----
        rt_rays_O = torch.cat([frame_rays[f][0] for f in ("0002", "0052")], 0).contiguous()
        rt_rays_D = torch.cat([frame_rays[f][1] for f in ("0002", "0052")], 0).contiguous()
        out["roundtrip"] = self.roundtrip_checks(rt_rays_O, rt_rays_D)
        print(f"[verify] roundtrip pass={out['roundtrip']['pass']}", flush=True)
        # ---- pure-GS routing witnesses ----
        out["pure_gs_routing"] = {
            "neural_calls_during_render": int(self.neural_render_calls),
            "neural_calls_total_after_setup": int(NEURAL["calls"]),
            "has_gs_env": getattr(self.env, "gs_env", None) is not None,
            "has_shell_cuda": getattr(self.env.gs_env, "_shell_cuda", None) is self.qc,
            "direction_key": self.dkey,
            "note": "GS query/VJP and native renders use gs_env ShellCuda; "
                    "NeRFEmitter.eval call count is zero during all verification renders/queries.",
        }
        # ---- global pass ----
        fr_ok = all(v["pass"] for v in out["frames"].values())
        out["pass"] = {
            "frames": fr_ok,
            "vjp_HU_J": bool(vjp_huj.get("pass")),
            "vjp_A0": bool(vjp_a0.get("pass")),
            "timing": bool(out["timing"].get("pass")),
            "roundtrip": bool(out["roundtrip"].get("pass")),
            "pure_gs": bool(self.neural_render_calls == 0
                            and getattr(self.env, "gs_env", None) is not None),
            "all_pass": bool(fr_ok and vjp_huj.get("pass") and vjp_a0.get("pass")
                             and out["timing"].get("pass") and out["roundtrip"].get("pass")
                             and self.neural_render_calls == 0),
        }
        out["elapsed_s"] = float(time.time() - T0)
        out["written_utc"] = C.now_utc()
        return out

    def freeze_lights(self, vout, verify_path):
        if not vout["pass"]["all_pass"]:
            raise RuntimeError("verification did not pass; refusing to freeze lights")
        geom_t, meta = self.geom_t, self.geom_meta
        geom_hash = C.sha256_file(C.GEOM_DIR / "geometry.pt")
        near_a0 = C.near_tensor_hash(geom_t, self.a0_ck)
        near_hu = C.near_tensor_hash(geom_t, self.hu_ck)
        if near_a0 != near_hu:
            raise RuntimeError(("near_tensor hash differs between A0 and HU", near_a0, near_hu))
        ids = [self.a0_sha, self.hu_sha, self.dkey, geom_hash, near_hu]
        if len(set(ids)) != 5 or any(len(x) != 64 for x in ids) or HEAD_DKEY in ids:
            raise RuntimeError("light lock hashes not distinct/valid")
        try:
            import score515 as sc
            if sc.DKEY in ids:
                raise RuntimeError("score515 head direction key reused")
        except ImportError:
            pass
        verify_sha = C.sha256_file(verify_path)
        doc = {
            "plan_sha256": C.sha256_file(C.R / "plan516r.json"),
            "fit_seed": C.FIT_SEED,
            "n_shell": self.ns, "n_local": self.nl,
            "J": self.a0_sha, "SU": self.hu_sha,
            "direction": self.dkey, "geometry": geom_hash, "near_tensor": near_hu,
            "direction_file_sha256": self.jfile_sha,
            "direction_file": str(self.j_path),
            "light_files": {"J": str(self.a0_path), "SU": str(self.hu_path)},
            "geometry_file": str(C.GEOM_DIR / "geometry.pt"),
            "geometry_meta_sha256": C.sha256_file(C.GEOM_DIR / "geometry_meta.json"),
            "calibration_config": str(self.cal_cfg),
            "calibration_config_sha256": C.sha256_file(self.cal_cfg),
            "calibration_checkpoint": str(self.cal_ckpt),
            "calibration_checkpoint_sha256": C.sha256_file(self.cal_ckpt),
            "algorithm_constants": {
                "N": N, "n_shell": self.ns, "n_local": self.nl,
                "width": self.wdir, "C0": C.C0,
                "a0_fista_iters": L.A0_FISTA, "a0_rng": L.A0_RNG,
                "a0_ridge": 1e-8, "a0_block": L.A0_BLOCK, "a0_stride": L.A0_STRIDE,
                "response_seeds": [2001, 3001], "response_batches": 4, "spp_batch": 64,
                "shell_cap": [4096, 2048, 2048, 2048], "shell_rng": 512000,
                "direction_width": C.WIDTH, "direction_coeffs": 4,
            },
            "verification": {
                "all_pass": True,
                "path": str(verify_path),
                "sha256": verify_sha,
                "pass": vout["pass"],
                "frames": {f: {
                    "A0_radiance_rel_l1": vout["frames"][f]["closure"]["A0"]["radiance_all"]["rel_l1"],
                    "HU_J_radiance_rel_l1": vout["frames"][f]["closure"]["HU_J"]["radiance_all"]["rel_l1"],
                    "DC_vs_A0_rel_l1": vout["frames"][f]["closure"]["direction_DC_reproduces_A0"]["vs_A0"]["rel_l1"],
                    "perturbation_pass": vout["frames"][f]["homogeneous_pass"],
                } for f in FRAMES},
                "vjp_HU_J": vout["vjp"]["HU_J"].get("vs_autograd_o"),
                "vjp_A0": vout["vjp"]["A0"].get("vs_autograd_o"),
                "timing": vout["timing"],
                "roundtrip_pass": vout["roundtrip"]["pass"],
                "pure_gs_routing": vout["pure_gs_routing"],
            },
            "written_utc": C.now_utc(),
        }
        dest = C.R / "lights516.json"
        if dest.exists():
            old = C.read(dest)
            if old != doc:
                raise RuntimeError("lights516.json already exists with different content; refuse overwrite")
        else:
            C.dump(C.jsonify(doc), dest)
        return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-config", default=str(C.CALIB_ROOT / "CAL" / "sdf-nerfacto" / "v1" / "config.yml"))
    ap.add_argument("--out", default=str(C.LIGHT_DIR / "verify516r.json"))
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    v = Verify(args)
    res = v.run()
    out_path = Path(args.out).resolve()
    C.dump(C.jsonify(res), out_path)
    print(f"[verify] wrote {out_path} all_pass={res['pass']['all_pass']} "
          f"elapsed={res['elapsed_s']:.1f}s", flush=True)
    if args.freeze:
        doc = v.freeze_lights(res, out_path)
        print(f"[verify] froze lights516.json J={doc['J'][:16]} SU={doc['SU'][:16]} "
              f"direction={doc['direction'][:16]} geometry={doc['geometry'][:16]} "
              f"near={doc['near_tensor'][:16]}", flush=True)
    if not res["pass"]["all_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
