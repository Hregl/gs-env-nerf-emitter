"""§5.3 CUDA wrapper: shell-indexed fused forward + PyTorch sparse backward.

Packs the fixed environment once (shell/near arrays, bin tables, boundary),
calls the fused kernel (gs_env/csrc/shell_query_kernel.cu) and exposes the
hit ids / validity / boundary flag so that ``FastEnv.backward_hits`` can run
the sparse backward in PyTorch.
"""
from __future__ import annotations

import os
import sys

import torch

from .gaussians import GaussianEnv
from .shell_index import ShellExitIndex

C0 = 0.28209479177387814
_MOD = None
_BUILD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "_build")


def load_extension():
    """Load the compiled kernel; rebuild only when the source is newer."""
    global _MOD
    if _MOD is not None:
        return _MOD
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "csrc", "shell_query_kernel.cu")
    pyd = os.path.join(_BUILD_DIR, "shell_query_cuda.pyd")
    if not os.path.exists(pyd) or os.path.getmtime(pyd) < os.path.getmtime(src):
        # the env's ninja lives in Scripts/, which the shell PATH may miss
        scripts = os.path.join(sys.prefix, "Scripts")
        if scripts not in os.environ.get("PATH", ""):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + scripts
        from torch.utils.cpp_extension import load
        os.makedirs(_BUILD_DIR, exist_ok=True)
        extra = ["-O3"] + ([os.environ["GS_SHELL_CFLAGS"]] if os.environ.get("GS_SHELL_CFLAGS") else [])
        return load(name="shell_query_cuda", sources=[src],
                    extra_cuda_cflags=extra, build_directory=_BUILD_DIR,
                    verbose=False)
    spec = importlib.util.spec_from_file_location("shell_query_cuda", pyd)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MOD = mod
    return _MOD


class ShellCuda:
    """Fused shell-indexed query for one fixed Gaussian environment."""

    def __init__(self, env: GaussianEnv, boundary, radius=1.5, origin_bound=0.6,
                 n_az=128, n_el=64, mode="exit", block=128, margin_rad=2e-4,
                 shell_mask=None):
        self.env = env
        self.device = env.centers.device
        self.mode = mode
        self.block = int(block)
        self.radius = float(radius)
        self.origin_bound = float(origin_bound)
        self.keep_all = bool(boundary.get("keep_all", False)) if isinstance(boundary, dict) else False
        if shell_mask is None:
            shell_mask = getattr(env, "_shell_mask", None)
        self.ix = ShellExitIndex(env, radius, origin_bound, n_az, n_el,
                                 margin_rad=margin_rad, mode=mode,
                                 shell_mask=shell_mask)
        dev0 = env.centers.device
        def _bval(v):
            if torch.is_tensor(v):
                return v.double().to(dev0)
            if isinstance(v, (list, tuple)):
                return torch.tensor([float(x) for x in v], dtype=torch.float64,
                                    device=dev0)
            return torch.tensor(float(v), dtype=torch.float64, device=dev0)
        self.boundary = {k: _bval(v) for k, v in boundary.items()}
        dt = torch.float64
        cen = env.centers.detach().double()
        sig2 = env.scales.detach().double().max(dim=1).values ** 2
        opac = env.opacities.detach().double()
        e = torch.clamp(0.5 + C0 * env.sh.detach().double(), min=0)[:, 0, :].contiguous()
        shell_mask = torch.zeros(len(env), dtype=torch.bool, device=self.device)
        shell_mask[self.ix.shell_global] = True
        near = torch.nonzero(~shell_mask).flatten()
        self.shell_global = self.ix.shell_global.long()
        self.near_global = near.long()
        self.cen_s = cen[self.shell_global].contiguous()
        self.sig2_s = sig2[self.shell_global].contiguous()
        self.opac_s = opac[self.shell_global].contiguous()
        self.e_s = e[self.shell_global].contiguous()
        self.cen_n = cen[self.near_global].contiguous()
        self.sig2_n = sig2[self.near_global].contiguous()
        self.opac_n = opac[self.near_global].contiguous()
        self.e_n = e[self.near_global].contiguous()
        self.gmap = torch.cat([self.shell_global, self.near_global]).to(torch.int32).contiguous()
        self.near_min = int(self.near_global.min()) if len(self.near_global) else 10 ** 9
        self.lists = self.ix.lists.to(torch.int32).contiguous()
        self.counts = self.ix.counts.to(torch.int32).contiguous()
        b = self.boundary
        self.bnd = torch.cat([b["cen"].flatten(), b["u"].flatten(),
                              b["f1"].flatten(), b["f2"].flatten(),
                              torch.tensor([b["a"], b["b"]], dtype=dt,
                                           device=self.device)]).contiguous()
        self.n_az, self.n_el = int(n_az), int(n_el)
        self.n_s = int(self.cen_s.shape[0])
        self.mod = None
        self._bf = None
        self._local_mask = None
        self.n_calls = 0
        self.n_fallback_calls = 0
        self.fallback_rays = 0
        self._inv = None
        self._dir = None
        self.dir_key = None
        self.dir_calls = 0
        self.dir_forward_rays = 0
        self.dir_fallback_rays = 0
        self.dir_backward_calls = 0
        self.dir_backward_rays = 0
        self.dir_bwd_grad_abs = 0.0
        self.dir_bwd_grad_sq = 0.0
        self.dir_bwd_grad_n = 0
        self._last_dir_token = None
        self._last_dir_cfg = None

    # ------------------------------------------------------------------ util
    def _ensure(self):
        if self.mod is None:
            self.mod = load_extension()
        return self.mod

    @property
    def bf(self):
        if self._bf is None:
            from .fast_query import FastEnv
            self._bf = FastEnv(self.env, self.boundary)
            self._local_mask = self._bf.local
        return self._bf

    def _keep(self, o, d):
        if self.keep_all:
            return torch.ones(o.shape[0], dtype=torch.bool, device=self.device)
        b = self.boundary
        du = d @ b["u"]
        den = torch.where(du.abs() > 1e-9, du, torch.full_like(du, 1e-9))
        t = ((b["cen"][None] - o) @ b["u"]) / den
        x = o + t[:, None] * d - b["cen"][None]
        X = x @ b["f1"]
        Y = x @ b["f2"]
        pos = (du > 1e-6) & (t > 0)
        return ~(pos & (((X / b["a"]) ** 2 + (Y / b["b"]) ** 2) > 1.0))

    def _decode(self, ids):
        """The kernel now emits *global* Gaussian ids directly."""
        gid = ids.clamp_min(0)
        is_near = gid >= self.near_min
        return gid, is_near

    def set_direction(self, C, f1, f2, width, key=None):
        """Attach a per-near-row 4-coefficient direction model (§5.9).

        C: [n_near,4,3] nonnegative finite float64; f1/f2: orthogonal unit
        axes in canonical GL; width: tanh width (0.15); key: coefficient hash
        recorded as the cache key.
        """
        import hashlib
        import numpy as np
        C = np.asarray(C, np.float64)
        n_near = int(self.cen_n.shape[0])
        if C.shape != (n_near, 4, 3) or not np.isfinite(C).all() or np.min(C) < 0:
            raise ValueError(("direction coefficients", C.shape))
        f1 = np.asarray(f1, np.float64).reshape(3)
        f2 = np.asarray(f2, np.float64).reshape(3)
        width = float(width)
        if not (np.isfinite(f1).all() and np.isfinite(f2).all() and width > 0):
            raise ValueError("direction axes/width")
        if abs(float(np.linalg.norm(f1)) - 1.0) > 1e-9 or \
                abs(float(np.linalg.norm(f2)) - 1.0) > 1e-9 or \
                abs(float(f1 @ f2)) > 1e-9:
            raise ValueError("direction axes must be orthonormal unit vectors")
        axes = np.concatenate([f1, f2]).astype(np.float64)
        if key is None:
            key = hashlib.sha256(np.ascontiguousarray(C).tobytes() +
                                 np.ascontiguousarray(f1).tobytes() +
                                 np.ascontiguousarray(f2).tobytes() +
                                 str(width).encode()).hexdigest()
        self._dir = {
            "coef": torch.as_tensor(np.ascontiguousarray(C), dtype=torch.float64,
                                    device=self.device).contiguous(),
            "axes": torch.as_tensor(np.ascontiguousarray(axes), dtype=torch.float64,
                                    device=self.device).contiguous(),
            "width": width,
            "key": str(key)}
        self.dir_key = str(key)
        self.dir_calls = 0
        self.dir_forward_rays = 0
        self.dir_fallback_rays = 0
        self.dir_backward_calls = 0
        self.dir_backward_rays = 0
        self.dir_bwd_grad_abs = 0.0
        self.dir_bwd_grad_sq = 0.0
        self.dir_bwd_grad_n = 0
        self._last_dir_token = None
        self._last_dir_cfg = None
        return self.dir_key

    def dir_token(self):
        """Identity/state witness for the direction model and its shell."""
        d = self._dir
        if d is None:
            return None
        def tv(t):
            return (id(t), t.data_ptr(), int(getattr(t, "_version", -1)), tuple(t.shape))
        return (id(self), self.dir_key, d["key"], tv(d["coef"]), tv(d["axes"]),
                float(d["width"]), id(self.env), tv(self.cen_s), tv(self.sig2_s),
                tv(self.opac_s), tv(self.e_s), tv(self.cen_n), tv(self.sig2_n),
                tv(self.opac_n), tv(self.e_n), int(self.near_min), int(self.n_s),
                tv(self.gmap), tv(self.bnd))

    def clear_direction(self):
        self._dir = None
        self.dir_key = None
        self.dir_calls = 0
        self.dir_forward_rays = 0
        self.dir_fallback_rays = 0
        self.dir_backward_calls = 0
        self.dir_backward_rays = 0
        self.dir_bwd_grad_abs = 0.0
        self.dir_bwd_grad_sq = 0.0
        self.dir_bwd_grad_n = 0
        self._last_dir_token = None
        self._last_dir_cfg = None
        self.dir_forward_rays = 0
        self.dir_fallback_rays = 0
        self.dir_backward_calls = 0
        self.dir_backward_rays = 0
        self.dir_bwd_grad_abs = 0.0
        self.dir_bwd_grad_sq = 0.0
        self.dir_bwd_grad_n = 0
        self._last_dir_token = None
        self._last_dir_cfg = None

    def _compose_dir(self, o, d, ids, valid, keep, is_local, cfg):
        """Torch direction-model two-hit composition (fallback path)."""
        bf = self.bf
        m = o.shape[0]
        ids = ids.long()
        valid = valid.bool()
        keep = keep.bool()
        is_local = is_local.bool()
        alpha = bf._density_alpha(o, d, bf.centers[ids], bf.sigma2[ids],
                                  bf.opac[ids], cfg.alpha_clamp)
        dirinfo = self._dir
        coef = dirinfo["coef"]
        axes = dirinfo["axes"]
        width = dirinfo["width"]
        dn = torch.clamp(d.norm(dim=1, keepdim=True), min=1e-30)
        u = d / dn
        s = torch.tanh(-(u @ axes[0:3]) / width)
        t = torch.tanh(-(u @ axes[3:6]) / width)
        B = 0.25 * torch.stack([(1 - s) * (1 - t), (1 - s) * (1 + t),
                                (1 + s) * (1 - t), (1 + s) * (1 + t)], 1)
        loc_n = (ids - self.near_min).clamp(0, int(self.cen_n.shape[0]) - 1)
        e_dir = torch.einsum("mk,mnkc->mnc", B, coef[loc_n])
        e_shell = bf.e[ids]
        e_hit = torch.where(is_local[:, :, None], e_dir, e_shell)
        alpha0 = alpha[:, 0]
        a1 = alpha[:, 1]
        v0 = valid[:, 0]
        v1 = valid[:, 1]
        w0 = torch.where(v0, alpha0, torch.zeros_like(alpha0))
        w0 = torch.where(is_local[:, 0] & ~keep, torch.zeros_like(w0), w0)
        beta1 = 1.0 - torch.where(v0, alpha0, torch.zeros_like(alpha0))
        alive = v0 & (beta1 > float(cfg.transmittance_cutoff))
        w1 = torch.where(alive & v1, beta1 * a1, torch.zeros_like(beta1))
        w1 = torch.where(is_local[:, 1] & ~keep, torch.zeros_like(w1), w1)
        return w0[:, None] * e_hit[:, 0] + w1[:, None] * e_hit[:, 1]

    # --------------------------------------------------------------- forward
    def forward(self, o, d, cfg):
        mod = self._ensure()
        o = o.to(device=self.device, dtype=torch.float64).contiguous()
        d = d.to(device=self.device, dtype=torch.float64).contiguous()
        self.n_calls += 1
        if self._dir is not None and self.dir_key != self._dir["key"]:
            raise RuntimeError("ShellCuda direction key/state mismatch before forward")
        if self._dir is not None:
            out, ids, valid, keep, fb = mod.shell_forward_dir(
                o, d, self.cen_s, self.sig2_s, self.opac_s, self.e_s,
                self.lists, self.counts, self.n_az, self.n_el,
                1 if self.mode == "exit" else 0, self.block,
                self.cen_n, self.sig2_n, self.opac_n, self.e_n, self.gmap, self.bnd,
                self.radius, self.origin_bound,
                float(cfg.alpha_clamp), float(cfg.transmittance_cutoff),
                int(os.environ.get("GS_SHELL_DEBUG", "0")),
                self._dir["coef"], self._dir["axes"], self._dir["width"])
            self.dir_calls += 1
        else:
            out, ids, valid, keep, fb = mod.shell_forward(
                o, d, self.cen_s, self.sig2_s, self.opac_s, self.e_s,
                self.lists, self.counts, self.n_az, self.n_el,
                1 if self.mode == "exit" else 0, self.block,
                self.cen_n, self.sig2_n, self.opac_n, self.e_n, self.gmap, self.bnd,
                self.radius, self.origin_bound,
                float(cfg.alpha_clamp), float(cfg.transmittance_cutoff),
                int(os.environ.get("GS_SHELL_DEBUG", "0")))
        fbm = fb.bool()
        if bool(fbm.any()):
            self.n_fallback_calls += 1
            self.fallback_rays += int(fbm.sum())
            if self._dir is not None:
                self.dir_fallback_rays += int(fbm.sum())
            ids, valid, out = self._fallback(fbm, o, d, ids, valid, out, cfg)
        gid, is_near = self._decode(ids.long())
        gid = torch.where(valid.bool(), gid, torch.zeros_like(gid))
        aux = {"ids": gid, "valid": valid.bool(), "keep": keep.bool(),
               "local": is_near, "fb": fbm, "L": out.detach(),
               "enc": torch.where(gid < self.near_min, gid,
                                  self.n_s + (gid - self.near_min)).to(torch.int32),
               "valid_raw": valid}
        if self._dir is not None:
            self.dir_forward_rays += int(o.shape[0])
            self._last_dir_token = self.dir_token()
            self._last_dir_cfg = (float(cfg.alpha_clamp),
                                  float(cfg.transmittance_cutoff))
        return out, aux

    def direction_vjp(self, o, d, grad_out, aux, cfg, expected_token=None):
        """Verified f64 PyTorch VJP of _compose_dir on cached decoded hits.

        This is the only backward admitted while a direction table is active;
        it must use the decoded global ids from the forward CustomOp cache
        (never the dense ``enc``/``valid_raw`` fields used by the old C4 path).
        """
        if self._dir is None or self.dir_key != self._dir["key"]:
            raise RuntimeError("direction backwards called without a consistent direction table")
        need = ("ids", "valid", "keep")
        if not isinstance(aux, dict) or any(k not in aux for k in need):
            raise RuntimeError("direction backward requires decoded ids/valid/keep")
        n = int(o.shape[0])
        ids = aux["ids"]
        valid = aux["valid"]
        keep = aux["keep"]
        if ids.shape != (n, 2) or valid.shape != (n, 2) or keep.shape != (n,):
            raise ValueError(("direction aux shape", tuple(ids.shape),
                              tuple(valid.shape), tuple(keep.shape), n))
        if not torch.is_tensor(ids) or not torch.is_tensor(valid) or not torch.is_tensor(keep):
            raise TypeError("direction aux must be tensors")
        token = self.dir_token()
        expected = expected_token if expected_token is not None else self._last_dir_token
        if expected is None or token != expected:
            raise RuntimeError("direction/shell identity changed between forward and backward")
        cur_cfg = (float(cfg.alpha_clamp), float(cfg.transmittance_cutoff))
        if self._last_dir_cfg != cur_cfg:
            raise RuntimeError(("direction cfg changed between forward and backward",
                                self._last_dir_cfg, cur_cfg))
        import importlib
        try:
            direction513 = importlib.import_module("direction513")
        except Exception as exc:
            raise RuntimeError("direction513 reference module is required for direction VJP") from exc
        chunk = int(os.environ.get("GS_DIR_VJP_CHUNK", "65536"))
        self.dir_bwd_grad_abs += float(grad_out.abs().sum())
        self.dir_bwd_grad_sq += float((grad_out * grad_out).sum())
        self.dir_bwd_grad_n += int(grad_out.numel())
        go, gd = direction513.torch_vjp(
            self, o, d, grad_out,
            {"ids": ids.long(), "valid": valid.bool(), "keep": keep.bool()},
            cfg, self._dir["key"], chunk=chunk)
        self.dir_backward_calls += 1
        self.dir_backward_rays += n
        return go, gd

    def backward(self, o, d, grad_out, aux, cfg, expected_token=None):
        """Backward for fixed hits; direction mode is intercepted before C4."""
        if self._dir is not None:
            oo = o.to(device=self.device, dtype=torch.float64).contiguous()
            dd = d.to(device=self.device, dtype=torch.float64).contiguous()
            gg = grad_out.to(device=self.device, dtype=torch.float64).contiguous()
            return self.direction_vjp(oo, dd, gg, aux, cfg,
                                      expected_token=expected_token)
        mod = self._ensure()
        o = o.to(device=self.device, dtype=torch.float64).contiguous()
        d = d.to(device=self.device, dtype=torch.float64).contiguous()
        return mod.shell_backward(
            o, d, aux["enc"].contiguous(), aux["valid_raw"].contiguous(),
            aux["keep"].to(torch.uint8).contiguous(),
            grad_out.to(torch.float64).contiguous(),
            self.cen_s, self.sig2_s, self.opac_s, self.e_s,
            self.cen_n, self.sig2_n, self.opac_n, self.e_n,
            float(cfg.alpha_clamp), float(cfg.transmittance_cutoff), self.block)

    def _fallback(self, fbm, o, d, ids, valid, out, cfg):
        """Exact top-2 over all Gaussians for the few fallback rays."""
        sel = fbm.nonzero(as_tuple=True)[0]
        bf = self.bf
        oo, dd = o[sel], d[sel]
        m = len(sel)
        ids2 = torch.zeros((m, 2), dtype=torch.long, device=o.device)
        val2 = torch.zeros((m, 2), dtype=torch.bool, device=o.device)
        for st in range(0, m, 512):
            en = min(st + 512, m)
            c = bf.centers[None].expand(en - st, -1, -1)
            t, v = bf._hit(oo[st:en], dd[st:en], c,
                           bf.sigma2[None].expand(en - st, -1),
                           bf.support2[None].expand(en - st, -1))
            t = torch.where(v, t, torch.full_like(t, float("inf")))
            top = torch.topk(t, 2, dim=1, largest=False, sorted=True).indices
            ids2[st:en] = self.shell_global.new_tensor(top) if False else top
            val2[st:en] = v.gather(1, top)
        keep = self._keep(oo, dd)
        is_local = bf.local[ids2]
        if self._dir is None:
            L = bf._compose(oo, dd, ids2, val2, keep, is_local, cfg)
        else:
            L = self._compose_dir(oo, dd, ids2, val2, keep, is_local, cfg)
        ids = ids.clone(); valid = valid.clone(); out = out.clone()
        ids[sel] = torch.where(val2, ids2, torch.zeros_like(ids2)).to(ids.dtype)
        valid[sel] = val2.to(valid.dtype)
        out[sel] = L
        return ids, valid, out



def get_shell(gs, boundary, radius=1.5, origin_bound=0.6, shell_mask=None):
    """Build (or reuse) the fused shell query attached to a GaussianEnv."""
    fe = getattr(gs, "_shell_cuda", None)
    if shell_mask is None:
        shell_mask = getattr(gs, "_shell_mask", None)
    mask_key = (None if shell_mask is None else
                (tuple(shell_mask.shape), str(shell_mask.dtype),
                 bool(shell_mask.device.type == "cuda"),
                 shell_mask.data_ptr() if torch.is_tensor(shell_mask) else id(shell_mask)))
    if fe is not None and fe.ix.shell_global.numel() and \
            getattr(fe, "_centers_ptr", None) == gs.centers.data_ptr() and \
            getattr(fe, "_mask_key", None) == mask_key:
        return fe
    n_az = int(os.environ.get("GS_SHELL_AZ", "128"))
    n_el = int(os.environ.get("GS_SHELL_EL", "64"))
    block = int(os.environ.get("GS_SHELL_BLOCK", "128"))
    mode = os.environ.get("GS_SHELL_INDEX", "exit")
    fe = ShellCuda(gs, boundary, radius, origin_bound, n_az, n_el, mode=mode,
                   block=block, shell_mask=shell_mask)
    fe._centers_ptr = gs.centers.data_ptr()
    fe._mask_key = mask_key
    gs._shell_cuda = fe
    print(f"[gsshell] index {mode} {n_az}x{n_el} k_bin={fe.ix.k_bin} "
          f"cand_mean={float(fe.ix.counts.double().mean()):.2f}", flush=True)
    return fe
