"""§5.0 near-field Gaussian compositing: independent NumPy implementation.

This module deliberately does not import ``gs_env.query``: it is a separate
re-derivation of the deployed compositing rules (sigma3 support hit, peak
density, alpha clamp, nearest-hit ordering, transmittance cutoff, depth
limit, and the §4.49 ellipse-boundary rule) used to audit the PyTorch entry.

Conventions match ``gs_env``: quaternions are (x, y, z, w); local coordinates
are ``R^T (o - c) / s``; the support is the analytic 3-sigma ellipsoid; the
emission of a degree-0-SH Gaussian is ``clamp(0.5 + C0 * sh_dc, 0)``.
"""
from __future__ import annotations

import numpy as np

C0 = 0.28209479177387814
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def quat_to_matrix(q):
    """(N, 4) (x, y, z, w) -> (N, 3, 3), the same convention as gs_env."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    one, two = np.ones_like(xx), 2.0
    m = np.stack([
        one - two * (yy + zz), two * (xy - zw),       two * (xz + yw),
        two * (xy + zw),       one - two * (xx + zz), two * (yz - xw),
        two * (xz - yw),       two * (yz + xw),       one - two * (xx + yy),
    ], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def load_light(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out = {k: ck[k].numpy().astype(np.float64)
           for k in ("centers", "scales", "quats", "opacities", "sh")}
    meta = ck["meta"]
    out["meta"] = meta
    rad = np.linalg.norm(out["centers"], axis=1)
    out["radius"] = rad
    out["local_mask"] = rad < 1.0
    out["local_idx"] = np.nonzero(out["local_mask"])[0]
    out["e"] = np.clip(0.5 + C0 * out["sh"][:, 0, :], 0.0, None)
    cen = np.array(meta["boundary_center"], np.float64)
    u = np.array(meta["boundary_u"], np.float64)
    u = u / np.linalg.norm(u)
    a, b, phi = float(meta["a"]), float(meta["b"]), float(meta["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    out["ellipse"] = {"cen": cen, "u": u, "f1": f1, "f2": f2, "a": a, "b": b,
                      "phi": phi}
    out["rot"] = quat_to_matrix(out["quats"])
    return out


def ellipse_rays(light, n=100000, seed=0):
    """Equal-area samples of the locked lamp ellipse, rays from the GL origin."""
    ell = light["ellipse"]
    rng = np.random.default_rng(seed)
    u1 = rng.random(n); u2 = rng.random(n)
    r = np.sqrt(u1)
    th = 2 * np.pi * u2
    X = ell["a"] * r * np.cos(th)
    Y = ell["b"] * r * np.sin(th)
    P = ell["cen"][None, :] + X[:, None] * ell["f1"][None, :] + Y[:, None] * ell["f2"][None, :]
    o = np.zeros_like(P)
    d = P / np.linalg.norm(P, axis=1, keepdims=True)
    return o, d, X / ell["a"], Y / ell["b"]


def inside_ellipse(light, o, d):
    """The deployed §4.49 rule: ray-plane intersection inside the ellipse."""
    ell = light["ellipse"]
    du = d @ ell["u"]
    t = ((ell["cen"][None, :] - o) @ ell["u"]) / np.where(np.abs(du) > 1e-9, du, 1e-9)
    x = o + t[:, None] * d
    dx = x - ell["cen"][None, :]
    X = (dx @ ell["f1"]) / ell["a"]
    Y = (dx @ ell["f2"]) / ell["b"]
    inside = (du > 1e-6) & (t > 0) & ((X * X + Y * Y) <= 1.0)
    outside = ~inside
    return inside, outside


def _support_hit_sigma3(o_l, d_l):
    a = (d_l * d_l).sum(-1)
    b = (o_l * d_l).sum(-1)
    c = (o_l * o_l).sum(-1) - 9.0
    disc = b * b - a * c
    valid = (disc > 0.0) & (a > 0.0) & (c > 0.0)
    sq = np.sqrt(np.clip(disc, 0.0, None))
    t = (-b - sq) / np.clip(a, 1e-30, None)
    valid = valid & (t > 0.0)
    return t, valid


def composite(o, d, light, K=2, near_only=False, boundary=True,
              cutoff=0.01, alpha_clamp=0.9999, chunk=2000,
              want_aux=False):
    """Composite one view of the Gaussian environment for a batch of rays.

    ``near_only`` restricts the candidate set to the 13 local Gaussians (the
    reference protocol of §5.0.1); otherwise all Gaussians are considered.
    Returns ``(L, aux)`` with ``L`` the (M, 3) radiance; ``aux`` carries the
    per-ray first/second hit ids, their emissions, depth, beta and n_valid.
    """
    o = np.asarray(o, np.float64).reshape(-1, 3)
    d = np.asarray(d, np.float64).reshape(-1, 3)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    sel = light["local_idx"] if near_only else np.arange(len(light["centers"]))
    c = light["centers"][sel]
    s = light["scales"][sel]
    R = light["rot"][sel]
    op = light["opacities"][sel]
    e = light["e"][sel]
    is_local = light["local_mask"][sel]
    M, N = len(o), len(c)
    L = np.zeros((M, 3))
    depth = np.zeros(M, np.int64)
    beta = np.ones(M)
    n_valid = np.zeros(M, np.int64)
    first_id = np.full(M, -1, np.int64)
    second_id = np.full(M, -1, np.int64)
    first_e = np.zeros(M)
    second_e = np.zeros(M)
    steps = max(1, min(K, N))
    for st in range(0, M, chunk):
        en = min(st + chunk, M)
        oo, dd = o[st:en], d[st:en]
        # local coordinates: (v @ R) / s  ==  R^T v / s
        o_l = np.einsum("mnj,nji->mni", oo[:, None, :] - c[None], R) / s
        d_l = np.einsum("mnj,nji->mni", dd[:, None, :], R) / s
        t_hit, valid = _support_hit_sigma3(o_l, d_l)
        t_hit = np.where(valid, t_hit, np.inf)
        a = (d_l * d_l).sum(-1)
        b = (o_l * d_l).sum(-1)
        tp = -b / np.clip(a, 1e-30, None)
        pl = o_l + tp[..., None] * d_l
        dens = np.exp(-0.5 * (pl * pl).sum(-1))
        al = np.clip(op[None, :] * dens, None, alpha_clamp)
        al = np.where(valid, al, 0.0)
        order = np.argsort(t_hit, axis=1, kind="stable")[:, :steps]
        nv = valid.sum(1)
        n_valid[st:en] = nv
        if boundary:
            _, outside = inside_ellipse(light, oo, dd)
        else:
            outside = np.zeros(len(oo), bool)
        bta = np.ones(len(oo))
        alive = nv > 0
        acc = np.zeros((len(oo), 3))
        dep = np.zeros(len(oo), np.int64)
        for kk in range(steps):
            idx = order[:, kk]
            sa = alive & (kk < nv)
            ak = al[np.arange(len(oo)), idx]
            # boundary rule: local Gaussians outside the ellipse emit nothing
            # but still attenuate (the deployed §4.49 patch).
            w = np.where(sa, bta * ak, 0.0)
            w = np.where(is_local[idx] & outside, 0.0, w)
            acc += w[:, None] * e[idx]
            bta = np.where(sa, bta * (1.0 - ak), bta)
            dep += sa.astype(np.int64)
            if kk == 0:
                first_id[st:en] = np.where(sa, sel[idx], -1)
                first_e[st:en] = e[idx] @ W_LUM
            if kk == 1:
                second_id[st:en] = np.where(sa, sel[idx], -1)
                second_e[st:en] = e[idx] @ W_LUM
            alive = sa & (bta > cutoff)
        L[st:en] = acc
        depth[st:en] = dep
        beta[st:en] = bta
    aux = {"depth": depth, "beta": beta, "n_valid": n_valid,
           "first_id": first_id, "second_id": second_id,
           "first_e": first_e, "second_e": second_e}
    return (L, aux) if want_aux else L


def summarize(L, tag=""):
    lum = L @ W_LUM
    zero = float(np.mean(lum <= 0.0))
    nz = lum[lum > 0]
    q = np.percentile(nz, [10, 50, 90]) if len(nz) else [0, 0, 0]
    return {"tag": tag, "zero_frac": zero, "mean": float(lum.mean()),
            "median_nonzero": float(q[1]), "p10_nonzero": float(q[0]),
            "p90_nonzero": float(q[2]), "mean_rgb": L.mean(0).tolist(),
            "sum": float(lum.sum())}
