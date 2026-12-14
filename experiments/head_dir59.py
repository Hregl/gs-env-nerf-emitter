"""§5.9 pure-GS direction-model helpers: A metadata axes, coefficient files,
coefficient hashes, and native kernel attachment."""
import hashlib
import os

import numpy as np

import head_light59 as HL

K = 4
NEAR = 13


def ellipse_from_A(path=HL.LIGHT):
    """Reconstruct ellipse/axes from A metadata exactly as cross57_lib does."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    cen = np.asarray(m["boundary_center"], np.float64)
    u = np.asarray(m["boundary_u"], np.float64)
    u = u / np.linalg.norm(u)
    a, b, phi = float(m["a"]), float(m["b"]), float(m["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return dict(cen=cen, u=u, f1=f1, f2=f2, a=a, b=b)


def base_coeff(e0=None):
    if e0 is None:
        e0, _ = HL.light_e0()
    return np.repeat(e0[HL.NEAR_FIRST:HL.NEAR_FIRST + NEAR][:, None, :], 4, axis=1)


def check_coeff(C, e0=None):
    C = np.asarray(C, np.float64)
    if C.shape != (NEAR, 4, 3) or not np.isfinite(C).all() or np.min(C) < 0:
        raise ValueError(("bad coeff", C.shape))
    if e0 is None:
        e0, _ = HL.light_e0()
    cap = 2.0 * e0[HL.NEAR_FIRST:HL.NEAR_FIRST + NEAR].max(0)
    if np.any(C.max((0, 1)) > cap * (1 + 1e-9)):
        raise ValueError(("coeff bound", C.max((0, 1)), cap))
    return C


def write_coeff(path, C, kind, el=None, extra=None):
    """Write a pure-GS coefficient table npz and return its SHA256."""
    el = el or ellipse_from_A()
    C = check_coeff(C)
    meta = {"C": C, "f1": el["f1"], "f2": el["f2"],
            "width": np.array(HL.WIDTH, np.float64),
            "kind": np.array(str(kind)),
            "light_sha256": np.array(HL.LIGHT_SHA),
            "near_first": np.array(HL.NEAR_FIRST, np.int64),
            "near_n": np.array(NEAR, np.int64)}
    if extra:
        meta.update(extra)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **meta)
    return sha256_file(path)


def load_coeff(path):
    z = np.load(path, allow_pickle=False)
    C = check_coeff(z["C"])
    f1 = np.asarray(z["f1"], np.float64)
    f2 = np.asarray(z["f2"], np.float64)
    width = float(z["width"])
    kind = str(z["kind"].item()) if z["kind"].shape == () else str(z["kind"])
    return dict(C=C, f1=f1, f2=f2, width=width, kind=kind)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def install_dir(env, path):
    """Attach the direction-model coefficients to the deployed ShellCuda."""
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    d = load_coeff(path)
    key = hashlib.sha256(np.ascontiguousarray(d["C"]).tobytes() +
                         np.ascontiguousarray(d["f1"]).tobytes() +
                         np.ascontiguousarray(d["f2"]).tobytes() +
                         str(d["width"]).encode()).hexdigest()
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qc.set_direction(d["C"], d["f1"], d["f2"], d["width"], key)
    return {"key": key, "file_sha256": sha256_file(path), "kind": d["kind"],
            "path": path}
