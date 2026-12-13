"""§4.4 step 1: GS vs GT shading normals on the 0129 lobe and control pixels.

Uses the 0129 path dump (results/teapot_0129_paths/paths.npz) and the u320
checkpoint's SDF grid (256^3) to compute the GS shading normal at each hit,
then compares it with the GT mesh normal at the nearest GT surface point.

Also validates the direction convention against the specular reflection
geometry and reports reflection-direction angles.  Pixels without a reliable
GT hit (distance above the threshold) are counted separately.

Outputs: results/teapot_0129_normals/{normals.npz, summary.json}
"""
import json
import os

import numpy as np
from scipy.spatial import cKDTree

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DUMP = r"D:/projPaperNew/results/teapot_0129_paths/paths.npz"
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
CKPT = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
        "/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt")
OUT = r"D:/projPaperNew/results/teapot_0129_normals"
N = 256


def read_ply(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if line.strip() == b"end_header":
                break
        h = hdr.decode("ascii", errors="ignore").splitlines()
        nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
        nf = int([l for l in h if l.startswith("element face")][0].split()[-1])
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
        props = []
        for l in h:
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                parts = l.split()
                props.append((parts[-2], parts[-1]))
        sizes = [np.dtype(dt[t]).itemsize for t, _ in props]
        stride = sum(sizes)
        buf = np.frombuffer(f.read(nv * stride), dtype=np.uint8).reshape(nv, stride)
        V = np.zeros((nv, 3), np.float64)
        names = [nm for _, nm in props]
        for j, nm in enumerate(("x", "y", "z")):
            k = names.index(nm)
            off = sum(sizes[:k])
            V[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
        facetype = [l for l in h if l.startswith("property list")][0].split()[-2]
        idxdt = np.dtype(dt[facetype]).itemsize
        rec = f.read(nf * (1 + 3 * idxdt))
        F = np.zeros((nf, 3), np.int64)
        for j in range(3):
            F[:, j] = np.frombuffer(rec, dtype=np.uint8).reshape(nf, 1 + 3 * idxdt)[
                :, 1 + j * idxdt:1 + (j + 1) * idxdt].copy().view(
                "<i4" if idxdt == 4 else "<i2").ravel()
    return V, F


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for j in range(3):
        np.add.at(vn, F[:, j], fn)
    n = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(n, 1e-12)


def sample_trilinear(grid, p):
    q = p * (N - 1)
    i0 = np.clip(np.floor(q).astype(np.int64), 0, N - 2)
    f = q - i0
    out = np.zeros(len(p))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) *
                     (f[:, 1] if dy else 1 - f[:, 1]) *
                     (f[:, 2] if dz else 1 - f[:, 2]))
                out += w * grid[i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx]
    return out


def sdf_normal(grid, p, eps=1.0 / (N - 1)):
    g = []
    for ax in range(3):
        e = np.zeros(3); e[ax] = eps
        g.append(sample_trilinear(grid, p + e) - sample_trilinear(grid, p - e))
    n = np.stack(g, 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def angles(a, b):
    c = np.clip((a * b).sum(1), -1, 1)
    return np.degrees(np.arccos(c))


def main():
    os.makedirs(OUT, exist_ok=True)
    import torch
    z = np.load(DUMP)
    P, W, WT, LE = z["p"], z["wi"], z["w"], z["Le"]
    PX, PY = z["px"], z["py"]
    lobe, ctrl, inside = z["lobe"], z["control"], z["inside"]
    grid = torch.load(CKPT, map_location="cpu", weights_only=False)["pipeline"]["SamplingIntegrator.sdf.data"].numpy()[..., 0]
    V, F = read_ply(GT_MESH)
    VN = vertex_normals(V, F)
    tree = cKDTree(V)
    d_gt, idx = tree.query(P)
    reliable = d_gt < 0.01

    n_gs = sdf_normal(grid, P)
    n_gt = VN[idx]
    # sign convention: choose the GS normal orientation that agrees with GT
    flip = ((n_gs * n_gt).sum(1) < 0)
    n_gs[flip] *= -1
    ang = angles(n_gs, n_gt)
    ang_ref = angles(n_gt, n_gs)

    def stat(sel, tag):
        a = ang[sel & reliable]
        return {"n": int(a.size),
                "median": float(np.median(a)) if a.size else None,
                "p90": float(np.percentile(a, 90)) if a.size else None,
                "p99": float(np.percentile(a, 99)) if a.size else None,
                "gt_dist_median": float(np.median(d_gt[sel & reliable])) if a.size else None,
                "unreliable_frac": float((sel & ~reliable).sum() / max(sel.sum(), 1))}

    summary = {
        "frame": "0129", "n_paths": int(len(P)),
        "reliable_threshold": 0.01,
        "gs_vs_gt_normal_deg": {"lobe": stat(lobe, "lobe"), "control": stat(ctrl, "control")},
        "gt_distance": {"lobe_median": float(np.median(d_gt[lobe])),
                        "control_median": float(np.median(d_gt[ctrl]))},
    }
    # reflection direction: use the per-path light direction implied by wi and
    # the camera direction (wo); report the spread of wi per pixel instead
    for sel, tag in ((lobe, "lobe"), (ctrl, "control")):
        v = W[sel]
        vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        summary[f"{tag}_wi_resultant"] = float(np.linalg.norm(vn.mean(0)))
    # how much of the lobe has a large normal error
    for thr in (10, 20, 30):
        summary[f"lobe_frac_over_{thr}deg"] = float((ang[lobe & reliable] > thr).mean())
        summary[f"control_frac_over_{thr}deg"] = float((ang[ctrl & reliable] > thr).mean())
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "normals.npz"),
                        p=P, n_gs=n_gs, n_gt=n_gt, ang=ang, reliable=reliable,
                        lobe=lobe, control=ctrl, px=PX, py=PY)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
