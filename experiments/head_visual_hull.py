"""Head scene: visual-hull geometry from the masks (shared proxy geometry).

The shipped initial SDF is a coarse pre-optimisation shape (IoU ~0.28 against
the masks).  For the three-lighting comparison we need a shared geometry that
actually matches the silhouettes.  This script carves a 64^3 visual hull from
the 200 masks and converts it to an SDF via a Euclidean distance transform.

Run:
    OPENCV_IO_ENABLE_OPENEXR=1 PYTHONPATH=. \
      .venv/Scripts/python.exe experiments/head_visual_hull.py
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np
from scipy import ndimage

DATA = r"D:\projPaperNew\data\head\data\instant-ngp\head_in_staircase_v2_rotated"
OUT = r"D:\projPaperNew\results\head_visual_hull.npz"
RES = 64
BOX = 1.0          # world cube [-0.5, 0.5]^3


def main():
    meta = json.load(open(os.path.join(DATA, "transforms.json")))
    w, h = meta["w"], meta["h"]
    fl = w / (2 * math.tan(math.radians(meta["x_fov"]) / 2))
    cx, cy = w / 2, h / 2

    lin = (np.arange(RES) + 0.5) / RES - 0.5
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    pts = np.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], -1)   # (V,3)

    occupied = np.ones(pts.shape[0], bool)
    for f in meta["frames"]:
        mask = cv2.imread(os.path.join(DATA, f["mask_path"]), cv2.IMREAD_UNCHANGED)[..., 0]
        c2w = np.array(f["transform_matrix"], dtype=np.float64)
        R = c2w[:3, :3]; t = c2w[:3, 3] * 0.3333
        a = math.radians(-f["rotation"])
        Rz = np.array([[math.cos(a), -math.sin(a), 0],
                       [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        pw = pts @ Rz.T                          # object -> world
        pc = (pw - t) @ R                        # R^T (p - t)
        z = -pc[:, 2]
        in_front = z > 1e-6
        u = fl * pc[:, 0] / np.maximum(z, 1e-9) + cx
        v = fl * (-pc[:, 1]) / np.maximum(z, 1e-9) + cy
        inside = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        fg = np.zeros(pts.shape[0], bool)
        ui = np.clip(u[inside].astype(int), 0, w - 1)
        vi = np.clip(v[inside].astype(int), 0, h - 1)
        fg[inside] = mask[vi, ui] > 0
        # a voxel is kept only if every view that sees it says foreground
        occupied &= (~inside) | fg

    occ = occupied.reshape(RES, RES, RES)
    print(f"occupied voxels {occ.sum()} / {occ.size} ({occ.mean():.3f})")

    vox = BOX / RES
    outside = ndimage.distance_transform_edt(~occ, sampling=vox)
    inside = ndimage.distance_transform_edt(occ, sampling=vox)
    sdf = outside - inside
    np.savez_compressed(OUT, sdf=sdf.astype(np.float32), res=RES, box=BOX,
                        occupied=occ)
    print(f"saved {OUT}")

    # IoU against a held-out mask (frame 180)
    f = meta["frames"][180]
    c2w = np.array(f["transform_matrix"]); R = c2w[:3, :3]; t = c2w[:3, 3] * 0.3333
    us, vs = np.meshgrid(np.arange(0, w, 8), np.arange(0, h, 8))
    dc = np.stack([(us + 0.5 - cx) / fl, -(vs + 0.5 - cy) / fl, -np.ones_like(us)], -1).reshape(-1, 3)
    d = dc @ R.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(t, d.shape).copy()

    def sdf_eval(p):
        q = (p / BOX + 0.5) * RES - 0.5
        q = np.clip(q, 0, RES - 1)
        return ndimage.map_coordinates(sdf, q.T, order=1, mode="nearest")

    tt = np.zeros(o.shape[0]); hit = np.zeros(o.shape[0], bool)
    for _ in range(96):
        s = sdf_eval(o + tt[:, None] * d)
        hit |= s < 1e-3
        tt = np.where(hit, tt, tt + np.maximum(s, 1e-3))
    mask = cv2.imread(os.path.join(DATA, f["mask_path"]), cv2.IMREAD_UNCHANGED)[..., 0]
    m = mask[vs.reshape(-1), us.reshape(-1)] > 0
    print(f"frame 180 IoU {float((hit & m).sum() / max((hit | m).sum(), 1)):.3f}")


if __name__ == "__main__":
    main()
