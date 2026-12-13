"""§4.73: extract the SDF surface and calibrate its world frame against the masks.

The integrator's Grid3d has to_world = identity and origin p = 0, so the
256^3 grid spans the unit cube; marching cubes gives the surface in grid
index space.  The volume axis order is not documented, so the world mapping is
chosen empirically: all 6 axis permutations x 8 sign flips are projected into
the 16 views, and the one with the best mean silhouette IoU against the
observed foreground masks is kept.
"""
import itertools, json, os
import cv2
import numpy as np
from skimage import measure

CKPT = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt"
OUT = r"D:/projPaperNew/results/head_prior_73"
MASKS = os.path.join(OUT, "masks")
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
N = 512
F = N / 2.0 / np.tan(np.deg2rad(45.0))  # x_fov 90 deg


def project(V, W2C):
    # V (M,3) world, W2C (4,4) world->camera (camera looks +z, x right, y up)
    P = V @ W2C[:3, :3].T + W2C[:3, 3]
    z = P[:, 2]
    ok = z > 1e-6
    u = np.full(len(V), -1.0); v = np.full(len(V), -1.0)
    u[ok] = F * P[ok, 0] / z[ok] + N / 2.0
    v[ok] = N / 2.0 - F * P[ok, 1] / z[ok]
    return u, v, z, ok


def silhouette(u, v, z, ok):
    m = np.zeros((N, N), bool)
    sel = ok & (u >= 0) & (u < N) & (v >= 0) & (v < N)
    ui = u[sel].astype(np.int64); vi = v[sel].astype(np.int64)
    zi = z[sel]
    # z-buffer: keep nearest per pixel
    order = np.argsort(-zi)  # far first, near overwrites
    m[vi[order], ui[order]] = True
    return m


def iou(a, b):
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def main():
    import torch
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    vol = ck["pipeline"]["SamplingIntegrator.sdf.data"].float().numpy().reshape(256, 256, 256)
    print("vol", vol.shape, float(vol.min()), float(vol.max()))
    verts, faces, normals, _ = measure.marching_cubes(vol, level=0.0,
                                                      spacing=(1.0 / 255,) * 3)
    print("mesh", verts.shape, faces.shape)
    cams = json.load(open(os.path.join(OUT, "cameras_73.json")))["frames"]
    W2C = {}
    for st in FRAMES:
        T = np.array(cams[st]["c2w_canonical"], np.float64)
        W2C[st] = np.linalg.inv(T)
    masks = {st: cv2.imread(os.path.join(MASKS, st + ".png"), cv2.IMREAD_GRAYSCALE) > 127
             for st in FRAMES}
    probe = ["0004", "0054", "0104", "0154"]
    best = None
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((1, -1), repeat=3):
            # grid index -> world: (i,j,k) -> 0..1; apply perm and flip about 0.5
            V = verts[:, perm] * np.array(flips) + (np.array(flips) < 0) * 1.0
            ious = []
            for st in probe:
                u, v, z, ok = project(V, W2C[st])
                ious.append(iou(silhouette(u, v, z, ok), masks[st]))
            m = float(np.mean(ious))
            if best is None or m > best[0]:
                best = (m, perm, flips, ious)
    print("best IoU %.4f perm %s flips %s" % (best[0], best[1], best[2]))
    print("per-probe", [round(x, 4) for x in best[3]])
    m, perm, flips, _ = best
    V = verts[:, perm] * np.array(flips) + (np.array(flips) < 0) * 1.0
    Nw = normals[:, perm] * np.array(flips)
    ious = {}
    for st in FRAMES:
        u, v, z, ok = project(V, W2C[st])
        ious[st] = iou(silhouette(u, v, z, ok), masks[st])
    print("all IoU", {k: round(v, 4) for k, v in ious.items()})
    np.savez_compressed(os.path.join(OUT, "surface_73.npz"),
                        verts=V.astype(np.float32), faces=faces.astype(np.int32),
                        normals=Nw.astype(np.float32), perm=np.array(perm), flips=np.array(flips))
    json.dump({"perm": perm, "flips": flips, "iou": ious, "mean_probe": m},
              open(os.path.join(OUT, "surface_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
