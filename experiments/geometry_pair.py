"""Geometry of the paired reconstructions: Chamfer of the SDF zero level set
to the v3 reference and to the mask-based visual hull.

The Head release has no GT mesh (the official release contains only images,
masks, env maps and the TSDF init voxels), so the reference is the v3 SDF
(the original NeRF Emitter reconstruction) and the independent proxy is the
64^3 visual hull from the 200 masks.

Run:
    python experiments/geometry_pair.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from scipy.spatial import cKDTree
from skimage import measure

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
V3 = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
# Run timestamp of the paired reconstruction (the §2.35 run used "pair"; the
# annealed-lr rerun uses "pair_anneal").
TS = os.environ.get("PAIR_TIMESTAMP", "pair")
LAST_TAG = os.environ.get("PAIR_LAST_TAG", "240")   # key suffix for the last step
LAST_STEP = int(os.environ.get("PAIR_LAST_STEP", "239"))


def _pair_ckpt(arm: str, step: int) -> str:
    return (f"{REPO}/outputs/synthetic/{arm}/sdf-nerfacto/{TS}"
            f"/nerfstudio_models/step-{step:09d}.ckpt")


PAIRS = {
    f"{arm}_s0": _pair_ckpt(f"pair_{arm}", 0) for arm in ("gs", "nerf")
}
PAIRS.update({
    f"{arm}_s120": _pair_ckpt(f"pair_{arm}", 120) for arm in ("gs", "nerf")
})
PAIRS.update({
    f"{arm}_s{LAST_TAG}": _pair_ckpt(f"pair_{arm}", LAST_STEP)
    for arm in ("gs", "nerf")
})
HULL = r"D:/projPaperNew/results/head_visual_hull.npz"
OUT = os.environ.get("PAIR_GEOM_JSON",
                     r"D:/projPaperNew/results/geometry_pair.json")
KEY = "SamplingIntegrator.sdf.data"


def points_from_sdf(sdf, level=0.0):
    verts, faces, _, _ = measure.marching_cubes(
        np.ascontiguousarray(sdf.astype(np.float32)), level=level,
        spacing=(1.0 / sdf.shape[0],) * 3)
    return verts


def load_sdf(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["pipeline"][KEY].numpy()[..., 0]


def chamfer(a, b):
    ta, tb = cKDTree(a), cKDTree(b)
    da, _ = tb.query(a)
    db, _ = ta.query(b)
    return {"mean": float(0.5 * (da.mean() + db.mean())),
            "a_to_b_mean": float(da.mean()), "b_to_a_mean": float(db.mean()),
            "a_to_b_p95": float(np.percentile(da, 95)),
            "b_to_a_p95": float(np.percentile(db, 95))}


def main():
    out = {}
    v3_sdf = load_sdf(V3)
    v3_pts = points_from_sdf(v3_sdf)
    hull = np.load(HULL)
    hull_pts = points_from_sdf(hull["sdf"])
    out["reference"] = {"v3_points": len(v3_pts), "hull_points": len(hull_pts),
                        "note": "no GT mesh in the release; v3 SDF is the "
                                "reference, the 64^3 visual hull the proxy"}
    for name, path in PAIRS.items():
        if not os.path.exists(path):
            out[name] = None
            continue
        sdf = load_sdf(path)
        pts = points_from_sdf(sdf)
        out[name] = {"n_points": len(pts),
                     "to_v3": chamfer(pts, v3_pts),
                     "to_hull": chamfer(pts, hull_pts)}
        print(name, json.dumps(out[name]), flush=True)
    # the v3 against the hull, for scale
    out["v3_to_hull"] = chamfer(v3_pts, hull_pts)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
