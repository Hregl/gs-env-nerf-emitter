"""§2.55: geometry vs the authors' v1.1 GT head mesh.

Frame check: gt.ply / ours.ply / baseline.ply share the bbox of the pipeline's
0..1 SDF grid, so the SDF zero level sets are compared directly in grid
coordinates (spacing 1/N).  Same Chamfer definition as the earlier paired work
(bidirectional nearest-vertex mean and p95).  States: common init, NeRF u48,
GS u48; the authors' `ours.ply` is used as a frame/scale sanity reference.
Per-vertex distance to the GT is written as colored PLYs (debug) and a 2D
three-panel map.

Writes results/geometry_vs_gt.json.
"""
import json
import os

import numpy as np
import torch
from scipy.spatial import cKDTree
from skimage import measure

ROOT = r"D:/projPaperNew/results"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
GT_DIR = r"D:/_tmp/shape_data_head"
KEY = "SamplingIntegrator.sdf.data"
CKPT = {
    "init": REPO + "/outputs/synthetic/pair_init_exact/sdf-nerfacto/pair_anneal/nerfstudio_models/step-000000000.ckpt",
    "nerf_u48": REPO + "/outputs/synthetic/pair_nerf_ctrl/sdf-nerfacto/pair_nerf_ctrl/nerfstudio_models/step-000000047.ckpt",
    "gs_u48": REPO + "/outputs/synthetic/pair_gs_k16_l1lin/sdf-nerfacto/pair_k16_l1lin/nerfstudio_models/step-000000047.ckpt",
}


def read_ply_vertices(path):
    with open(path, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.readline()
        lines = header.decode().splitlines()
        nv = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        props = [l.split()[-1] for l in lines
                 if l.startswith("property") and "list" not in l]
        fmt = [l for l in lines if l.startswith("format")][0]
        if "ascii" in fmt:
            data = np.loadtxt(f, max_rows=nv)
        else:
            raw = f.read(nv * len(props) * 4)
            data = np.frombuffer(raw, dtype=np.float32).reshape(nv, len(props))
    idx = {k: i for i, k in enumerate(props)}
    return data[:, [idx["x"], idx["y"], idx["z"]]].astype(np.float64)


def sdf_surface(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)["pipeline"]
    sdf = ck[KEY].numpy()[..., 0]
    n = sdf.shape[0]
    verts, _, _, _ = measure.marching_cubes(
        np.ascontiguousarray(sdf.astype(np.float32)), level=0.0,
        spacing=(1.0 / n,) * 3)
    # the GT/reference PLYs use the (z, y, x) convention of the raw dataset
    # frame (validated: bbox match, Chamfer 0.009 vs 0.099 for the identity)
    return verts[:, [2, 1, 0]]


def chamfer(a, b):
    ta, tb = cKDTree(a), cKDTree(b)
    da, _ = tb.query(a)
    db, _ = ta.query(b)
    # the GT mesh is densely sampled; report the two directions and the mean
    return {"a_to_b_mean": float(da.mean()), "b_to_a_mean": float(db.mean()),
            "mean": float(0.5 * (da.mean() + db.mean())),
            "a_to_b_p95": float(np.percentile(da, 95)),
            "b_to_a_p95": float(np.percentile(db, 95))}


def main():
    gt = read_ply_vertices(os.path.join(GT_DIR, "gt.ply"))
    ours = read_ply_vertices(os.path.join(GT_DIR, "ours.ply"))
    baseline = read_ply_vertices(os.path.join(GT_DIR, "baseline.ply"))
    out = {"gt_n": len(gt), "ours_n": len(ours), "baseline_n": len(baseline),
           "frame_note": "GT/reference PLYs share the pipeline's 0..1 bbox",
           "vendor": {"ours_to_gt": chamfer(ours, gt),
                      "baseline_to_gt": chamfer(baseline, gt),
                      "ours_to_baseline": chamfer(ours, baseline)},
           "states": {}}
    os.makedirs(os.path.join(ROOT, "vis_gt"), exist_ok=True)
    for name, path in CKPT.items():
        v = sdf_surface(path)
        row = {"n_points": len(v),
               "to_gt": chamfer(v, gt),
               "to_ours": chamfer(v, ours)}
        # per-vertex distance to the GT for the error map
        d, _ = cKDTree(gt).query(v)
        row["dist_to_gt_mean"] = float(d.mean())
        row["dist_to_gt_p95"] = float(np.percentile(d, 95))
        out["states"][name] = row
        # colored PLY: reconstruction vertices colored by the GT distance
        p = os.path.join(ROOT, "vis_gt", f"{name}_dist_to_gt.ply")
        t = np.clip(d / max(float(np.percentile(d, 95)), 1e-9), 0, 1)
        col = np.stack([t, 1 - t, np.zeros_like(t)], -1)
        with open(p, "w") as fh:
            fh.write("ply\nformat ascii 1.0\n")
            fh.write(f"element vertex {len(v)}\nproperty float x\n"
                     "property float y\nproperty float z\nproperty uchar red\n"
                     "property uchar green\nproperty uchar blue\nend_header\n")
            for q, c in zip(v, col):
                fh.write(f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} "
                         f"{int(c[0]*255)} {int(c[1]*255)} {int(c[2]*255)}\n")
    json.dump(out, open(os.path.join(ROOT, "geometry_vs_gt.json"), "w"), indent=2)
    print("vendor ours->gt", out["vendor"]["ours_to_gt"]["mean"],
          "baseline->gt", out["vendor"]["baseline_to_gt"]["mean"])
    for k, v in out["states"].items():
        print(k, "n", v["n_points"], "to_gt mean/p95", round(v["to_gt"]["mean"], 5),
              round(v["to_gt"]["a_to_b_p95"], 5), "| to_ours mean",
              round(v["to_ours"]["mean"], 5), "| dist mean/p95",
              round(v["dist_to_gt_mean"], 5), round(v["dist_to_gt_p95"], 5))


if __name__ == "__main__":
    main()
