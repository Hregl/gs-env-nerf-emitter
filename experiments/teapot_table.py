"""Print the Teapot cross-arm table: NeRF baseline vs GS frozen vs GS gain.

Reads, for every arm that has results:
  relight metric.json (3 envs), novel_metric.json, the Chamfer to gt_face.ply,
  the roughness scalar and the base-colour band mean from the checkpoint.
Missing entries are shown as '-', so the table can be run while the GS arms
are still training.

Usage: python experiments/teapot_table.py
"""
import json
import os

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
ARMS = [
    ("NeRF", "teapot-unirough-0.2_bedroom_v2"),
    ("GS frozen", "teapot-unirough-0.2_bedroom_v2_gs_frozen"),
    ("GS gain", "teapot-unirough-0.2_bedroom_v2_gs_gain"),
]


def read_ply_vertices(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if line.strip() == b"end_header":
                break
        h = hdr.decode("ascii", errors="ignore")
        nv = int([l for l in h.splitlines() if l.startswith("element vertex")][0].split()[-1])
        props = []
        for l in h.splitlines():
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                p = l.split()
                props.append((p[-2], p[-1]))
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
        sizes = [np.dtype(dt[t]).itemsize for t, _ in props]
        stride = sum(sizes)
        buf = np.frombuffer(f.read(nv * stride), dtype=np.uint8).reshape(nv, stride)
        out = np.zeros((nv, 3), np.float64)
        names = [n for _, n in props]
        for j, n in enumerate(("x", "y", "z")):
            k = names.index(n)
            off = sum(sizes[:k])
            out[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
        return out


def main():
    G = read_ply_vertices(GT_MESH)
    rows = []
    for name, exp in ARMS:
        res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
        out = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1")
        r = {"arm": name}
        ps = []
        for e in ENVS:
            p = os.path.join(res, e, "metric.json")
            if os.path.exists(p):
                ps.append(json.load(open(p))["results"]["psnr"])
        r["relight"] = np.mean(ps) if len(ps) == 3 else None
        p = os.path.join(res, "novel_metric.json")
        r["novel"] = json.load(open(p))["results"]["psnr"] if os.path.exists(p) else None
        mesh = os.path.join(res, "sdf_marching_cubes_mesh.ply")
        if os.path.exists(mesh):
            A = read_ply_vertices(mesh)
            da, _ = cKDTree(G).query(A)
            db, _ = cKDTree(A).query(G)
            r["cd"] = 0.5 * ((da ** 2).mean() + (db ** 2).mean())
        else:
            r["cd"] = None
        ck = os.path.join(out, "nerfstudio_models/step-000002319.ckpt")
        if os.path.exists(ck):
            d = torch.load(ck, map_location="cpu", weights_only=False)["pipeline"]
            r["rough"] = float(d["principled-bsdf.roughness.volume.data"].numpy().reshape(-1)[0])
            sdf = d["SamplingIntegrator.sdf.data"].numpy()[..., 0]
            alb = d["principled-bsdf.base_color.volume.data"].numpy()
            r["alb"] = alb[np.abs(sdf) < 0.02].mean(0).tolist()
        else:
            r["rough"] = None
            r["alb"] = None
        rows.append(r)

    def fmt(x, spec=".3f"):
        return "-" if x is None else format(x, spec)

    print(f"{'arm':10s} {'relight':>8s} {'novel':>8s} {'CD(mean_sq)':>12s} "
          f"{'rough':>6s}  albedo band mean")
    for r in rows:
        alb = "-" if r["alb"] is None else "/".join(f"{x:.3f}" for x in r["alb"])
        print(f"{r['arm']:10s} {fmt(r['relight']):>8s} {fmt(r['novel']):>8s} "
              f"{fmt(r['cd'], '.3e'):>12s} {fmt(r['rough'], '.4f'):>6s}  {alb}")


if __name__ == "__main__":
    main()
