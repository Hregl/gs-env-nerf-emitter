"""§4.34 readout 1+2: Q' at the new cameras and transfer to the object positions."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, torch, cv2
from collections import defaultdict
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
POS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]),
       "posR": CENTER + np.array([0.5, 0, 0]), "posN": np.array([0.35, -0.35, 1.2])}
TARGET = np.array([0., 0., 2.1])
from lightval_floor_value import exr, lum, patch_of


def cellkey(pid, ph):
    return f"{int(pid)}:{int(math.floor((ph[0] + 2) / 0.5))}:{int(math.floor((ph[1] + 2) / 0.5))}"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    from lightval_scene import scene_dict, look_at
    L = {}
    for arm in ("P", "Q", "Qp"):
        ck = torch.load(os.path.join(OUT, f"gs_light_{arm}.pt"), map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 2.2, 0.7, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        L[arm] = (gs, ix, qc)

    def query(arm, o, d):
        gs, ix, qc = L[arm]
        o_t = torch.tensor(np.asarray(o, np.float64)).cuda()
        d_t = torch.tensor(np.asarray(d, np.float64)).cuda()
        out = np.zeros((len(o_t), 3))
        for st in range(0, len(o_t), 8192):
            en = min(st + 8192, len(o_t))
            out[st:en] = query_indexed(gs, o_t[st:en], d_t[st:en], ix, cfg=qc).cpu().numpy()
        return out

    # ---- new cameras: every upward ray that entered Q'
    info = json.load(open(os.path.join(OUT, "extra_views.json")))
    train = defaultdict(list)
    up_overall = []
    for k, pose in enumerate(info["poses"]):
        pose = np.array(pose)
        img = exr(os.path.join(OUT, "images_extra_up", f"{k:04d}.exr"))
        T = mi.ScalarTransform4f.look_at(origin=[float(c) for c in pose],
                                         target=[float(c) for c in TARGET], up=[0., 0., 1.])
        sc = mi.load_dict(scene_dict(T))
        sensor = sc.sensors()[0]
        yy, xx = np.mgrid[0:512:8, 0:512:8]
        yy = yy.ravel(); xx = xx.ravel()
        posp = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
        rays, _ = sensor.sample_ray(0., 0., posp, mi.Point2f(0.5, 0.5))
        si = sc.ray_intersect(mi.Ray3f(rays.o, rays.d))
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        ceil = vis & ((pid == 20) | (pid == 22))
        sel = np.nonzero(ceil)[0]
        o = np.asarray(rays.o).reshape(-1, 3)[sel] - CENTER
        d = np.asarray(rays.d).reshape(-1, 3)[sel].astype(np.float64)
        obs = lum(img)[yy[sel], xx[sel]]
        pred = {arm: lum(query(arm, o, d)) for arm in ("P", "Q", "Qp")}
        for ii, r in enumerate(sel):
            c = cellkey(pid[r], ph[r])
            rec = {"obs": float(obs[ii]), "P": float(pred["P"][ii]), "Q": float(pred["Q"][ii]),
                   "Qp": float(pred["Qp"][ii]), "view": k, "point": ph[r].copy()}
            train[c].append(rec); up_overall.append(rec)
    rep = {"n_up_rays": len(up_overall), "train_overall": {}, "train_cells": {}}
    obs = np.array([r["obs"] for r in up_overall])
    for arm in ("P", "Q", "Qp"):
        p = np.array([r[arm] for r in up_overall])
        rep["train_overall"][arm] = {"ratio": float(p.sum() / obs.sum()), "mae": float(np.abs(p - obs).mean()),
                                     "rel_mae": float((np.abs(p - obs) / np.maximum(obs, 1e-9)).mean())}
    cstat = {}
    for c, rs in train.items():
        o_ = np.array([r["obs"] for r in rs])
        e = {"n": len(rs), "obs": float(o_.mean())}
        for arm in ("P", "Q", "Qp"):
            p_ = np.array([r[arm] for r in rs])
            e[arm] = float(p_.mean()); e[arm + "_ratio"] = float(p_.sum() / max(o_.sum(), 1e-12))
            e[arm + "_mae"] = float(np.abs(p_ - o_).mean())
        cstat[c] = e
    rep["train_cells"] = {"n_cells": len(cstat), "cells": cstat}
    # ---- held-out positions
    Wm, Hm = 256, 128
    sens = mi.load_dict({"type": "spherical", "to_world": mi.ScalarTransform4f.translate([0, 0, 0]),
                         "film": {"type": "hdrfilm", "width": Wm, "height": Hm,
                                  "pixel_format": "rgb", "rfilter": {"type": "box"}},
                         "sampler": {"type": "independent", "sample_count": 1}})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    pospix = mi.Point2f(((xx.ravel() + .5) / Wm).astype(np.float32), ((yy.ravel() + .5) / Hm).astype(np.float32))
    rm, _ = sens.sample_ray(0., 0., pospix, mi.Point2f(0.5, 0.5))
    dm = np.asarray(rm.d).reshape(-1, 3).astype(np.float64)
    sc_room = mi.load_dict(scene_dict(None, spherical={"type": "spherical",
        "to_world": mi.ScalarTransform4f.translate(CENTER.tolist()),
        "film": {"type": "hdrfilm", "width": 4, "height": 2, "pixel_format": "rgb"},
        "sampler": {"type": "independent", "sample_count": 1}}))
    rep["held"] = {}
    held_cells = {}
    for name, p in POS.items():
        gt = exr(os.path.join(OUT, "incident", name + ".exr"))[:, :, :3]
        rays_p = mi.Ray3f(mi.Point3f(*[np.full(len(dm), p[k], np.float32) for k in range(3)]),
                          mi.Vector3f(*[dm[:, k].astype(np.float32) for k in range(3)]))
        si = sc_room.ray_intersect(rays_p)
        ph = np.asarray(si.p).reshape(-1, 3)
        vis = np.asarray(si.is_valid())
        pid = patch_of(ph)
        ceil = vis & ((pid == 20) | (pid == 22))
        sel = np.nonzero(ceil)[0]
        predall = {arm: lum(query(arm, np.zeros((len(dm), 3)) + (p - CENTER), dm)) for arm in ("P", "Q", "Qp")}
        pred = {arm: predall[arm][sel] for arm in ("P", "Q", "Qp")}
        yg_all = lum(gt).reshape(-1)
        yg = yg_all[sel]
        per = defaultdict(list)
        for ii, r in enumerate(sel):
            per[cellkey(pid[r], ph[r])].append(ii)
        hc = {}
        for c, ids in per.items():
            ids = np.array(ids)
            e = {"n": len(ids), "GT": float(yg[ids].mean())}
            for arm in ("P", "Q", "Qp"):
                e[arm] = float(pred[arm][ids].mean()); e[arm + "_ratio"] = float(pred[arm][ids].sum() / max(yg[ids].sum(), 1e-12))
                e[arm + "_mae"] = float(np.abs(pred[arm][ids] - yg[ids]).mean())
            hc[c] = e
        held_cells[name] = hc
        # equal-cell-weighted, on shared cells, per patch
        ent = {}
        for patch in (20, 22):
            shared = sorted(set(cstat) & set(hc) & {c for c in hc if c.startswith(str(patch) + ":")})
            if not shared:
                continue
            stats = {"n_cells": len(shared),
                     "n_train_rays": int(sum(cstat[c]["n"] for c in shared)),
                     "n_held_rays": int(sum(hc[c]["n"] for c in shared))}
            for arm in ("P", "Q", "Qp"):
                stats[f"train_ratio_{arm}"] = float(np.mean([cstat[c][arm + "_ratio"] for c in shared]))
                stats[f"train_mae_{arm}"] = float(np.mean([cstat[c][arm + "_mae"] for c in shared]))
                stats[f"held_ratio_{arm}"] = float(np.mean([hc[c][arm + "_ratio"] for c in shared]))
                stats[f"held_mae_{arm}"] = float(np.mean([hc[c][arm + "_mae"] for c in shared]))
                stats[f"gap_{arm}"] = stats[f"held_ratio_{arm}"] - stats[f"train_ratio_{arm}"]
            ent[str(patch)] = stats
        # worst cells by held Qp ratio
        worst = sorted(set(cstat) & set(hc), key=lambda c: hc[c]["Qp_ratio"])[:5]
        ent["worst_cells"] = [{"cell": c, "n_train": cstat[c]["n"], "n_held": hc[c]["n"],
                               "train_ratio_Q": cstat[c]["Q_ratio"], "train_ratio_Qp": cstat[c]["Qp_ratio"],
                               "held_ratio_Q": hc[c]["Q_ratio"], "held_ratio_Qp": hc[c]["Qp_ratio"],
                               "GT": hc[c]["GT"], "Qp": hc[c]["Qp"]} for c in worst]
        # same-physical-point check on the worst three cells
        same = []
        for c in worst[:3]:
            ids = np.array(per[c])
            centroid = ph[sel][ids].mean(0)
            rec = {"cell": c, "centroid": centroid.tolist(), "GT_cell_mean": float(yg[ids].mean())}
            qc_, qp_ = [], []
            for k, pose in enumerate(info["poses"]):
                pose = np.array(pose)
                dd = centroid - pose; dd /= np.linalg.norm(dd)
                qc_.append(float(lum(query("Qp", (pose - CENTER)[None, :], dd[None, :]))[0]))
            for name2, p2 in POS.items():
                dd = centroid - p2; dd /= np.linalg.norm(dd)
                qp_.append(float(lum(query("Qp", (p2 - CENTER)[None, :], dd[None, :]))[0]))
            rec["Qp_new_cameras"] = qc_; rec["Qp_probes"] = qp_
            same.append(rec)
        ent["same_point"] = same
        # incident-map integrals (lamp / ring / non-ceiling rest / ceiling)
        lamp = vis & (np.abs(ph[:, 0] + 1.98) < 0.01) & (np.abs(ph[:, 1]) <= 0.5) & (np.abs(ph[:, 2] - 1.3) <= 0.5)
        lmap = lamp.reshape(Hm, Wm).astype(np.uint8)
        ring = ((cv2.dilate(lmap, np.ones((7, 7), np.uint8)) > 0) & (lmap == 0)).ravel()
        ceilf = ceil.ravel(); rest = (~lamp) & (~ring) & (~ceilf)
        integ = {}
        for tag, m in (("lamp", lamp), ("ring", ring), ("rest_nonceil", rest), ("ceiling", ceilf)):
            row = {"GT": float(yg_all[m].sum())}
            for arm in ("P", "Q", "Qp"):
                row[arm] = float(predall[arm][m].sum() / max(yg_all[m].sum(), 1e-12))
            integ[tag] = row
        ent["integrals"] = integ
        rep["held"][name] = ent
        print("held", name, json.dumps({k: v for k, v in ent.items() if k not in ("worst_cells", "same_point", "integrals")},
                                       indent=1, default=float), flush=True)
        print("  integrals", json.dumps(integ, default=float), flush=True)
        print("  worst", json.dumps(ent["worst_cells"], default=float), flush=True)
        print("  same-point", json.dumps(same, default=float), flush=True)
    rep["held_cells"] = {k: v for k, v in held_cells.items()}
    json.dump(rep, open(os.path.join(OUT, "qprime_eval_34.json"), "w"), indent=2, default=float)
    print("train overall", json.dumps(rep["train_overall"], indent=1, default=float), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
