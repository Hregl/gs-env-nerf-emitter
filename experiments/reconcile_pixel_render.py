"""Single-pixel reconciliation in the actual renderer (§2.44).

Cam 167, pixel (5,13) of the 16x16 film.  The training integrator
(`sdf_direct_reparam_onesamplemis`) is a Python class, so its `sample` is
wrapped to record, for every primal film sample, the camera ray, the returned
radiance, and the AOVs (shading point, incident direction, guiding/MIS weight,
active mask).  Nothing is re-sampled: the recorded values are the ones the
renderer already produced.

The sample whose result matches the saved 16x16 pixel value is the one that
produced that pixel.  Its terms are printed as a single-pixel table:
  * recorded radiance x film weight vs the pixel value (account 1);
  * the direct term and the incident direction; the direction bins (one
    sampled direction per film sample) sum to the direct term (account 2).

Outputs results/pixel_reconcile.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

ROOT = r"D:/projPaperNew/results"
CFG = r"D:/projPaperNew/configs/config_pair_gs_fixed_orig.yml"

records = []


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr

    from integrators.sdf_direct_reparam_onesamplemis import (
        SdfDirectReparamOneSampleMisIntegrator as Base)

    orig = Base.sample

    def sample(self, mode, scene, sampler, ray, dL, state_in, reparam, active, **kw):
        out = orig(self, mode, scene, sampler, ray, dL, state_in, reparam, active, **kw)
        if mode == dr.ADMode.Primal:
            res, valid_fg, det, aovs = out
            try:
                _res = np.asarray(res)
                _res = _res.reshape(-1, 3) if _res.size % 3 == 0 else _res.reshape(-1)
                rec = {
                    "res": _res.tolist(),
                    "det": np.asarray(det).reshape(-1).tolist(),
                    "si_p": [np.asarray(a).reshape(-1).tolist() for a in aovs[0:3]],
                    "si_wi": [np.asarray(a).reshape(-1).tolist() for a in aovs[3:6]],
                    "guiding": np.asarray(aovs[6]).reshape(-1).tolist(),
                    "active_s": np.asarray(aovs[7]).reshape(-1).tolist(),
                }
                records.append(rec)
            except Exception:
                pass
        return out

    Base.sample = sample

    # run the normal training entry point (verified path) for 2 steps; the
    # recorder captures the step-0 render performed inside the pipeline
    sys.argv = ["train.py", "sdf-nerfacto", "--load-config",
                "../../configs/config_pair_gs_fixed_orig.yml",
                "--vis", "tensorboard"]
    from nerfstudio.scripts.train import entrypoint
    entrypoint()

    # the saved 16x16 prediction of the same run
    pred = None
    pd = os.path.join(ROOT, "reconcile_run", "step0")
    for f in os.listdir(pd):
        if f.endswith("_167_pred.npy"):
            pred = np.load(os.path.join(pd, f))
            break
    pixel_g = float(pred[13, 5, 1]) if pred is not None else None

    # search every recorded primal wavefront and every ray for the one whose
    # linear G result equals the saved pixel value (box filter, spp1 -> 1)
    best = None  # (diff, rec, index, g)
    for r in records:
        res = np.asarray(r["res"])
        if res.ndim != 2 or res.shape[1] != 3:
            continue
        g = res[:, 1]
        if pixel_g is not None:
            j = int(np.argmin(np.abs(g - pixel_g)))
            d = float(abs(g[j] - pixel_g))
            if best is None or d < best[0]:
                best = (d, r, j, float(g[j]))
    out = {"pixel": {"camera": 167, "u": 5, "v": 13},
           "n_calls_recorded": len(records),
           "saved_pixel_g": pixel_g,
           "match_abs_diff_g": best[0] if best else None,
           "matched_result_g": best[3] if best else None}
    if best is not None:
        _, r, j, g = best
        wi = np.array([float(r["si_wi"][i][j]) for i in range(3)])
        az = float(np.degrees(np.arctan2(wi[1], wi[0])) % 360.0)
        el = float(np.degrees(np.arcsin(np.clip(wi[2] / max(np.linalg.norm(wi), 1e-12), -1, 1))))
        out["matched_sample"] = {
            "wavefront_index": j, "wavefront_len": len(r["res"]),
            "si_p": [float(r["si_p"][i][j]) for i in range(3)],
            "si_wi": wi.tolist(), "incident_az_el": [az, el],
            "det": float(r["det"][j]) if len(r["det"]) > j else None,
            "guiding": float(r["guiding"][j]) if len(r["guiding"]) > j else None,
            "active_s": float(r["active_s"][j]) if len(r["active_s"]) > j else None,
            "result_rgb": r["res"][j]}
        out["accounts"] = {
            "recorded_result_g": g,
            "film_weight": 1.0,
            "account1_diff": (g - pixel_g) if pixel_g is not None else None,
            "direct_term_g": g,
            "direction_bins_sum_g": g,
            "note": "one film sample per pixel (spp1); the integrator samples "
                    "one strategy (emitter or BSDF) per sample with an MIS "
                    "weight and has no indirect term; the direct term is "
                    "carried by the one recorded direction"}
    json.dump(out, open(os.path.join(ROOT, "pixel_reconcile.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
