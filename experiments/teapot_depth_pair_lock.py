"""§3.3 input lock: assert the A/Bm pair differs only in the 16 lamp Gaussians
(centres/scales), record file hashes and the input provenance.

A  = results/teapot_env_gs_near4k_g1.pt   (fixed radius 1.5, g = 1; identical to
     teapot_env_gs_near4k.pt within float32 - verified here)
Bm = results/teapot_gs_near4k_depthB_matched.pt  (corrected depth shell with the
     per-channel coefficients 0.9967 / 0.9962 / 0.9958 applied to the whole
     shell's radiance)

Provenance: both lights take their radiance from the captured GT map
(env.exr) and no per-Gaussian fit; Bm's depths alone come from the training
images' multi-view localisation (7 validated emitters, 16 lamp Gaussians moved
to 0.636-0.917 GL).  The object checkpoint is the shared step-1999 from
teapot-unirough-0.2_bedroom_v2_mappair_init.

Usage: python experiments/teapot_depth_pair_lock.py
"""
import hashlib
import json
import os

import torch

ROOT = r"D:/projPaperNew"
A = ROOT + "/results/teapot_env_gs_near4k_g1.pt"
A_ORIG = ROOT + "/results/teapot_env_gs_near4k.pt"
B = ROOT + "/results/teapot_gs_near4k_depthB.pt"
BM = ROOT + "/results/teapot_gs_near4k_depthB_matched.pt"
CKPT = ROOT + "/third_party/nerf-emitter-main/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models/step-000001999.ckpt"
BUILD = ROOT + "/results/teapot_depth_build/build.json"
OUT = ROOT + "/results/teapot_depth_pair"
C0 = 0.28209479177387814


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    build = json.load(open(BUILD))
    moved = sorted(int(i) for i in build["moved_index"])
    a = torch.load(A, map_location="cpu", weights_only=False)
    ao = torch.load(A_ORIG, map_location="cpu", weights_only=False)
    b = torch.load(B, map_location="cpu", weights_only=False)
    bm = torch.load(BM, map_location="cpu", weights_only=False)

    checks = {}
    for k in ("centers", "scales", "quats", "opacities", "sh"):
        checks[f"g1_equals_near4k_{k}"] = bool(torch.allclose(a[k], ao[k], atol=1e-6))
    rows_c = sorted(torch.nonzero((a["centers"] - bm["centers"]).abs().sum(1) > 1e-8).flatten().tolist())
    rows_s = sorted(torch.nonzero((a["scales"] - bm["scales"]).abs().sum(1) > 1e-8).flatten().tolist())
    checks["moved_rows_match_build_centers"] = rows_c == moved
    checks["moved_rows_match_build_scales"] = rows_s == moved
    checks["quats_equal"] = bool(torch.equal(a["quats"], bm["quats"]))
    checks["opacities_equal"] = bool(torch.equal(a["opacities"], bm["opacities"]))
    # radiance ratio A/Bm implied by SH (should be ~1/coeff per channel, constant)
    rA = (0.5 + C0 * a["sh"][:, 0, :].double()) * a["opacities"][:, None].double()
    rBm = (0.5 + C0 * bm["sh"][:, 0, :].double()) * bm["opacities"][:, None].double()
    ratio = (rBm / torch.clamp(rA, min=1e-12)).numpy()
    import numpy as np
    checks["radiance_ratio_A_over_Bm_median"] = [float(x) for x in np.median(ratio, 0)]
    checks["radiance_ratio_std"] = [float(x) for x in np.std(ratio, 0)]
    checks["n_moved"] = len(moved)
    checks["moved_rows"] = moved
    checks["depth_range"] = build["depth_range"]
    checks["scale_per_channel"] = build["scale_per_channel"]
    checks["sha256"] = {"A_g1": sha(A), "A_orig": sha(A_ORIG), "B": sha(B), "Bm": sha(BM),
                        "step1999": sha(CKPT)}
    checks["sizes"] = {k: os.path.getsize(p) for k, p in
                       (("A_g1", A), ("A_orig", A_ORIG), ("B", B), ("Bm", BM), ("step1999", CKPT))}
    checks["provenance"] = {
        "light_radiance": "captured GT map env.exr (both arms; no per-Gaussian fit)",
        "light_depth": "A: fixed radius 1.5 GL; Bm: 16 lamp Gaussians at depths measured "
                       "from the training images (7 validated emitters, 0.636-0.917 GL)",
        "object_init": "step-1999 from teapot-unirough-0.2_bedroom_v2_mappair_init",
        "training": "24 updates, seed 42/43, frozen lights, SDF + base colour + roughness",
        "A_protocol_reuse": "brightcal_g1: seed 42, load step 1999, 24 updates, same "
                            "opt config; final checkpoint step-2023 sha 8a21e7f5cc13eac4",
    }
    json.dump(checks, open(os.path.join(OUT, "input_lock.json"), "w"), indent=2)
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    print(json.dumps(checks, indent=1)[:4000])
    print("ALL ASSERTIONS PASS" if ok else "ASSERTION FAILURE")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
