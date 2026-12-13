"""§4.56 build the shell-radiance swap light.

Keep the candidate's 63 local near lamps (geometry, opacity, emission), all
query settings and the shared shell geometry; replace only the 4,557 shell
emissions by the original-rule control's values fit on the same 164 build
views.  Verifies the one-to-one row mapping before saving.
"""
import json
import numpy as np
import torch

ORIG = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_original.pt"
CAND = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_bounded.pt"
OUT = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_shellswap.pt"
REPORT = r"D:/projPaperNew/results/teapot_bounded_light_54/shellswap_report.json"

o = torch.load(ORIG, map_location="cpu", weights_only=False)
c = torch.load(CAND, map_location="cpu", weights_only=False)
n_shell = int(c["meta"]["n_shell"])
near_o = (o["centers"].norm(dim=1) < 1.2)
print("original", o["centers"].shape, "near", int(near_o.sum()), "candidate", c["centers"].shape, "n_shell", n_shell)
# one-to-one verification of the shell rows
oc = o["centers"][~near_o]; cc = c["centers"][:n_shell]
rep = {
    "n_shell": n_shell, "n_local": int(c["centers"].shape[0] - n_shell),
    "n_original_near": int(near_o.sum()),
    "centers_max_abs_diff": float((oc - cc).abs().max()),
    "scales_max_abs_diff": float((o["scales"][~near_o] - c["scales"][:n_shell]).abs().max()),
    "quats_max_abs_diff": float((o["quats"][~near_o] - c["quats"][:n_shell]).abs().max()),
    "opacities_max_abs_diff": float((o["opacities"][~near_o] - c["opacities"][:n_shell]).abs().max()),
}
print(json.dumps(rep, indent=1))
assert rep["centers_max_abs_diff"] == 0.0 and rep["opacities_max_abs_diff"] == 0.0
# swapped light
sw = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in c.items()}
sh = c["sh"].clone()
sh[:n_shell] = o["sh"][~near_o]
sw["sh"] = sh
meta = dict(c["meta"])
meta.update({"rule": "shellswap", "radius": 1.5,
             "shell_source": "teapot_light_original.pt (same 164-view fit)",
             "near_source": "teapot_light_bounded.pt (63 local Gaussians, unchanged emission)",
             "row_mapping": "candidate shell [0:n_shell] == original centers[~near], order preserved"})
sw["meta"] = meta
torch.save(sw, OUT)
# verify
e_o = torch.clamp(0.5 + 0.28209479177387814 * o["sh"], min=0)
e_c = torch.clamp(0.5 + 0.28209479177387814 * c["sh"], min=0)
e_s = torch.clamp(0.5 + 0.28209479177387814 * sw["sh"], min=0)
rep["shell_emission_max_abs_diff_vs_original"] = float((e_s[:n_shell] - e_o[~near_o]).abs().max())
rep["local_emission_max_abs_diff_vs_candidate"] = float((e_s[n_shell:] - e_c[n_shell:]).abs().max())
rep["shell_emission_mean_original"] = float(e_o[~near_o].mean())
rep["shell_emission_mean_candidate"] = float(e_c[:n_shell].mean())
rep["local_emission_mean"] = float(e_c[n_shell:].mean())
json.dump(rep, open(REPORT, "w"), indent=2)
print(json.dumps(rep, indent=1))
print("wrote", OUT)
