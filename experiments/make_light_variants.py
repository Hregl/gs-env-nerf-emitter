"""Build the lamp-only and shell-only variants of the final GS light.

The other component's emitted radiance is zeroed (SH DC set so that
emission = 0) while its opacity is kept, so transmittance and occlusion are
unchanged.  The calibrated variant is produced by calibrate_gs_light.py.
"""
import torch

SRC = r"D:/projPaperNew/results/head_env_final_near.pt"
SH_C0 = 0.28209479177387814


def main():
    d = torch.load(SRC, map_location="cpu", weights_only=False)
    n_far = int(d["meta"]["n_far"])
    for name, sl in (("lamponly", slice(0, n_far)),      # zero the shell
                     ("shellonly", slice(n_far, None))):  # zero the lamp
        sh = d["sh"].clone()
        sh[sl] = 0.0
        sh[sl, 0, :] = -0.5 / SH_C0
        out = dict(d)
        out["sh"] = sh
        out["meta"] = dict(d["meta"])
        out["meta"]["variant"] = name
        p = rf"D:/projPaperNew/results/head_env_final_near_{name}.pt"
        torch.save(out, p)
        print("wrote", p)


if __name__ == "__main__":
    main()
