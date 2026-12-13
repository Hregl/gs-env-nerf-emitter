"""§4.52 fork configs: Teapot u250 -> u320, original loss (A) and albedo-sRGB (B).

Both arms resume from step-2250 (the last checkpoint before the u255
resolution upsample) of the Teapot GS endpoint run and run the same remaining
70 updates.  Arm B switches only the base-colour (principled base_color)
gradient to an sRGB squared error on the training foreground from u255 on;
the replacement is gated by ALB_SRGB at launch.
"""
import os
import re

SRC = (r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/"
       r"teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/config.yml")
OUT = r"D:/projPaperNew/third_party/nerf-emitter-main/configs"
SRC_RUN = ("outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
           "sdf-nerfacto/v1/nerfstudio_models")
LOAD_STEP = 2250


def make(name, arm):
    lines = open(SRC, encoding="utf-8").read().splitlines()
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("experiment_name:"):
            out.append(f"experiment_name: {name}")
            i += 1
            continue
        if ln.startswith("load_dir: !!python/object/apply:pathlib.WindowsPath"):
            out.append("load_dir: !!python/object/apply:pathlib.WindowsPath")
            for part in SRC_RUN.split("/"):
                out.append(f"- {part}")
            i += 1
            while i < len(lines) and lines[i].startswith("- "):
                i += 1
            continue
        if ln.startswith("load_step:"):
            out.append(f"load_step: {LOAD_STEP}")
            i += 1
            continue
        if ln.startswith("max_num_iterations:"):
            out.append("max_num_iterations: 2320")
            i += 1
            continue
        if ln.startswith("save_only_latest_checkpoint:"):
            out.append("save_only_latest_checkpoint: true")
            i += 1
            continue
        if ln.startswith("steps_per_save:"):
            out.append("steps_per_save: 10")
            i += 1
            continue
        out.append(ln)
        i += 1
    p = os.path.join(OUT, f"teapot_alb_srgb_{arm}_u320.yml")
    open(p, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("wrote", p)


for n, a in (("teapot_alb_srgb_a_u320", "a"), ("teapot_alb_srgb_b_u320", "b")):
    make(n, a)
