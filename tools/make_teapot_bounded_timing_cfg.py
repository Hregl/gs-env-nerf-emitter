"""§4.54 one-step timing config: A0 model + bounded Teapot light, one update."""
import os

SRC = (r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/"
       r"teapot_alb_srgb_a_u320/sdf-nerfacto/v1/config.yml")
OUT = r"D:/projPaperNew/third_party/nerf-emitter-main/configs/teapot_bounded_timing.yml"
SRC_RUN = ("outputs/synthetic/teapot_alb_srgb_a_u320/sdf-nerfacto/v1/nerfstudio_models")
LIGHT = ("D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_bounded.pt")

lines = open(SRC, encoding="utf-8").read().splitlines()
out, i = [], 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("experiment_name:"):
        out.append("experiment_name: teapot_bounded_timing"); i += 1; continue
    if ln.startswith("load_dir: !!python/object/apply:pathlib.WindowsPath"):
        out.append("load_dir: !!python/object/apply:pathlib.WindowsPath")
        for part in SRC_RUN.split("/"):
            out.append(f"- {part}")
        i += 1
        while i < len(lines) and lines[i].startswith("- "):
            i += 1
        continue
    if ln.startswith("load_step:"):
        out.append("load_step: 2319"); i += 1; continue
    if ln.startswith("max_num_iterations:"):
        out.append("max_num_iterations: 2321"); i += 1; continue
    if ln.startswith("save_only_latest_checkpoint:"):
        out.append("save_only_latest_checkpoint: true"); i += 1; continue
    if ln.startswith("steps_per_save:"):
        out.append("steps_per_save: 10"); i += 1; continue
    if ln.strip().startswith("gs_env_checkpoint: !!python/object/apply:pathlib.WindowsPath"):
        indent = ln[:len(ln) - len(ln.lstrip())]
        out.append(f"{indent}gs_env_checkpoint: !!python/object/apply:pathlib.WindowsPath")
        _parts = LIGHT.split("/")
        _parts[0] = _parts[0] + "\\"
        for part in _parts:
            out.append(f"{indent}- {part}")
        i += 1
        while i < len(lines) and lines[i].lstrip().startswith("- "):
            i += 1
        continue
    out.append(ln); i += 1
open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote", OUT)
