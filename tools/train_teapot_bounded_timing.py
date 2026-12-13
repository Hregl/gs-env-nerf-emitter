"""§4.54 one-step training-entry timing with the bounded Teapot light.

Resumes the A0 Teapot endpoint for one update (u320 -> u321) with the bounded
light and its query boundary, so the measured step time is at the normal
training entry.  Diagnostic only; not a new endpoint.
"""
import importlib.util, os, sys
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ["GS_MAX_DEPTH"] = "2"
os.environ["GS_QUERY_CHUNK"] = "8192"
os.environ["GS_CANDIDATE_K"] = "64"
import torch

LIGHT = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_bounded.pt"
FWD = r"D:/projPaperNew/experiments/teapot_bounded_forward_54.py"
spec = importlib.util.spec_from_file_location("fwd54", FWD)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
m = ck["meta"]
mod.make_bounded(m["lamp_planes"], m["local_lamp_ids"], int(m["n_shell"]))

if __name__ == "__main__":
    sys.argv = ["nerfstudio/scripts/train.py", "sdf-nerfacto",
                "--load-config", "configs/teapot_bounded_timing.yml"]
    import runpy
    runpy.run_path("nerfstudio/scripts/train.py", run_name="__main__")
