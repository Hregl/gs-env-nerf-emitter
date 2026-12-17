"""Native isolation render of the R_other path for formal §5.11 rule 1.

Runs the formal renderer for tag JR256 with a runtime selector override that
routes ONLY R_other rows to N (all other rows stay J).  No locked formal file
is edited.  Outputs json/npz to results/head_partition_511/rother_iso/<host>.
"""
import argparse
import os
import sys

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/tools", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11", ROOT + "/Head_5_11",
           ROOT + "/third_party/nerf-emitter-main",
           ROOT + "/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import split511
import head_mix511 as M511


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", required=True)
    args = ap.parse_args()
    orig = split511.select_N

    def select_R_other(tag, p):
        if tag == "JR":
            return p["R_other"]
        return orig(tag, p)

    split511.select_N = select_R_other
    opt = ROOT + "/results/head_partition_511/rother_iso/" + args.host
    masks = opt + "/masks"
    logs = ROOT + "/results/head_partition_511/logs"
    import head_render511 as R
    sys.argv = ["head_render511.py", "--host", args.host,
                "--tags", "JR256", "--frames", args.frames,
                "--seeds", "1,1001", "--nocache", "--resume", "--no-fp",
                "--warmup", "0", "--outdir", opt, "--masks-dir", masks,
                "--logdir", logs]
    R.main()


if __name__ == "__main__":
    main()
