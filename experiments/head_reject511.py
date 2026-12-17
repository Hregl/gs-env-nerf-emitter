"""Regression rerun of §5.11 rejection injections.

The original head_verify511.run_case set MIX["reject"] before begin_unit,
then set_tag(... reject default None) overwrote it, so injections never
activated in the first probe run.  This wrapper preserves the pending reject
across set_tag without editing the locked head_verify511.py, runs the
rejection block on frame 0004 into a temp directory, and copies only
reject511.json back to results/head_partition_511.
"""
import os
import shutil
import sys

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT + "/experiments")
sys.path.insert(0, ROOT + "/tools")

import head_mix511 as M511
import head_verify511 as VV

NEW = ROOT + "/results/head_partition_511"
TMP = NEW + "/reject_tmp"


def main():
    os.makedirs(TMP, exist_ok=True)
    orig = M511.set_tag

    def patched(tag, *args, **kwargs):
        pending = M511.MIX.get("reject")
        if kwargs.get("reject") is None and pending is not None:
            kwargs["reject"] = pending
        return orig(tag, *args, **kwargs)

    M511.set_tag = patched
    sys.argv = ["head_verify511.py", "--host", "gs", "--frames", "0004",
                "--outdir", TMP]
    VV.main()
    shutil.copy2(os.path.join(TMP, "reject511.json"),
                 os.path.join(NEW, "reject511.json"))
    import json
    d = json.load(open(os.path.join(NEW, "reject511.json"), encoding="utf-8"))
    print("[reject511_rerun]", json.dumps(d, indent=1), flush=True)


if __name__ == "__main__":
    main()
