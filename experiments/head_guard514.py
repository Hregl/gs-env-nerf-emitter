"""§5.14 restricted read-only data whitelist for a new evaluation process.

Does NOT modify, delete or globally disable the §5.13 sealed-view guard in
head_train513.py.  This module is imported only by new §5.14 evaluation
processes.  It:

* permits InputDataset image/mask reads only for the exact fixed held-out test
  frames (novel mode) or the exact selected official relight environment
  (relight mode);
* blocks every other image/mask path;
* disables the upstream MitsubaDataManager eager training-image cache so that
  evaluation setup never reads the 180 training images or a capture cache;
* records every allowed image/mask read for provenance.

The training launcher is never imported or invoked by these processes.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party" / "nerf-emitter-main"
DATA_ROOT = REPO / "data" / "instant-ngp" / "head_in_staircase_v2_rotated"
REL_ROOT = REPO / "data" / "instant-ngp" / "relight_evaluate"
TEST = ["0009","0019","0029","0039","0049","0059","0069","0079","0089","0099",
        "0109","0119","0129","0139","0149","0159","0169","0179","0189","0198"]
REL = [f"{i:04d}" for i in range(20)]
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]

_STATE = {"installed": False, "mode": None, "env": None, "allowed": set(),
          "reads": {}, "blocked": [], "disabled_train_cache": False}


def _canon(p):
    try:
        return str(Path(str(p)).resolve()).lower()
    except Exception:
        return str(p).replace("\\", "/").lower()


def _paths_for(mode, env=None):
    allowed = {}
    if mode == "novel":
        for stem in TEST:
            allowed[_canon(DATA_ROOT / "images" / f"{stem}.exr")] = ("image", stem)
            allowed[_canon(DATA_ROOT / "masks" / f"{stem}.png")] = ("mask", stem)
    elif mode == "relight":
        if env not in ENVS:
            raise ValueError(("relight env", env))
        base = REL_ROOT / f"head_in_{env}"
        for stem in REL:
            allowed[_canon(base / "images" / f"{stem}.exr")] = ("image", f"{env}/{stem}")
            allowed[_canon(base / "masks" / f"{stem}.png")] = ("mask", f"{env}/{stem}")
    elif mode == "internal":
        # technical/audit replay only; never used for formal test rendering
        for stem in ("0004", "0016", "0104", "0166"):
            allowed[_canon(DATA_ROOT / "images" / f"{stem}.exr")] = ("image", stem)
            allowed[_canon(DATA_ROOT / "masks" / f"{stem}.png")] = ("mask", stem)
    else:
        raise ValueError(("guard mode", mode))
    return allowed


def _check(path, via):
    p = _canon(path)
    rec = _STATE["allowed"].get(p)
    if rec is None:
        _STATE["blocked"].append({"path": str(path), "via": via})
        raise RuntimeError(f"§5.14 restricted whitelist blocked {via} read: {path}")
    kind, tag = rec
    key = f"{kind}:{tag}"
    _STATE["reads"][key] = _STATE["reads"].get(key, 0) + 1
    return rec


def install(mode, env=None):
    """Install the whitelist in this fresh process and disable train caching."""
    if _STATE["installed"]:
        if _STATE["mode"] != mode or _STATE["env"] != env:
            raise RuntimeError("guard514 already installed for another mode")
        return _STATE
    from nerfstudio.data.datasets.base_dataset import InputDataset
    from nerfstudio.data.datamanagers.mitsuba_datamanager import MitsubaDataManager
    if getattr(InputDataset, "_sealed_guard_513", False):
        # The old guard stays intact; a new eval process must not have it
        # silently enabled because it would block the whitelisted test views.
        raise RuntimeError("§5.13 sealed guard already active; use a fresh eval process")
    _STATE['allowed'] = _paths_for(mode, env)
    _STATE['mode'] = mode
    _STATE['env'] = env

    orig_get_data = InputDataset.get_data
    orig_get_numpy = InputDataset.get_numpy_image
    orig_cached = InputDataset.cached_imread
    orig_cache_images = MitsubaDataManager.cache_images

    def guarded_get_data(self, image_idx):
        po = self._dataparser_outputs
        try:
            _check(po.image_filenames[int(image_idx)], "get_data/image")
            if po.mask_filenames is not None:
                _check(po.mask_filenames[int(image_idx)], "get_data/mask")
        except IndexError:
            pass
        return orig_get_data(self, image_idx)

    def guarded_get_numpy(self, image_idx):
        try:
            _check(self._dataparser_outputs.image_filenames[int(image_idx)],
                   "get_numpy_image")
        except IndexError:
            pass
        return orig_get_numpy(self, image_idx)

    def guarded_cached_imread(cls, image_filename):
        _check(image_filename, "cached_imread")
        return orig_cached.__func__(cls, image_filename)

    def no_cache_images(self, cache_images_option):
        _STATE["disabled_train_cache"] = True
        print("[guard514] MitsubaDataManager.cache_images disabled: "
              "no training/capture images read", flush=True)
        return []

    InputDataset.get_data = guarded_get_data
    InputDataset.get_numpy_image = guarded_get_numpy
    InputDataset.cached_imread = classmethod(guarded_cached_imread)
    MitsubaDataManager.cache_images = no_cache_images
    _STATE["installed"] = True
    print(f"[guard514] installed mode={mode} env={env} allowed={len(_STATE['allowed'])} "
          f"train_cache_disabled=True", flush=True)
    return _STATE


def summary():
    return {
        "mode": _STATE.get("mode"), "env": _STATE.get("env"),
        "n_allowed_paths": len(_STATE.get("allowed", {})),
        "train_cache_disabled": bool(_STATE.get("disabled_train_cache")),
        "reads": dict(sorted(_STATE.get("reads", {}).items())),
        "blocked": list(_STATE.get("blocked", [])),
        "installed": bool(_STATE.get("installed")),
    }
