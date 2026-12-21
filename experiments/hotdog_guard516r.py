"""§5.16R restricted read-only data whitelist for Hotdog evaluation processes.

Adapted from experiments/head_guard514.py.  Original Head files are untouched.
Only the exact Hotdog sources are shaped to this scene:
  novel   : data/instant-ngp/hotdog-diffuse_in_bedroom_v2_rotated fixed TEST frames
  relight : data/instant-ngp/relight_evaluate/hotdog-diffuse_in_<env> fixed REL frames
  train   : the 180 locked training frames of the main Hotdog dataset only
All other InputDataset image/mask reads are blocked.  For evaluation modes the
eager training-image cache is disabled and recorded; train mode permits the
normal cache of the 180 allowed training images.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party" / "nerf-emitter-main"
DATA_ROOT = REPO / "data" / "instant-ngp" / "hotdog-diffuse_in_bedroom_v2_rotated"
REL_ROOT = REPO / "data" / "instant-ngp" / "relight_evaluate"
TEST = ["%04d" % v for v in range(9, 190, 10)] + ["0198"]
REL = [f"{i:04d}" for i in range(20)]
TEST_SET = set(TEST)
TRAIN = sorted(set("%04d" % i for i in range(200)) - TEST_SET)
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
        base = REL_ROOT / f"hotdog-diffuse_in_{env}"
        for stem in REL:
            allowed[_canon(base / "images" / f"{stem}.exr")] = ("image", f"{env}/{stem}")
            allowed[_canon(base / "masks" / f"{stem}.png")] = ("mask", f"{env}/{stem}")
    elif mode == "train":
        if env is not None:
            raise ValueError("train guard takes no env")
        for stem in TRAIN:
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
        raise RuntimeError(f"§5.16R restricted whitelist blocked {via} read: {path}")
    kind, tag = rec
    key = f"{kind}:{tag}"
    _STATE["reads"][key] = _STATE["reads"].get(key, 0) + 1
    return rec


def install(mode, env=None):
    if _STATE["installed"]:
        if _STATE["mode"] != mode or _STATE["env"] != env:
            raise RuntimeError("guard516r already installed for another mode")
        return _STATE
    from nerfstudio.data.datasets.base_dataset import InputDataset
    from nerfstudio.data.datamanagers.mitsuba_datamanager import MitsubaDataManager
    if getattr(InputDataset, "_sealed_guard_513", False):
        raise RuntimeError("§5.13 sealed guard already active in eval process")
    if getattr(InputDataset, "_guard_516r", False):
        raise RuntimeError("guard516r already patched in another module")
    _STATE["allowed"] = _paths_for(mode, env)
    _STATE["mode"] = mode
    _STATE["env"] = env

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

    def guarded_cache_images(self, cache_images_option):
        if _STATE.get("mode") == "train":
            # Training cache is allowed only through guarded InputDataset reads
            # of the 180 train frames.
            return orig_cache_images(self, cache_images_option)
        _STATE["disabled_train_cache"] = True
        print("[guard516r] MitsubaDataManager.cache_images disabled: hotdog eval",
              flush=True)
        return []

    InputDataset.get_data = guarded_get_data
    InputDataset.get_numpy_image = guarded_get_numpy
    InputDataset.cached_imread = classmethod(guarded_cached_imread)
    InputDataset._guard_516r = True
    MitsubaDataManager.cache_images = guarded_cache_images
    _STATE["installed"] = True
    print(f"[guard516r] installed mode={mode} env={env} allowed={len(_STATE['allowed'])} "
          f"train_cache_disabled={mode != 'train'}", flush=True)
    return _STATE


def summary():
    return {
        "mode": _STATE.get("mode"), "env": _STATE.get("env"),
        "n_allowed_paths": len(_STATE.get("allowed", [])),
        "train_cache_disabled": bool(_STATE.get("disabled_train_cache")),
        "reads": dict(sorted(_STATE.get("reads", {}).items())),
        "blocked": list(_STATE.get("blocked", [])),
        "installed": bool(_STATE.get("installed")),
    }
