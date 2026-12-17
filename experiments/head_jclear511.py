"""JClear isolated CUDA build helper and numerical validation utilities (§5.11).

Does not modify the deployed kernel or default extension.  Builds the
clear511 single-condition variant into a local cache directory and records
source/binary hashes, compile flags and fallback path.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/Head_5_11", ROOT + "/experiments"):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_toolchain():
    """Make the local MSVC + Windows SDK toolchain visible to ninja/link.

    The torch extension helper resolves cl.exe from PATH but on this host
    link.exe was shadowed by an MSYS /usr/bin/link.exe and msvcprt.lib was
    not on LIB.  Loading distutils._msvccompiler first also avoids the Python
    3.8 setuptools-75 lazy distutils shim lacking _msvccompiler.
    """
    if os.name != "nt":
        return {}
    import distutils._msvccompiler  # noqa: F401
    out = {}
    # candidate MSVC tool directories
    cands = []
    env_vc = os.environ.get("VCToolsInstallDir")
    if env_vc:
        cands.append(env_vc)
    cands += [
        r"F:\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\14.29.30133",
        r"C:\Program Files\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\14.29.30133",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\14.29.30133",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.29.30133",
    ]
    vc_dir = None
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "bin", "Hostx64", "x64")):
            vc_dir = c
            break
    if vc_dir is None:
        raise RuntimeError("MSVC toolchain (Hostx64/x64 cl.exe) not found")
    bindir = os.path.join(vc_dir, "bin", "Hostx64", "x64")
    libdir = os.path.join(vc_dir, "lib", "x64")
    # Windows SDK candidates
    kits = []
    sk = os.environ.get("WindowsSdkDir")
    if sk:
        kits.append(os.path.join(sk, "Lib"))
    kits += [r"C:\Program Files (x86)\Windows Kits\10\Lib",
             r"C:\Program Files\Windows Kits\10\Lib"]
    sdk_lib = None
    for k in kits:
        if os.path.isdir(k):
            for ver in sorted(os.listdir(k), reverse=True):
                if os.path.isdir(os.path.join(k, ver, "ucrt", "x64")):
                    sdk_lib = os.path.join(k, ver)
                    break
            if sdk_lib:
                break
    if sdk_lib is None:
        raise RuntimeError("Windows SDK ucrt x64 libs not found")
    path = os.environ.get("PATH", "")
    if bindir not in path.split(os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + path
    libs = [libdir, os.path.join(sdk_lib, "ucrt", "x64"),
            os.path.join(sdk_lib, "um", "x64")]
    cur_lib = os.environ.get("LIB", "")
    os.environ["LIB"] = os.pathsep.join(libs + ([cur_lib] if cur_lib else []))
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")
    os.environ["VCToolsInstallDir"] = vc_dir + ("\\" if not vc_dir.endswith("\\") else "")
    scripts = str(Path(sys.prefix) / "Scripts")
    if scripts not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + scripts
    out.update({"vc_dir": vc_dir, "msvc_bin": bindir, "msvc_lib": libdir,
                "sdk_lib": sdk_lib, "lib_env": os.environ["LIB"],
                "distutils_use_sdk": os.environ.get("DISTUTILS_USE_SDK"),
                "scripts_in_path": True})
    return out


def build_jclear(repo=ROOT, cache_dir=None, timing=False):
    """Build (or reuse cached) isolated JClear module. Returns (module, meta)."""
    ensure_toolchain()
    import clear511
    if cache_dir is None:
        cache_dir = os.path.join(ROOT, "results", "head_partition_511", "jclear_build")
    txt = clear511.kernel_text(repo)
    name = "shell_clear511_" + hashlib.sha256(txt.encode()).hexdigest()[:12]
    bpath = Path(cache_dir).resolve() / name
    pyd = bpath / (name + ".pyd")
    existed = pyd.exists()
    t0 = time.perf_counter()
    mod = clear511.build(repo, cache_dir)
    build_s = time.perf_counter() - t0
    src_sha = hashlib.sha256(txt.encode()).hexdigest()
    meta = {
        "name": name,
        "original_source_normalized_sha256": clear511.SOURCE_SHA,
        "generated_source_sha256": src_sha,
        "generated_source_bytes": len(txt.encode("utf-8")),
        "cache_dir": str(bpath),
        "pyd_path": str(pyd),
        "pyd_sha256": sha256_file(str(pyd)) if pyd.exists() else None,
        "pyd_was_cached": bool(existed),
        "build_call_s": float(build_s),
        "python_module_file": getattr(mod, "__file__", None),
        "compile_flags": ["-O3"] + ([os.environ["GS_SHELL_CFLAGS"]]
                                    if os.environ.get("GS_SHELL_CFLAGS") else []),
        "gs_shell_cflags": os.environ.get("GS_SHELL_CFLAGS"),
        "cuda_home": os.environ.get("CUDA_HOME"),
        "torch": __import__("torch").__version__,
        "fallback_path": "clear511._fix_fallback: original fallback on kept rays; "
                         "shell-only brute-force top-2 + _compose_dir for keep=false fallback rays",
        "toolchain": ensure_toolchain(),
        "source_diff": "shell_fwd_dir near loop condition gains `keep &&`; "
                       "keep=true path unchanged; no other kernel change",
    }
    return mod, meta
