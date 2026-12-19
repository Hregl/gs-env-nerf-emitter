"""§5.13 five-arm expanded config diff audit (text-level, no GPU imports)."""
from __future__ import annotations
import difflib, hashlib, json, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
OUT_ROOT = REPO / "outputs/synthetic/head_paired_513"
RES = ROOT / "results/head_paired_513"
ARMS = ["N", "SF", "SU", "J", "A"]
EXPECTED_CHANGED_PREFIXES = (
    "experiment_name:",
    "  gs_env_checkpoint:",
    "  no_update_nerf:",
)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    cfgs = {}
    for arm in ARMS:
        p = OUT_ROOT / arm / "sdf-nerfacto/v1/config.yml"
        if p.exists():
            cfgs[arm] = p.read_text(encoding="utf8")
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "present_arms": sorted(cfgs),
           "configs": {}, "pairwise_text_diffs": {}, "only_expected_differences": None}
    for arm, txt in cfgs.items():
        p = OUT_ROOT / arm / "sdf-nerfacto/v1/config.yml"
        rec["configs"][arm] = {"path": str(p), "sha256": sha(p), "lines": len(txt.splitlines())}
    if "N" in cfgs:
        base = cfgs["N"].splitlines()
        allok = True
        for arm in ARMS:
            if arm not in cfgs or arm == "N":
                continue
            cur = cfgs[arm].splitlines()
            diff = list(difflib.unified_diff(base, cur, fromfile="N", tofile=arm, lineterm=""))
            # `gs_env_checkpoint` serialises a pathlib.WindowsPath as a
            # multi-line YAML sequence (`  - D:\`, `  - projPaperNew`, ...).
            # Treat those continuation lines as part of that one allowed key.
            changed = []
            unexpected = []
            in_gs_env_block = False
            for ln in diff:
                if ln.startswith(("+++", "---", "@@")):
                    continue
                if ln.startswith(("+", "-")):
                    changed.append(ln)
                    body = ln[1:]
                    if body.startswith("  gs_env_checkpoint:"):
                        in_gs_env_block = True
                        continue
                    if in_gs_env_block and body.startswith("  - "):
                        continue
                    in_gs_env_block = False
                    if not body.startswith(EXPECTED_CHANGED_PREFIXES):
                        unexpected.append(ln)
            rec["pairwise_text_diffs"][f"N_vs_{arm}"] = {
                "n_diff_lines": len(changed), "diff_lines": changed,
                "unexpected_diff_lines": unexpected,
            }
            if unexpected:
                allok = False
        rec["only_expected_differences"] = bool(allok and len(cfgs) == len(ARMS))
    out = RES / "config_diffs513.json"
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print("wrote", out, "arms", rec["present_arms"], "only_expected",
          rec["only_expected_differences"])
    for k, v in rec["pairwise_text_diffs"].items():
        print(k, v["n_diff_lines"], "unexpected", len(v["unexpected_diff_lines"]))


if __name__ == "__main__":
    main()
