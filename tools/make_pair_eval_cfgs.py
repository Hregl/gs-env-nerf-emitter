"""Generate paired-reconstruction evaluation configs.

The eval configs are copies of the training configs with ``load_dir`` pointed at
the run's checkpoint directory and ``load_step`` set to the step to evaluate.
The configs are written next to the training configs in ``configs/``.

Usage:
    python tools/make_pair_eval_cfgs.py [--config-name config_pair_gs_anneal.yml] ...
"""
import argparse
import re
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

LOAD_DIR_RE = re.compile(
    r"load_dir: !!python/object/apply:pathlib\.WindowsPath\n(?:- [^\n]*\n)+")


def make(train_cfg: Path, experiment: str, timestamp: str, steps) -> None:
    text = train_cfg.read_text(encoding="utf-8")
    load_dir = (
        "load_dir: !!python/object/apply:pathlib.WindowsPath\n"
        f"- outputs\n- synthetic\n- {experiment}\n"
        f"- sdf-nerfacto\n- {timestamp}\n- nerfstudio_models\n"
    )
    text, n = LOAD_DIR_RE.subn(load_dir, text, count=1)
    if n != 1:
        raise SystemExit(f"load_dir block not found in {train_cfg}")
    for step in steps:
        out_text = re.sub(r"^load_step: \d+$", f"load_step: {step}", text,
                          count=1, flags=re.MULTILINE)
        out = CONFIGS / f"{train_cfg.stem}_s{step}.yml"
        out.write_text(out_text, encoding="utf-8")
        print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=None,
                        help="experiment_name to write into load_dir "
                             "(default: read from the config)")
    parser.add_argument("--timestamp", default="pair_anneal")
    parser.add_argument("--steps", default="0,120,239")
    parser.add_argument("--configs", nargs="+", default=[
        "config_pair_gs_anneal.yml", "config_pair_nerf_anneal.yml"])
    args = parser.parse_args()

    steps = [int(s) for s in args.steps.split(",") if s.strip()]
    for name in args.configs:
        cfg = CONFIGS / name
        text = cfg.read_text(encoding="utf-8")
        m = re.search(r"^experiment_name: (\S+)$", text, re.MULTILINE)
        if m is None:
            raise SystemExit(f"experiment_name not found in {cfg}")
        experiment = args.experiment or m.group(1)
        make(cfg, experiment, args.timestamp, steps)


if __name__ == "__main__":
    main()
