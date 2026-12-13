#!/bin/bash
# §4.71 formal novel-view acceptance: §4.69 light on the locked u320 object.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
unset MI_DEFAULT_VARIANT 2>/dev/null
PY=/d/anaconda/envs/nerfemitter/python.exe
RUN=outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1
CFG=$RUN/eval_config_row69_71.yml
OUT=/d/projPaperNew/results/head_row_69/novel256_71
L=/d/projPaperNew/tools
mkdir -p "$OUT"
echo "=== novel render row69 $(date)"
$PY /d/projPaperNew/tools/head_gs_bounded_eval.py render eval --load-config "$CFG" \
  --output-path "$OUT" --spp 256 --spp-per-batch 64 --primal_spp_mult 1 \
  --output-format images --image-format exr --denoise True --hide_emitters False \
  > "$L/head_novel71_render.log" 2>&1
echo "  render exit=$?"
echo "=== novel score $(date)"
$PY /d/projPaperNew/experiments/exr_novel_metric.py --config "$CFG" \
  --exr-dir "$OUT" --out "$OUT/official.json" \
  > "$L/head_novel71_score.log" 2>&1
echo "  score exit=$?"
echo NOVEL71_DONE
