#!/bin/bash
set -e
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8
PY="D:/anaconda/envs/nerfemitter/python.exe"
R="/d/projPaperNew/results/head_partition_511"

echo "[rest] timing clean gs $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_render511.py --host gs \
  --tags A256,J256,JClear256,N256 --frames 0004,0104,0128,0166 --seeds 1 \
  --clean --no-fp --skip-npz --resume \
  --outdir "$R/timing_clean" --masks-dir "$R/timing_clean/masks" --logdir "$R/logs"
echo "[rest] timing clean nerf $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_render511.py --host nerf \
  --tags A256,J256,JClear256,N256 --frames 0004,0104,0128,0166 --seeds 1 \
  --clean --no-fp --skip-npz --resume \
  --outdir "$R/timing_clean" --masks-dir "$R/timing_clean/masks" --logdir "$R/logs"
echo "[rest] timing done $(date -u +%FT%TZ)"

"$PY" /d/projPaperNew/experiments/head_verify511.py --host gs --outdir "$R" > "$R/probe_gs.log" 2>&1
echo "[rest] probe gs done $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_verify511.py --host nerf --skip-reject --outdir "$R" > "$R/probe_nerf.log" 2>&1
echo "[rest] probe nerf done $(date -u +%FT%TZ)"

for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_jclear_split511.py --stage J --host $h
  "$PY" /d/projPaperNew/experiments/head_jclear_split511.py --stage JClear --host $h
done
"$PY" /d/projPaperNew/experiments/head_jclear_categories511.py
echo "[rest] jclear split/categories done $(date -u +%FT%TZ)"

"$PY" /d/projPaperNew/experiments/head_analyze511.py > "$R/analyze.log" 2>&1
echo "[rest] analyze done $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_report511.py > "$R/report.log" 2>&1
echo "[rest] report done $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_manifest511_finalize.py
echo "[rest] ALL DONE $(date -u +%FT%TZ)"
