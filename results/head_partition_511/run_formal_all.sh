#!/bin/bash
set -e
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8
PY="D:/anaconda/envs/nerfemitter/python.exe"
R="/d/projPaperNew/results/head_partition_511"
echo "[master] start $(date -u +%FT%TZ)"

# 1. formal new mixed modes (row cache enabled)
for h in gs nerf; do
  echo "[master] formal mixed $h $(date -u +%FT%TZ)"
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h \
    --tags JB256,JR256,JBC256,JRC256 --resume \
    --outdir "$R/eval" --masks-dir "$R/masks" --logdir "$R/logs"
done
# 2. pure GS JClear separate processes
for h in gs nerf; do
  echo "[master] formal JClear $h $(date -u +%FT%TZ)"
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h \
    --tags JClear256 --no-fp --resume \
    --outdir "$R/eval" --masks-dir "$R/masks" --logdir "$R/logs"
done
echo "[master] formal done $(date -u +%FT%TZ)"

# 3. official scores
"$PY" /d/projPaperNew/Head_5_11/score511.py --eval-dir "$R/eval" --out "$R/scores511.json"
echo "[master] scores done $(date -u +%FT%TZ)"

# 4. uncached validation (4 frames seed1 both hosts, 256 spp)
for h in gs nerf; do
  echo "[master] validation uncached $h $(date -u +%FT%TZ)"
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h \
    --tags JB256,JR256,JBC256,JRC256 --frames 0004,0104,0128,0166 --seeds 1 \
    --nocache --resume --no-fp \
    --outdir "$R/validation_uncached" --masks-dir "$R/validation_uncached/masks" \
    --logdir "$R/logs"
done
"$PY" /d/projPaperNew/experiments/head_validate511.py
echo "[master] validation done $(date -u +%FT%TZ)"

# 5. clean timing A/J/JClear/N four frames seed1 both hosts
for h in gs nerf; do
  echo "[master] timing clean $h $(date -u +%FT%TZ)"
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h \
    --tags A256,J256,JClear256,N256 --frames 0004,0104,0128,0166 --seeds 1 \
    --clean --no-fp --skip-npz --resume \
    --outdir "$R/timing_clean" --masks-dir "$R/timing_clean/masks" --logdir "$R/logs"
done
echo "[master] timing done $(date -u +%FT%TZ)"

# 6. native closure probes
"$PY" /d/projPaperNew/experiments/head_verify511.py --host gs --outdir "$R" > "$R/probe_gs.log" 2>&1
echo "[master] probe gs done $(date -u +%FT%TZ)"
"$PY" /d/projPaperNew/experiments/head_verify511.py --host nerf --skip-reject --outdir "$R" > "$R/probe_nerf.log" 2>&1
echo "[master] probe nerf done $(date -u +%FT%TZ)"

# 7. JClear changed-light split and categories
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_jclear_split511.py --stage J --host $h
  "$PY" /d/projPaperNew/experiments/head_jclear_split511.py --stage JClear --host $h
done
"$PY" /d/projPaperNew/experiments/head_jclear_categories511.py
echo "[master] jclear split/categories done $(date -u +%FT%TZ)"

# 8. analysis, report, manifest
"$PY" /d/projPaperNew/experiments/head_analyze511.py > "$R/analyze.log" 2>&1
"$PY" /d/projPaperNew/experiments/head_report511.py > "$R/report.log" 2>&1
"$PY" /d/projPaperNew/experiments/head_manifest511_finalize.py
echo "[master] ALL DONE $(date -u +%FT%TZ)"
