#!/bin/bash
# §4.52 progress monitor: run_teapot_alb_srgb_monitor.sh a|b
set -u
ARM=${1:?usage: run_teapot_alb_srgb_monitor.sh a|b}
LOG=/d/projPaperNew/tools/teapot_alb_srgb_${ARM}_train.log
MON=/d/projPaperNew/tools/teapot_alb_srgb_${ARM}_monitor.log
MODELS=/d/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/teapot_alb_srgb_${ARM}_u320/sdf-nerfacto/v1/nerfstudio_models
echo "$(date +%H:%M:%S) | monitor start | log=$LOG" >> "$MON"
while true; do
  ts=$(date +%H:%M:%S)
  last=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "SDF step|Step \(% Done\)|Train Iter|albedo-srgb" | tail -1 | sed -e 's/\x1b\[[0-9;]*m//g' | cut -c1-160)
  ck=$(ls -t "$MODELS"/step-*.ckpt 2>/dev/null | head -1 | xargs -r basename)
  free=$(df -h /d | tail -1 | awk '{print $4}')
  echo "$ts | free=$free | ckpt=${ck:-none} | $last" >> "$MON"
  if grep -q "Training Finished" "$LOG" 2>/dev/null; then
    echo "$ts | TRAINING FINISHED" >> "$MON"; break
  fi
  if grep -qE "Traceback|RuntimeError|CUDA out of memory" "$LOG" 2>/dev/null; then
    echo "$ts | ERROR DETECTED" >> "$MON"; break
  fi
  sleep 60
done
