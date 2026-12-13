#!/bin/bash
# Progress monitor for the Head GS full-budget run (§4.49).
# Appends a compact status line every 60 s; exits on completion or error.
LOG=/d/projPaperNew/tools/head_gs_bounded_train.log
MON=/d/projPaperNew/tools/head_gs_bounded_monitor.log
MODELS=/d/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models
echo "$(date +%H:%M:%S) | monitor start | log=$LOG" >> "$MON"
while true; do
  ts=$(date +%H:%M:%S)
  last=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "SDF step|Step \(% Done\)|Train Iter" | tail -1 | sed -e 's/\x1b\[[0-9;]*m//g' | cut -c1-140)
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
