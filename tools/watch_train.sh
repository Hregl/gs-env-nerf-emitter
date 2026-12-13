#!/usr/bin/env bash
# Five-minute health watch for a training arm.
# Usage: watch_train.sh <train_log> <state_file> <experiment_name>
# Emits: completion, error signature, stall (20 min), process loss, sustained
# GPU idleness, and a 30-minute heartbeat.
LOG=$1
STATE=$2
EXP=$3
LAST=0
[ -f "$STATE" ] && LAST=$(cat "$STATE")
PREV_SIZE=0
PREV_STEP=-1
STALL=0
GPU_IDLE=0
N=0
while true; do
  N=$((N + 1))
  now=$(date +%H:%M:%S)
  if [ ! -f "$LOG" ]; then
    echo "$now LOG_MISSING $LOG"
    exit 1
  fi
  size=$(stat -c %s "$LOG")
  if [ "$size" -lt "$LAST" ]; then LAST=0; fi
  new=$(tail -c +$((LAST + 1)) "$LOG" | tr -d '\r')
  if echo "$new" | grep -qiE "Training Finished"; then
    echo "$now TRAINING_FINISHED exp=$EXP log_bytes=$size"
    echo "$size" > "$STATE"
    exit 0
  fi
  err=$(echo "$new" | grep -iE "Traceback \(most recent call last\)|CUDA out of memory|RuntimeError:|Segmentation fault|terminate called|CUDA error" | head -3)
  if [ -n "$err" ]; then
    echo "$now ERROR_DETECTED exp=$EXP: $err"
    echo "$size" > "$STATE"
    exit 1
  fi
  step=$(echo "$new" | grep -oE "SDF step [0-9]+" | tail -1 | grep -oE "[0-9]+$")
  [ -z "$step" ] && step=$PREV_STEP
  growth=$((size - PREV_SIZE))
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '\r')
  util=$(echo "$gpu" | cut -d, -f1 | tr -d ' ')
  procs=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object {\$_.Name -eq 'python.exe' -and \$_.CommandLine -like '*$EXP*'}).Count" 2>/dev/null | tr -d '\r' | tail -1)
  if [ "$step" = "$PREV_STEP" ] && [ "$growth" -lt 200 ]; then
    STALL=$((STALL + 1))
  else
    STALL=0
  fi
  if [ "$util" = "0" ]; then
    GPU_IDLE=$((GPU_IDLE + 1))
  else
    GPU_IDLE=0
  fi
  if [ "$STALL" -ge 4 ]; then
    echo "$now STALLED exp=$EXP: no new output for $((STALL * 5)) min, last update $step, procs=${procs:-?}"
    echo "$size" > "$STATE"
    exit 2
  fi
  if [ "${procs:-1}" = "0" ] && [ "$STALL" -ge 1 ]; then
    echo "$now PROCESS_GONE exp=$EXP: python absent and log quiet, last update $step"
    echo "$size" > "$STATE"
    exit 3
  fi
  if [ "$GPU_IDLE" -ge 3 ]; then
    echo "$now GPU_IDLE exp=$EXP: utilization 0 for $((GPU_IDLE * 5)) min at update $step"
    GPU_IDLE=0
  fi
  if [ $((N % 6)) -eq 0 ]; then
    echo "$now HEARTBEAT exp=$EXP update=$step growth=+$growth gpu=[$gpu] procs=${procs:-?}"
  fi
  echo "$size" > "$STATE"
  LAST=$size
  PREV_SIZE=$size
  PREV_STEP=${step:-$PREV_STEP}
  sleep 300
done
