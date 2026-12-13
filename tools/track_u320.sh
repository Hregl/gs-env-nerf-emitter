#!/usr/bin/env bash
# Progress tracker for the Teapot GS u320 run.
# Every 10 minutes append a status line to tools/gs_u320_progress.log:
# timestamp, current update, phase, recent step time, elapsed, estimate.
# Exits when the training log prints "Training Finished" or the driver shows
# GS_U320_DONE; exits non-zero on a traceback.
LOG=/d/projPaperNew/tools/gs_u320_train.log
OUT=/d/projPaperNew/tools/gs_u320_progress.log
DRV=/d/projPaperNew/tools/gs_u320_driver.log
START=$(date +%s)

est_remaining() {
  python -I - "$LOG" <<'PY'
import re, sys, statistics
from datetime import datetime
t = open(sys.argv[1], encoding='utf-8', errors='ignore').read()
s = [(int(m.group(2)), m.group(1)) for m in re.finditer(r'\[(\d\d:\d\d:\d\d)\] SDF step (\d+):', t)]
if len(s) < 2:
    print("0 0 0"); raise SystemExit
def sec(x): return datetime.strptime(x, '%H:%M:%S')
d = [(s[i][0], (sec(s[i][1]) - sec(s[i-1][1])).total_seconds()) for i in range(1, len(s))]
i, _ = s[-1]
recent = [x for k, x in d if k > i - 10 and x > 0]
per = statistics.median(recent) if recent else 0.0
# phase-aware estimate: 128^3 until u255, 256^3 afterwards (historical 468 s)
if i < 255:
    rem = (255 - i) * per + 64 * 468.0
else:
    rem = (319 - i) * per
print(f"{i} {per:.0f} {rem/3600:.2f}")
PY
}

while true; do
  if grep -q "Training Finished" "$LOG" 2>/dev/null; then
    echo "$(date +%H:%M:%S) DONE $(grep -o 'SDF step [0-9]*' "$LOG" | tail -1)" >> "$OUT"
    exit 0
  fi
  if grep -q "GS_U320_DONE" "$DRV" 2>/dev/null; then
    echo "$(date +%H:%M:%S) DRIVER_DONE" >> "$OUT"
    exit 0
  fi
  if tail -c 20000 "$LOG" 2>/dev/null | grep -q "Traceback (most recent call last)"; then
    echo "$(date +%H:%M:%S) TRACEBACK" >> "$OUT"
    exit 1
  fi
  read -r step per rem <<<"$(est_remaining)"
  el=$(( ($(date +%s) - START) / 60 ))
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '\r')
  echo "$(date +%H:%M:%S) u=$step phase=$([ "$step" -lt 128 ] && echo 64 || { [ "$step" -lt 256 ] && echo 128 || echo 256; }) recent=${per}s/upd elapsed=${el}m eta=${rem}h gpu=[$gpu]" >> "$OUT"
  sleep 600
done
