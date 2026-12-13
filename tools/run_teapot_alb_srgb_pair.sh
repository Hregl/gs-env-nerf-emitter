#!/bin/bash
# §4.52: run the control (A) then the albedo-sRGB arm (B), same fork point.
set -u
bash /d/projPaperNew/tools/run_teapot_alb_srgb_train.sh a
echo "A finished $(date)"
bash /d/projPaperNew/tools/run_teapot_alb_srgb_train.sh b
echo "B finished $(date)"
echo PAIR_DONE
