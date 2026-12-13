#!/bin/bash
# §4.52: resumable launcher for the Teapot albedo-loss forks.
#   run_teapot_alb_srgb_train.sh a|b|probe
# a = original loss; b = base-colour sRGB loss from u255; probe = b, 6 steps.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
ARM=${1:?usage: run_teapot_alb_srgb_train.sh a|b|probe}
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
# same GS query operator as the Teapot endpoint training
export GS_MAX_DEPTH=2 GS_QUERY_CHUNK=8192 GS_CANDIDATE_K=64
if [ "$ARM" = b ] || [ "$ARM" = probe ]; then
  export ALB_SRGB=1 ALB_SRGB_START=255
  export ALB_SRGB_KEYS=principled-bsdf.base_color.volume.data
fi
CFG=configs/teapot_alb_srgb_${ARM}_u320.yml
if [ "$ARM" = probe ]; then CFG=configs/teapot_alb_srgb_probe.yml; fi
PY=/d/anaconda/envs/nerfemitter/python.exe
$PY nerfstudio/scripts/train.py sdf-nerfacto --load-config "$CFG" \
  > "/d/projPaperNew/tools/teapot_alb_srgb_${ARM}_train.log" 2>&1
echo TRAIN_EXIT_${ARM}=$?
