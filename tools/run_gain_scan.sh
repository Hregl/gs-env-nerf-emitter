#!/bin/bash
# §2.69: fixed-object gain scan on the two u48 checkpoints.
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew;D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python"
export OPENCV_IO_ENABLE_OPENEXR=1 GS_MAX_DEPTH=16
export PAIR_GRAD_DIAG=1 PAIR_GRAD_DIAG_STEPS=0,1 PAIR_SEED_OFFSET=0
PY=/d/anaconda/envs/nerfemitter/python.exe
CFG=/d/projPaperNew/configs
for ck in A light; do
  if [ "$ck" = "A" ]; then cfg=$CFG/config_lamp_varA.yml; else cfg=$CFG/config_lamp_light.yml; fi
  for g in 0.037 0.2 0.4 0.66 1.0; do
    tag=$(echo $g | tr '.' 'p')
    echo "=== $ck gain $g $(date)"
    GS_ENV_CHECKPOINT=/d/projPaperNew/results/head_env_gain${g}.pt \
    PAIR_GRAD_DIAG_DIR=/d/projPaperNew/results/gain_scan/${ck}_g${tag} \
    $PY nerfstudio/scripts/train.py sdf-nerfacto --load-config $cfg \
      > /d/projPaperNew/tools/gain_scan_${ck}_g${tag}.log 2>&1
    echo "  exit=$?"
  done
done
echo GAIN_SCAN_DONE
