#!/bin/bash
# Teapot GS arm, paired with the NeRF baseline: same scene, budget, opt config
# and evaluation flags; only the emitter changes to the GS environment.
#   arg 1: arm = frozen | gain
# frozen: the GS environment is fixed (the GT-envmap-style comparison)
# gain:   the same GS environment plus a global per-channel log-gain trained
#         jointly with the SDF/material (the paper's "ours"-style light opt)
set -u
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew"
export OPENCV_IO_ENABLE_OPENEXR=1
# The 512^2 synthetic renders issue ~590k-ray query calls.  With the default
# chunk=128 that is ~4600 chunks per call (~2 min/call); the indexed query
# path is chunk-invariant, so a large chunk is used here.  The value is kept
# moderate because the backward graph plus the 512^2 render exhausted 16 GB
# at the SDF upsample with chunk 8192.  The environment is a single Gaussian
# shell layer, so depth 3 is sufficient (the deeper hits carry <5% of beta).
export GS_QUERY_CHUNK=2048
export GS_MAX_DEPTH=3
export GS_CANDIDATE_K=128
export GS_OP_BACKWARD_CHUNK=8192
export GS_OP_FORWARD_CHUNK=65536
export TMP=D:/_tmp/tmp_drjit TEMP=D:/_tmp/tmp_drjit
PY=/d/anaconda/envs/nerfemitter/python.exe
arm=${1:-frozen}
object=teapot-unirough-0.2
emitter=bedroom_v2
optconfig=principled-12-relativemaxl1-hqq-unirough
timestamp=v1
exp=${object}_${emitter}_gs_${arm}
out=outputs/synthetic/${exp}/sdf-nerfacto/${timestamp}
res=results/synthetic/${exp}/sdf-nerfacto/${timestamp}
GSENV=/d/projPaperNew/results/teapot_env_gs3.pt
unset GS_TRAIN_LIGHT GS_LIGHT_LR GS_LIGHT_OUT
if [ "$arm" = "gain" ]; then
  export GS_TRAIN_LIGHT=1 GS_LIGHT_LR=0.02
  export GS_LIGHT_OUT=/d/projPaperNew/results/teapot_gs_light_gain.pt
fi
echo "=== train $arm $(date)"
$PY nerfstudio/scripts/train.py sdf-nerfacto \
  --experiment-name ${exp} \
  --output-dir outputs/synthetic \
  --timestamp ${timestamp} \
  --machine.num-devices 1 \
  --pipeline.mi-opt-config-name ${optconfig} \
  --pipeline.load-voxel-path scenes/init_voxels/${object}/ \
  --pipeline.gs-env-checkpoint ${GSENV} \
  --pipeline.no-update-nerf True \
  --save-only-latest-checkpoint False \
  instant-ngp-data --data data/instant-ngp/${object}_in_${emitter}_rotated --load-mask False \
  > /d/projPaperNew/tools/teapot_gs_${arm}_train.log 2>&1
echo "  train exit=$?"
echo "=== mesh $arm $(date)"
$PY nerfstudio/scripts/exporter.py mi-marching-cubes \
  --load-config $out/config.yml \
  --output-dir $res \
  > /d/projPaperNew/tools/teapot_gs_${arm}_mesh.log 2>&1
echo "  mesh exit=$?"
echo "=== novel view $arm $(date)"
$PY nerfstudio/scripts/render.py eval \
  --load-config $out/config.yml \
  --output-path $res/novel_view \
  --spp 256 --spp-per-batch 64 --primal_spp_mult 1 \
  --machine.num-devices 1 --output-format images --image-format exr --denoise True \
  > /d/projPaperNew/tools/teapot_gs_${arm}_novel.log 2>&1
echo "  novel exit=$?"
echo "=== novel metric $arm $(date)"
$PY nerfstudio/scripts/eval.py   --load-config $out/config.yml   --output-path $res/novel_metric.json   --eval-mode all --load-mask True --eval-use-mask True   > /d/projPaperNew/tools/teapot_gs_${arm}_novel_metric.log 2>&1
echo "  novel metric exit=$?"
for env in lythwood ballroom cathedral_prerotate; do
  echo "=== relight $arm $env $(date)"
  $PY nerfstudio/scripts/eval.py \
    --load-config $out/config.yml \
    --render-output-path $res/${env} \
    --output-path $res/${env}/metric.json \
    --emitter-xml-path scenes/emitters/${env}/scene.xml \
    --test-data data/instant-ngp/relight_evaluate/${object}_in_${env}/ \
    --mock_zero_rotation True --pre-mult-mask False --eval-mode all \
    --load-mask True --eval-use-mask True \
    > /d/projPaperNew/tools/teapot_gs_${arm}_relight_${env}.log 2>&1
  echo "  relight exit=$?"
done
echo TEAPOT_GS_${arm^^}_DONE
