# §5.9 rerun commands (local workspace)

所有命令在 `D:/projPaperNew/third_party/nerf-emitter-main` 下用
`D:/anaconda/envs/nerfemitter/python.exe` 执行，并显式设置（避免继承 F:/Mitsuba3）：

```bash
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda
```

## 0. Package tests / audit
```bash
(cd D:/projPaperNew/Head_5_9/Head_5_9 && python test59.py)
(cd D:/projPaperNew/Head_5_9/Head_5_9 && python audit59.py --repo D:/projPaperNew --check audit59.json --out local59.json)
```
Logs: `logs/test59.log`, `logs/audit59.log`.

## 1. Replay transport and probes (§1.1/§1.2)
```bash
for h in gs nerf; do
  python experiments/head_transport59.py --host $h --frames 0004,0066,0104,0166
  python experiments/head_probes59.py --host $h --frames 0004,0066,0104,0166
done
```
Outputs: `transport59_{gs,nerf}.json`, `native/witness59_*.npz`, `probes59_{gs,nerf}.json`.

## 2. Kernel build (§3.4)
Rebuild the extension after editing `gs_env/csrc/shell_query_kernel.cu` and
`gs_env/shell_cuda.py` (MSVC x64 env; existing kernel functions untouched,
`shell_forward_dir` added):
```bat
.git\vs59build.bat   :: calls vcvars64 and builds the pyd; build_kernel59.log BUILD_EXIT=0
```

## 3. Direction-model kernel checks
```bash
for h in gs nerf; do
  python experiments/head_dir_kernel_checks59.py --host $h --render-check
done
```
Outputs: `checks/kernel_checks59_{gs,nerf}.json`.

## 4. Calibration (§3.2)
```bash
python experiments/head_calib59.py --host gs --stage calib --seed 5901
python experiments/head_calib59.py --host gs --stage calib --seed 5902
for h in gs nerf; do
  python experiments/head_calib59.py --host $h --stage check --seed 5901
done
# convergence diagnostic used in report (not a gate):
python experiments/head_calib59.py --host gs --stage calib --seed 5911 --nband 256
python experiments/head_calib59.py --host gs --stage calib --seed 5912 --nband 256
```
Outputs: `calib/calib59_*.npz/.json`.

## 5. Response blocks from training images (§3.3)
```bash
python experiments/head_build59.py --val-frames 0002,0052,0102,0152
```
Outputs: `blocks59.npz`, `fit/build59_*.json`, `fit/build59_meta.json`.

## 6. Fit and coefficient lock (§3.3/§4)
```bash
python Head_5_9/Head_5_9/train59.py --blocks D:/projPaperNew/results/head_direction_59/blocks59.npz --outdir D:/projPaperNew/results/head_direction_59/fit
python experiments/head_fit59_lock.py
```
Outputs: `fit/fit59.json`, `fit/coeff59.npz`, `lights/{D,S,J}.npz`,
`lights.lock.json`, `calib59.json`. Coefficient hashes locked before any Z/L formal score.

## 7. Z/L partition checks
```bash
for h in gs nerf; do
  python experiments/head_zlcheck59.py --host $h
done
```
Outputs: `zlcheck59_{gs,nerf}.json`.

## 8. Smoke tests (64 spp, outside formal eval)
```bash
for h in gs nerf; do for t in D256 S256 J256; do
  python experiments/head_render59.py --host $h --tag $t --mode raw --spp 64 --frames 0004 --seeds 1 --outdir results/head_direction_59/smoke
done; done
```

## 9. Baseline reuse verification
```bash
for h in gs nerf; do for t in A256 O256; do
  python experiments/head_render59.py --host $h --tag $t --frames 0004,0066,0104,0166 --seeds 1,1001 --outdir results/head_direction_59/reuse_check --resume
done; done
python experiments/head_reuse59.py
```
Outputs: `reuse_check/`, `reuse59.json`; verified old A256/O256/N256 copied to `eval/`.

## 10. Formal campaign (320 new records)
```bash
for t in D256 S256 J256 Z256 L256; do for h in gs nerf; do
  python experiments/head_render59.py --host $h --tag $t --outdir results/head_direction_59/eval --resume
done; done
```
Outputs: `eval/{gs,nerf}_{Z256,L256,D256,S256,J256}.json/_lin.npz` plus reused old A/O/N.

## 11. Score, analysis, figures
```bash
python Head_5_9/Head_5_9/score59.py --eval-dir D:/projPaperNew/results/head_direction_59/eval --out D:/projPaperNew/results/head_direction_59/scores59.json
python Head_5_9/Head_5_9/score59.py --eval-dir D:/projPaperNew/results/head_direction_59/eval --out D:/projPaperNew/results/head_direction_59/scores59_split.json --only-split
python experiments/head_analyze59.py
python experiments/head_figures59.py
```
