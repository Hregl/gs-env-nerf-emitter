# §5.11 rerun commands (local, Windows Git Bash; renderer must run in third_party/nerf-emitter-main)

```bash
cd /d/projPaperNew/third_party/nerf-emitter-main
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11"
export PYTHONUTF8=1 OPENCV_IO_ENABLE_OPENEXR=1 GS_FAST_QUERY=1 GS_FAST_MODE=cuda_shell GS_FAST_BACKWARD=cuda PYTHONIOENCODING=utf-8
PY="D:/anaconda/envs/nerfemitter/python.exe"

# execution package CPU checks and §5.10 audit
cd /d/projPaperNew
"$PY" Head_5_11/test511.py
"$PY" Head_5_11/test_archive511.py .
"$PY" Head_5_11/audit511.py --repo . --reference Head_5_11/reference511.json --out results/head_partition_511/audit511.json

# JClear isolated build/validation/calibration (cwd nerf-emitter-main)
cd /d/projPaperNew/third_party/nerf-emitter-main
"$PY" /d/projPaperNew/experiments/head_jclear_validate511.py --mode validate
"$PY" /d/projPaperNew/experiments/head_jclear_validate511.py --mode calib

# pre-registered lock (must exist before new formal scoring)
"$PY" /d/projPaperNew/experiments/head_plan511.py

# old record replay J/JE/JC/JEC four frames seed1 both hosts + reuse verification/copy
bash /d/projPaperNew/results/head_partition_511/run_replay.sh

# native closure probe (8 internal frames seed1 64spp, both hosts) and rejections
"$PY" /d/projPaperNew/experiments/head_verify511.py --host gs
"$PY" /d/projPaperNew/experiments/head_verify511.py --host nerf --skip-reject

# JClear actual changed-light split object vs camera (separate processes per stage)
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_jclear_split511.py --stage J --host $h
  "$PY" /d/projPaperNew/experiments/head_jclear_split511.py --stage JClear --host $h
done

# formal campaign: 4 new mixed modes both hosts 16 frames x 2 seeds 256 spp (row cache)
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h --tags JB256,JR256,JBC256,JRC256 \
    --outdir /d/projPaperNew/results/head_partition_511/eval \
    --masks-dir /d/projPaperNew/results/head_partition_511/masks --resume
done
# pure GS JClear separate process (no NeRF attach, zero NeRF queries)
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h --tags JClear256 --no-fp --resume \
    --outdir /d/projPaperNew/results/head_partition_511/eval \
    --masks-dir /d/projPaperNew/results/head_partition_511/masks
done

# uncached validation (4 frames seed1 both hosts 256 spp) + verification script
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h --tags JB256,JR256,JBC256,JRC256 \
    --frames 0004,0104,0128,0166 --seeds 1 --nocache --resume --no-fp \
    --outdir /d/projPaperNew/results/head_partition_511/validation_uncached \
    --masks-dir /d/projPaperNew/results/head_partition_511/validation_uncached/masks
done
"$PY" /d/projPaperNew/experiments/head_validate511.py

# clean timing A/J/JClear/N four frames seed1 both hosts (no cache/pathstats/masks)
for h in gs nerf; do
  "$PY" /d/projPaperNew/experiments/head_render511.py --host $h --tags A256,J256,JClear256,N256 \
    --frames 0004,0104,0128,0166 --seeds 1 --clean --no-fp --skip-npz --resume \
    --outdir /d/projPaperNew/results/head_partition_511/timing_clean \
    --masks-dir /d/projPaperNew/results/head_partition_511/timing_clean/masks
done

# official scoring, analysis, decisions, report, manifest
"$PY" /d/projPaperNew/Head_5_11/score511.py --eval-dir /d/projPaperNew/results/head_partition_511/eval \
  --out /d/projPaperNew/results/head_partition_511/scores511.json
"$PY" /d/projPaperNew/experiments/head_analyze511.py
"$PY" /d/projPaperNew/experiments/head_report511.py
"$PY" /d/projPaperNew/experiments/head_manifest511_finalize.py
```

Notes: large raw `.npz`, compiled JClear build, logs and validation/repro renders stay local
(gitignored under `/results/`).  Do not overwrite `plan511.json` or historical results.

## Post-lock verification / analysis fixes (executed after the formal campaign)

The locked plan inputs (scripts listed in `plan511.json`) were not edited.
Regression fixes run through wrappers / non-plan helper scripts:

```bash
cd /d/projPaperNew/third_party/nerf-emitter-main

# validation comparator: restore per-process InputDataset class list before
# the second host setup (same fix used for head_reuse511 before re-lock)
"$PY" -c "import sys; sys.path.insert(0,'D:/projPaperNew/experiments'); import head_validate511 as V, head_light59 as HL; _orig=HL.setup_host
def _setup(host,*a,**kw):
    from nerfstudio.data.datasets.base_dataset import InputDataset
    InputDataset.exclude_batch_keys_from_device=['image','mask']
    return _orig(host,*a,**kw)
HL.setup_host=_setup
V.main()"

# rejection-only rerun (fix pending-reject propagation; writes reject511.json)
"$PY" /d/projPaperNew/experiments/head_reject511.py

# targeted JClear categories (in-bound aimed + outside-bound fallback + ties)
"$PY" /d/projPaperNew/experiments/head_jclear_categories511.py

# native R_other isolation for rule 1 (only affected frames/seeds; selector
# restricted to R_other via runtime patch, formal files unchanged)
bash /d/projPaperNew/results/head_partition_511/run_rother_iso.sh
"$PY" /d/projPaperNew/experiments/head_r_other_compare511.py

# analysis rerun with two in-memory fixes: rule4 L20 lookup path, rule1
# R_other isolation field; then report + manifest
"$PY" /d/projPaperNew/experiments/head_analyze511_fix.py
"$PY" /d/projPaperNew/experiments/head_report511.py
"$PY" /d/projPaperNew/experiments/head_manifest511_finalize.py
```

Note: `head_reject511.py` reruns the gs frame-0004 closure/10-mode + rejection
block (~214 s) into `reject_tmp/` and copies only `reject511.json`; it preserves
the earlier full 8-frame `closure511_gs.json`.  `head_analyze511_fix.py`
executes the locked `head_analyze511.py` source in memory with two replacements
(rule4 `regl20["hosts"][h]["l20"]` lookup and rule1 R_other isolation check);
outputs overwrite `analysis511.json` and `decisions511.json`.  The native
`rother_iso/` raw arrays and logs remain local.
