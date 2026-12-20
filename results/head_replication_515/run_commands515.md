# §5.15 运行命令与说明

所有命令在 `D:/projPaperNew` 下执行，Python 为 `D:/anaconda/envs/nerfemitter/python.exe`（3.8.20）。手动命令显式清空 `GS_ENV_CHECKPOINT` 并设置干净的 `PYTHONPATH`（不继承系统 `F:\Mitsuba3` Python 3.10 路径）：

```bash
export PYTHONPATH="D:/projPaperNew/third_party/nerf-emitter-main;D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python;D:/projPaperNew;D:/projPaperNew/tools;D:/projPaperNew/experiments;D:/projPaperNew/Head_5_9/Head_5_9;D:/projPaperNew/Head_5_10;D:/projPaperNew/Head_5_11;D:/projPaperNew/Head_5_12;D:/projPaperNew/Head_5_13;D:/projPaperNew/Head_5_14"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OPENCV_IO_ENABLE_OPENEXR=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset GS_ENV_CHECKPOINT
```

## 1　执行包测试与历史审计

```bash
D:/anaconda/envs/nerfemitter/python.exe Head_5_15/test515.py --repo . 2>&1 | tee results/head_replication_515/test515.log
# 15 tests, OK

D:/anaconda/envs/nerfemitter/python.exe Head_5_15/score515.py audit --repo .
# 5.14 reproduced: 600 records, 24 credentials
# SU-Nold relight PSNR 1.74657 CI [0.8073 2.531] wins 18
# SF-Nold relight PSNR -0.51082 CI [-1.1419 0.0201] wins 7
# SU-J relight PSNR 2.00122 CI [1.3905 2.6446] wins 19
# SU-SF 2.25739; J-A 2.92521
```

## 2　锁定计划与全量队列

```bash
D:/anaconda/envs/nerfemitter/python.exe Head_5_15/run515.py plan
# Plan SHA256 1c53e93082160fead140953768e03b9592892b7efaf8bc601d58496d9fc8c2ed

D:/anaconda/envs/nerfemitter/python.exe -u Head_5_15/run515.py all \
  >> results/head_replication_515/process_logs/all.log 2>&1
# EXIT:0；37 个 job 全部首次完成，0 失败重试；约 8 h 38 min
```

`all` 顺序执行：三种子 u0（step 1999）+ 配对 SU/J（step 2000–2319，320 次更新）→ `freeze` 写 `endpoints515.json`（SHA256 `0468a5b2d97744c0bb1f19072cfc3f64d6b5f0fa097e236e0f178912987905e4`）→ 7 系统 × 4 模式（novel、lythwood、ballroom、cathedral_prerotate）→ `scores515.json`。

## 3　正式评分复核、报告与抽查

```bash
D:/anaconda/envs/nerfemitter/python.exe Head_5_15/score515.py score --repo .
# verdict: primary_relight_PSNR=true, relight_each_environment_all_metrics=true,
# shell_increment_PSNR=true, novel_PSNR=false, novel_auxiliary_means=false,
# novel_faster_all=true, novel_quality_and_speed=false
# scores515.json SHA256 bbd0dac3fd9f66f8658912bb03d4400a8b3da96f5fdea64028cbb1be073bfe13

D:/anaconda/envs/nerfemitter/python.exe results/head_replication_515/make_report515.py
# writes tables515.md and report515.json

D:/anaconda/envs/nerfemitter/python.exe results/head_replication_515/plot_summary515.py
# writes summary515.png

D:/anaconda/envs/nerfemitter/python.exe results/head_replication_515/spotcheck515.py --system Nold --all
# independent saved-image/official-score check for all 7 systems: all_ok=true
# fixed novel view 0009 seed0 max abs diff 0.0; relight frame 0000 official max abs diff 9.54e-7
```

环境补充查询记录见 `environment_supplement.json`（Mitsuba 3.4.1/DrJit 0.4.4、驱动 610.88、CUDA 11.8、RTX 4070 Ti SUPER 16 GiB）。技术修复与哈希见 `fixes515.json`：仅 Python 3.8 `Path.is_relative_to` 兼容和 `plan` 环境/Git 元数据写入，不改变实验语义。
