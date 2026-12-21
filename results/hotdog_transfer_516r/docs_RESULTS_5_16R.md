# §5.16R Hotdog 跨场景迁移实验总结

- 基线 commit：`793629e8c1cbb2491743e77f03a47706a26ee1a3`。计划 `plan516r.json` SHA256 `3d751c73b2dfaca93dc38c0f92b45a50b8b2c7869e1e4acb1b674b2b581db104`，锁定 UTC `2026-12-20T11:24:46Z`。
- 原 §5.16 终止原因：历史 HN checkpoint 缺失（只接受字节 444391395 且 SHA256 `a7aec3bc99cf9ccd953a2d55ce530c51b377ebbb4ce21c358cd87066359c5ad9`）；旧计划从未写出，旧拟合/训练/评估从未开始。原 `Hotdog_5_16/`、旧阻塞证据与旧哈希保持只读；`results/hotdog_transfer_516/plan516.json` 不存在。历史归档名 **HN-archive**，未恢复，`historical_model_replayed=false`。
- 正式端点：6 个 GS 终点（种子 123/2027/3407 的 HJ 与 HU）与 1 个全新 HR 终点；`lights516.json` `5fd341c2aba89d9839b1b7f7266a194794f2d87dcc7644ae41855a042f2583c9`，`endpoints516.json` `94aa447a0606eb8790b26f78e2d7c45adbb3789ecf55deda8ffed5fd39077ec1`，`hr516r.json` `4e5d542571580144a6a6091b01201eda659d5c951ec5bb57943ec0b95dcdc579`，`export_lock516r.json` `868cdfef8339ad6551b3436485bcf8cff2c9f00028d99c391f611030e7e73348`；`revision516.py check-gs` 退出 0。

## 1　冻结、验证与技术修复

### 1.1　CPU 测试、历史审计与计划
- `Hotdog_5_16/test516.py` 15/15；`audit516.py` 700 条/28 凭证锚点复算一致；`Hotdog_5_16R/test516r.py` 12/12；`revision516.py audit` 历史归档 700/28 复算一致；`revision516.py plan` 写出并锁定 `plan516r.json`（`3d751c73…`，UTC 2026-12-20T11:24:46Z）；`revision516.py verify` 通过；`hotdog_cpu_test516r.py` 20/20（2.100 s）。
- 计划锁定前后未读取密封测试像素/掩码，未用 NeRF 输出监督 GS，未根据测试分数调参；原 `Hotdog_5_16/` 文件未改。

### 1.2　建灯、几何、方向与共享壳层
- 几何：180 训练帧多灯检测/三角化/严格局部规则；`n_shell=4551`、`n_local=57`、总数 4608；`geometry.pt` SHA256 `630d816ef687e8120550f2de7d1c01d3c2950c60b21430962d718f467ea58f51`（284433 字节），`geometry_meta.json` SHA256 `bd323774cde99b1e1c2128891fd6623183f65f983cd8899461891d44e9df1a6d`；strict=8，hit_max=71，median_reproj=3.5969 px，bulbs=232（77 帧含灯）。
- 校准链使用独立 fit seed 42 u0（checkpoint `dcf59a766244…`，180148899 字节，SHA256 `dcf59a7662447101b372d8f7f40fb7dcc1fb32784e2294e0257dd829542f9e76`）与 320 MI 校准对象 CAL（`step-000002319.ckpt` SHA256 `d4d45fe2a82fcb911f5174e1317b57408f7c1899f15ee93408a76d400d0cd02a`，444390883 字节，53.92 min）。
- A0：全背景灯像素+分层采样 2,633,116 光线；FISTA 20000；`A0.pt` SHA256 `f5bfbbf54feb058d7c2e0ca6e3414a1a85ddea284009c227471eb056b0111534`（259896 字节）与 `HU.pt` SHA256 `064a0f77079f7943ce1fdda4144b90c83c4a8792b279c4e11dbe26404687f46f`（260024 字节）；共享方向核键 `direction=1dae1083c29edbaba4fcdaa8eaafa01b50a08eaa0adaa7841c2f4481796eae58`，`J.npz` 文件 SHA256 `ae34e862e52c762e48ceba53128217783f83e75be8eddc24194ec7d0f118cd52`（8284 字节），近灯张量摘要 `5e7e84f3b966ef0d49688980eb98391c1bd62d63c48b48c64f23f0b07fa609ba`。全部 5 个摘要互异且不等于 Head `score515.DKEY`。
- `verify516r.json` 全部通过（`elapsed=65.216s`，SHA256 `22262fa0cf9dc0433824a09eb24433b6fb7b9a7499a8e006d9f4d902e6a0e1a3`）：4 帧×10,240 光线独立全路径闭合，A0/HU_J rel_L1 ~4.0e-16–5.0e-16，零漏命中，不可并列行 id/valid 无不匹配；无方向/随机 0.8 扰动与近/壳/双零分母相对误差≤1e-4 通过；HU_J/A0 解析 VJP 对 autograd rel_L1=0 / 4.4e-15，中心差分 rel_L1≤1.0e-4；扰动开关往返 bitwise 恢复，强制 fallback 最大差 3.2e-14；纯 GS 路由 NeRF 调用=0。方向 VJP 6.70 ms/28,672 光线。

### 1.3　正式配对训练、HR 与端点冻结
- 三个正式种子 123/2027/3407 各自独立 2000 步预训练 u0 至 step 1999；同种子 HJ 与 HU 从该 u0 的字节相同隔离副本开始，2000–2319 各 320 次 MI 更新，每步 6 相机；实际 `steps.jsonl` 序列与 `score515.schedule(seed)` 完全一致（`paired_steps_verified=true`）。
- 正式 u0 checkpoint（均 180148899 字节）：
  - seed 123: u0 `1d0dbdc390c9d7dfdc8f225a6ec7bb0a25c360070cc4a425bf53147ab5f70862`；schedule `0e5ba2f0832d2ca0078d73c197ef436664e8857f6734eeb5f5f5b5c5587f064f`；HJ `22df53d9ae3a5b930f8d43e03c498446eae96b3fd4df42a93c7e8a8c4b76e229`；HU `11c9f3788cb5bba3035a1916cbcee88153040364f18ab498224b9384b39a98d8`
  - seed 2027: u0 `5a7f869bf9b60d48dc6236787e13ec8a9adb8a02b1ce4598e46cedda25770ff0`；schedule `55b7ffe6eeef07c72cfefd6863beb558d10ec686c5b7cfee931faa306e8b0766`；HJ `941e0604ada32554d43dd0f0cdf2642f8f1b2955ed7579318d26b7d7ce4be927`；HU `12ba9f65fb6357f3f225a704fc62d43f3268830bec3ed6a03371f57b4f7c7392`
  - seed 3407: u0 `7fe40dd2ae821a85aa65c8ed26a3c214cd115fc84c94126c9cd38c3c08fd790d`；schedule `f051250d8c35d3a80b098aeeac5a989cd20c5b7094cbeb6ccce13058b09f6968`；HJ `a71cb3e65303667ed8bb23a8a2173ad140cb48a56fa2a21f37a9f5249ecad81f`；HU `85f0ec7a70c16219f23d70e8ee8783ee9d0a3aafba579a9ede5c5b17a79c6b05`
- 全部 6 个 GS 终点 checkpoint 均 444390883 字节且互异，不等于 u0、校准对象或历史 HN；`revision516.py check-gs --repo .` 元数据验证通过；所有磁盘/config/light/direction 真实哈希由 `hotdog_freeze516r.py` 核验后写出 `endpoints516.json`（SHA256 `94aa447a…`）。
- **HR（内部别名 N）**：唯一一次从头原生训练，原 YAML SHA256 `9c9741704f739896b4b43621aff0782a1a585fc72b54466f7124bda21ba4840c`、原始 machine.seed=42、step 0–2319（2000 pretrain + 320 MI，`load_mask=False`，`diffuse-12-relativel1-hqq`，Hotdog 初始体素，单 GPU）。`train_s=50309.049s`（约 13 h 58 min 29 s），`process_to_train_end_s=50327.278s`（13 h 58 min 47 s），峰值 2846.45 MiB；field 摘要 1999→2319 变化（`105d771c…`→`93cdd4ee…`）；checkpoint `f38894035c67ae652cad13d4bd6abeb0f9cb087d7c858b6aa3bb9b80e175ef86`，444391395 字节（与 HN 同字节数但不同 SHA，不是 HN/HNold/复现）。HR 在测试像素打开前完成并冻结，随后才写 `export_lock516r.json`。

### 1.4　技术故障与修复记录
- 共 13 条记录，见 `fault_fix_records.json`（SHA256 `5fc02dfcba83b519eb3a76db0e4f2c53f1e15d61861f44fdce8da0260ca60119`）。关键修复：`ShellCuda` 边界列表张量化；A0 `diag` reshape；HJ `capture_render` 对全部近灯样本 T=0 的帧返回显式零 CSR（首帧0002/seed2001）；HU fixed 校验排除故意更新的 `meta`；verify 广播/一维 mask 修正；freeze u0 sidecar 见证 SHA 与 chdir 后 `__file__` 绝对路径修正。均未改算法、常数、采样、阈值或评分定义。
- **磁盘满故障**：2026-12-20T21:58:08Z seed3407 J 完成 320 更新后最终 `torch.save` 因 D 盘仅剩 67 MB 失败（partial ckpt 67,129,344 字节）。失败 arm 目录（1926 文件，320,324,297 字节）与日志完整归档到 `E:/projPaperNew_516r_work/backup/failed_runs/s3407_J_attempt1/`，逐文件 SHA 验证；6 个大 sidecar 移至 E 并以 symlink 保持原逻辑路径、哈希一致（`storage_relocations516r.json`）。随后用同一 u0/config/seed 重跑成功（71.80 min），未在测试数据打开后调参。
- 评估阶段 28/28 进程首次成功，0 重试。`hotdog_eval516r.py` 的 `process.cold_start_s` 导出字段在实现中被末尾总耗时覆盖（评分不使用）；实际预热前冷启动取自 `timing/novel_timing_*.json` 的 `setup_cold_start_s`：GS 20.1–33.0 s（首个 s123 SU 冷启动 33.05 s），HR 16.15 s；正式评分与凭证不受影响（见故障记录第 13 条）。

## 2　锁定判定与主结果

```json
{
  "shell_increment": true,
  "historic_replay": false,
  "primary_HU_HR": false,
  "novel_PSNR": false,
  "novel_quality_and_speed": false,
  "novel_auxiliary": false,
  "novel_faster_all": true,
  "XML_all_metrics": false,
  "HU_above_archive_XML_descriptive": false
}
```

**判定：** 主问题 HU−HR 重光照 PSNR **未通过**（显著且全方向落后）；独立问题 HU−HJ 壳层 **通过**（三种子、三环境、bootstrap CI 下界 >0）；新视角 HU−HR PSNR/质量 **未通过**，但 HU 比 HR 热渲染更快（三 GS 种子 35.30×/36.43×/36.25×）；四指标/环境全方向质量优势未通过。

### 2.1　主问题 HU−HR（重光照，三环境等权、三种子等权）

| seed | relight macro PSNR HU−HR (95% CI; wins) | novel PSNR HU−HR (95% CI; wins) |
|---|---|---|
| 123 | -1.195111 [-1.454800, -0.960191] wins 0/20 | -1.599910 [-2.052301, -1.167168] wins 1/20 |
| 2027 | -1.245343 [-1.484357, -1.019333] wins 0/20 | -1.728642 [-2.135380, -1.333827] wins 1/20 |
| 3407 | -1.188999 [-1.394833, -1.000685] wins 0/20 | -1.506573 [-1.862883, -1.161812] wins 0/20 |
| pooled | -1.209817 [-1.431173, -1.012742] wins 0/20 | -1.611708 [-2.005581, -1.233358] wins 0/20 |

**每环境四指标（HU−HR；wins 为 HU 方向胜帧数，n=20）：**

| env | PSNR Δ [CI] wins | SSIM Δ [CI] wins | LPIPS Δ [CI] wins | 前景 sRGB MAE Δ [CI] wins |
|---|---|---|---|---|
| lythwood | -1.091308 [-1.306740,-0.887071] 0/20 | -0.001844 [-0.002250,-0.001462] 0/20 | +0.002391 [+0.001655,+0.003133] 2/20 | +0.002301 [+0.001836,+0.002813] 0/20 |
| ballroom | -1.283938 [-1.517313,-1.055819] 0/20 | -0.006304 [-0.008475,-0.004323] 0/20 | +0.006532 [+0.004753,+0.008378] 0/20 | +0.003313 [+0.002464,+0.004219] 0/20 |
| cathedral_prerotate | -1.254206 [-1.512677,-1.030318] 0/20 | -0.004529 [-0.005530,-0.003609] 0/20 | +0.010066 [+0.007813,+0.012315] 0/20 | +0.002526 [+0.002032,+0.003054] 0/20 |

- HU−HR relight macro psnr: -1.209817 [-1.431173, -1.012742], wins 0/20
- HU−HR relight macro ssim: -0.004226 [-0.005014, -0.003442], wins 0/20
- HU−HR relight macro lpips: +0.006330 [+0.004929, +0.007730], wins 0/20
- HU−HR relight macro fg_srgb_mae: +0.002713 [+0.002202, +0.003248], wins 0/20
- 逐帧：HU 相对 HR 在重光照 20/20 相机 PSNR 均落后（逐视图差 -2.5248 至 -0.5490 dB），新视角 20/20 相机均落后；三环境 PSNR 95% CI 下界均 <0。**主判据不通过。**

### 2.2　独立问题 HU−HJ（共享壳层增量）

| seed | relight macro PSNR HU−HJ (95% CI; wins) | novel PSNR HU−HJ (95% CI; wins) |
|---|---|---|
| 123 | +1.912421 [+1.486775, +2.344612] wins 20/20 | +0.794214 [+0.500489, +1.087047] wins 18/20 |
| 2027 | +1.919496 [+1.511488, +2.327652] wins 20/20 | +0.842301 [+0.474456, +1.209815] wins 17/20 |
| 3407 | +2.019349 [+1.629810, +2.423419] wins 20/20 | +0.921008 [+0.547699, +1.296256] wins 16/20 |
| pooled | +1.950422 [+1.548492, +2.359080] wins 20/20 | +0.852508 [+0.515952, +1.190177] wins 17/20 |

**每环境四指标（HU−HJ；wins 为 HU 方向胜帧数，n=20）：**

| env | PSNR Δ [CI] wins | SSIM Δ [CI] wins | LPIPS Δ [CI] wins | 前景 sRGB MAE Δ [CI] wins |
|---|---|---|---|---|
| lythwood | +1.804346 [+1.240128,+2.377160] 18/20 | +0.002583 [+0.001588,+0.003659] 19/20 | -0.003452 [-0.005188,-0.001811] 15/20 | -0.009164 [-0.010568,-0.007757] 20/20 |
| ballroom | +2.238704 [+1.833665,+2.648015] 20/20 | +0.000527 [-0.000495,+0.001459] 14/20 | -0.000422 [-0.001141,+0.000331] 13/20 | -0.008964 [-0.010501,-0.007403] 20/20 |
| cathedral_prerotate | +1.808215 [+1.510147,+2.105916] 20/20 | +0.001188 [+0.000791,+0.001579] 16/20 | -0.000533 [-0.001125,+0.000023] 13/20 | -0.008055 [-0.009221,-0.006867] 20/20 |

- HU−HJ relight macro psnr: +1.950422 [+1.548492, +2.359080], wins 20/20
- HU−HJ relight macro ssim: +0.001433 [+0.000678, +0.002186], wins 14/20
- HU−HJ relight macro lpips: -0.001469 [-0.002410, -0.000567], wins 14/20
- HU−HJ relight macro fg_srgb_mae: -0.008728 [-0.010081, -0.007365], wins 20/20
- 每环境 PSNR：lythwood +1.804346 [+1.240128, +2.377160] wins 18/20；ballroom +2.238704 [+1.833665, +2.648015] wins 20/20；cathedral_prerotate +1.808215 [+1.510147, +2.105916] wins 20/20。**独立壳层判据通过；** SSIM/LPIPS 的 ballroom/cathedral 分环境 CI 部分跨零（macro CI 均不跨零），逐帧与 CI 详见 `scores516r_full.json`。

### 2.3　新视角质量与速度

| pair | task | metric | mean Δ [95% CI] | wins |
|---|---|---|---|---|
| HU-HR | novel | psnr | -1.611708 [-2.005581, -1.233358] | 0/20 |
| HU-HR | novel | ssim | -0.000956 [-0.001789, +0.000007] | 6/20 |
| HU-HR | novel | lpips | +0.002349 [+0.001590, +0.003181] | 1/20 |
| HU-HR | novel | fg_srgb_mae | +0.003548 [+0.002762, +0.004330] | 1/20 |
| HU-HR | novel | raw_psnr | -1.245133 [-1.418500, -1.056001] | 0/20 |
| HU-HR | relight | psnr | -1.209817 [-1.431173, -1.012742] | 0/20 |
| HU-HR | relight | ssim | -0.004226 [-0.005014, -0.003442] | 0/20 |
| HU-HR | relight | lpips | +0.006330 [+0.004929, +0.007730] | 0/20 |
| HU-HR | relight | fg_srgb_mae | +0.002713 [+0.002202, +0.003248] | 0/20 |
| HU-HJ | novel | psnr | +0.852508 [+0.515952, +1.190177] | 17/20 |
| HU-HJ | novel | ssim | +0.000971 [+0.000654, +0.001288] | 17/20 |
| HU-HJ | novel | lpips | -0.000322 [-0.000613, -0.000038] | 13/20 |
| HU-HJ | novel | fg_srgb_mae | -0.002602 [-0.003188, -0.001971] | 19/20 |
| HU-HJ | novel | raw_psnr | +0.572396 [+0.296232, +0.854014] | 17/20 |
| HU-HJ | relight | psnr | +1.950422 [+1.548492, +2.359080] | 20/20 |
| HU-HJ | relight | ssim | +0.001433 [+0.000678, +0.002186] | 14/20 |
| HU-HJ | relight | lpips | -0.001469 [-0.002410, -0.000567] | 14/20 |
| HU-HJ | relight | fg_srgb_mae | -0.008728 [-0.010081, -0.007365] | 20/20 |
| HJ-HR | novel | psnr | -2.464216 [-2.860357, -2.017088] | 0/20 |
| HJ-HR | novel | ssim | -0.001927 [-0.002961, -0.000761] | 5/20 |
| HJ-HR | novel | lpips | +0.002671 [+0.001909, +0.003510] | 1/20 |
| HJ-HR | novel | fg_srgb_mae | +0.006150 [+0.004995, +0.007290] | 0/20 |
| HJ-HR | novel | raw_psnr | -1.817528 [-2.194837, -1.411535] | 0/20 |
| HJ-HR | relight | psnr | -3.160239 [-3.473391, -2.834243] | 0/20 |
| HJ-HR | relight | ssim | -0.005659 [-0.006601, -0.004767] | 0/20 |
| HJ-HR | relight | lpips | +0.007799 [+0.006266, +0.009373] | 0/20 |
| HJ-HR | relight | fg_srgb_mae | +0.011441 [+0.010130, +0.012687] | 0/20 |

- 新视角 HU−HR pooled PSNR -1.611708 dB CI [-2.005581,-1.233358]，wins 0/20；按旋转组（0°/90°/180°/270°）['-1.5134', '-1.6308', '-1.6276', '-1.6750'] dB，渲染种子 ['-1.6125', '-1.6110']。
- HU−HJ 新视角 pooled PSNR +0.852508 dB CI [+0.515952,+1.190177]，旋转组 ['+1.3215', '+0.5930', '+0.9073', '+0.5883']；四指标 macro CI 均朝改善方向。
- 速度（同口径 seed 0 20 帧热渲染均值，秒）：HR 73.636（median 73.594, P90 74.307）；HU 2.046（median 2.048, P90 2.086）；HJ 2.031（median 2.028, P90 2.072）。HR/HU 逐 GS 种子 = 35.302×, 36.429×, 36.252×；HR/HJ 池化约 36.255×。新视角峰值显存：GS 4328 MiB，HR 5356 MiB；relight 行记录渲染峰值 GS/HR 1636 MiB。

### 2.4　历史 HN-archive 参考（仅描述，不配对推断、无速度）

- HN-archive：novel PSNR 33.125757 / SSIM 0.989322 / LPIPS 0.012648；relight macro PSNR 31.148961 / SSIM 0.975084 / LPIPS 0.043613；XML 三环境 PSNR lythwood 31.063606, ballroom 31.116835, cathedral_prerotate 31.266443；历史模型未重放（checkpoint SHA `a7aec3bc99cf9ccd953a2d55ce530c51b377ebbb4ce21c358cd87066359c5ad9`，原端点缺失）。

| system | novel PSNR vs HN | novel SSIM vs HN | novel LPIPS vs HN | relight macro PSNR vs HN | relight SSIM vs HN | relight LPIPS vs HN | relight env PSNR Δ (ly/ball/cath) |
|---|---|---|---|---|---|---|---|
| HU | -1.600535 | -0.000824 | +0.002634 | -0.941195 | -0.004106 | +0.006310 | -0.858350/-1.009017/-0.956217 |
| HJ | -2.453042 | -0.001794 | +0.002955 | -2.891616 | -0.005538 | +0.007779 | -2.662696/-3.247721/-2.764432 |
| HR | +0.011174 | +0.000133 | +0.000284 | +0.268623 | +0.000120 | -0.000020 | +0.232959/+0.274921/+0.297989 |

- HR 与 HN 归档几乎同水平但并非复现或全面超过：novel PSNR +0.011 dB 而 LPIPS +0.000284 更差；relight PSNR +0.269 dB 但 SSIM +0.00012、LPIPS −0.00002，均为描述性对照，不能声称复现 HN 或全面超越历史。

### 2.5　各系统绝对指标

| system | novel PSNR | novel SSIM | novel LPIPS | novel fg sRGB MAE | novel raw PSNR | relight macro PSNR | relight SSIM | relight LPIPS | relight MAE | hot mean s | hot median s | hot P90 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seed123 HU | 31.537021 | 0.988165 | 0.015316 | 0.016101 | 29.756983 | 30.222474 | 0.970306 | 0.050568 | 0.019749 | 2.0859 | 2.0914 | 2.1188 |
| seed123 HJ | 30.742807 | 0.987352 | 0.015496 | 0.018576 | 29.230380 | 28.310053 | 0.969291 | 0.051752 | 0.028278 | 2.0282 | 2.0164 | 2.0914 |
| seed2027 HU | 31.408289 | 0.988605 | 0.015711 | 0.016008 | 29.654398 | 30.172242 | 0.971392 | 0.049312 | 0.019679 | 2.0214 | 2.0064 | 2.0812 |
| seed2027 HJ | 30.565988 | 0.987618 | 0.015937 | 0.018649 | 29.093071 | 28.252746 | 0.969537 | 0.051373 | 0.028384 | 2.0265 | 2.0225 | 2.0807 |
| seed3407 HU | 31.630358 | 0.988724 | 0.014819 | 0.015802 | 29.791249 | 30.228585 | 0.971238 | 0.049888 | 0.019588 | 2.0312 | 2.0340 | 2.0851 |
| seed3407 HJ | 30.709350 | 0.987612 | 0.015379 | 0.018491 | 29.161993 | 28.209236 | 0.969809 | 0.051050 | 0.028536 | 2.0384 | 2.0440 | 2.1155 |
| pooled HU | 31.525222 | 0.988498 | 0.015282 | 0.015970 | 29.734210 | 30.207767 | 0.970979 | 0.049923 | 0.019672 | 2.0462 | 2.0483 | 2.0864 |
| pooled HJ | 30.672715 | 0.987527 | 0.015604 | 0.018572 | 29.161815 | 28.257345 | 0.969546 | 0.051392 | 0.028400 | 2.0311 | 2.0278 | 2.0723 |
| HR fixed | 33.136931 | 0.989455 | 0.012933 | 0.012422 | 30.979343 | 31.417584 | 0.975205 | 0.043593 | 0.016958 | 73.6364 | 73.5941 | 74.3073 |
| HN-archive (historical ref) | 33.125757 | 0.989322 | 0.012648 | N/A | N/A | 31.148961 | 0.975084 | 0.043613 | N/A | N/A | N/A | N/A |

逐环境绝对指标（relight，三环境各 20 帧；四指标）：

| system | env | PSNR | SSIM | LPIPS | fg sRGB MAE |
|---|---|---|---|---|---|
| HU | lythwood | 30.205256 | 0.983500 | 0.024377 | 0.016277 |
| HU | ballroom | 30.107818 | 0.956602 | 0.066511 | 0.023374 |
| HU | cathedral_prerotate | 30.310226 | 0.972834 | 0.058879 | 0.019364 |
| HJ | lythwood | 28.400910 | 0.980917 | 0.027829 | 0.025441 |
| HJ | ballroom | 27.869114 | 0.956075 | 0.066933 | 0.032339 |
| HJ | cathedral_prerotate | 28.502011 | 0.971646 | 0.059413 | 0.027419 |
| HR | lythwood | 31.296565 | 0.985344 | 0.021986 | 0.013976 |
| HR | ballroom | 31.391755 | 0.962906 | 0.059979 | 0.020061 |
| HR | cathedral_prerotate | 31.564433 | 0.977363 | 0.048813 | 0.016838 |

## 3　正式评估与凭证核验
- 28 个独立评估进程全部退出 0，首次完成，0 重试；每进程独立加载冻结配置/checkpoint、安装 §5.16R 白名单 guard、禁用训练缓存并记录 `blocked=[]`、训练样本数 0。
- Novel：20 密封 TEST 帧 × 渲染种子 0/1000，512²、256 spp=4×64、box、普通 OptiX denoise、官方 mask；GS arms NeRF 查询=0、GS 查询>0、方向调用>0；HR 每图 4 次 NeRF 查询、GS 查询=0、方向调用=0。
- Relight：三环境各 20 帧，seed 0、有效 512 spp=128×4、`mock_zero_rotation=True`、`eval_mode=all`、`pre_mult_mask=False`、`load_mask=True`、`eval_use_mask=True`；捕获灯查询全部为 0；三环境 XML/texture/transforms 哈希一致；各环境单独加载官方 `scene.xml`；每行写入实际 `gt_exr_sha256`/`gt_mask_sha256`。
- 28 份凭证独立重审 `bad=0`；参数摘要前后相同；pose 最大差 5.96e-8 ≤1e-5；官方聚合 vs 逐行均值最大差 8.58e-7 ≤1e-4；`score-gs` 600 条/24 凭证与 `score-full` 700 条/28 凭证的 48 个 GS 输入文件摘要逐字节一致（`score_consistency516r.json` SHA256 `96d451e8…`）。

## 4　成本（实测同口径；见 `cost516r.json`）

| 类别 | 实测成本 | 说明 |
|---|---|---|
| 一次性建灯校准链 | 5668.9 s = 1h34m28.9s | 几何 26.0 s + fit42 u0 118.0 s + A0 89.2 s + CAL 3235.1 s + HJ 方向 1553.7 s + HU 壳层 581.6 s + verify 65.2 s；含神经预训练依赖 |
| 正式 u0 三种子 | 365.6 s (均值 121.9 s) | 123 120.9 / 2027 122.5 / 3407 122.2 s，峰值 5970 MiB |
| HU 物体训练三种子 | 13080.0 s = 3.633 h | 4328.9/4360.1/4391.0 s；各 320 更新 |
| HJ 物体训练三种子 | 13101.0 s 成功 + 失败重跑 4392.9 s | 成功 4398.7/4394.5/4307.9 s；失败为 seed3407 J 磁盘满后同起点重跑 |
| HR 全新原生训练 | 50327.3 s = 13h58m47.3s | train_s 50309.049 s；峰值 2846.45 MiB |
| 正式评估 28 进程 | 进程和 4539.9 s = 1h15m39.9s；队列窗口 4900 s | GS 1382.5 s，HR 3157.4 s；novel 3795.0 s，relight 744.9 s；0 重试 |
| 评分/验证 | 4.4 s | verify 0.9 + score-gs 1.5 + score-full 2.0 s |
| CPU 测试 | 20/20: 2.100 s；旧 15/15: 1.967 s；修订 12/12: 4.673 s | py_compile 冷编译/启动未单独计量（含在进程计时） |
| **部署一份 HU（含全部依赖+一份 u0+HU 训练）** | 平均 10150.7 s = 2h49m10.7s | 三种子分别 2h48m38.7s / 2h49m11.4s / 2h49m42.1s；固定建灯链 1h34m28.9s，按 3 种子摊销 31.49 min/种子；每增一种子边际约 74.70 min |
| **HU+HJ 三种子研究总计** | 成功+实测失败+GS评估 37990.9 s = 10h33m10.9s；不含失败/评估 32215.5 s (8h56m55.5s) | 含一次性链、u0×3、HU×3、HJ×3、seed3407 J 失败 4392.9 s、GS 评估 1382.5 s；评分 4.4 s 分列 |
| **全部七系统总计** | 含实测 seed3407 J 失败 91475.6 s = 25h24m35.6s；不含该失败 87082.7 s = 24h11m22.7s | HR 分支独立、不与 GS 共享灯/u0；含全部 28 评估进程 |
| HR 分支单独成本 | 53484.7 s = 14h51m24.7s | 训练 50327.3 s + HR 评估 3157.4 s |

- 失败/重试成本另列：HJ 方向首次失败（首帧捕获 25.9 s，总耗时未精确计时）；HU 壳层首次失败（64 帧捕获日志和 535.0 s，总耗时未精确计时）；verify 3 次修正尝试（窗口约 329 s 额外）；seed3407 J 失败精确 4392.9 s（partial ckpt 67,129,344 B 已归档）+ 恢复窗口约 300 s。
- 不使用 Head 的 38× 或历史 14 h 17 min 作为本次测量；本机实测 HR 训练 13 h 58 min 47 s、HU novel 热渲染 2.02–2.09 s/帧、HR 73.64 s/帧。

## 5　归档、备份与可复现
- R 目录包含 `SUMMARY.md`、`manifest516r.json`、`cost516r.json`、`commands.jsonl`（69 条原始命令）、`plan516r.json`、`lights516.json`、`endpoints516.json`、`hr516r.json`、`export_lock516r.json`、`score_consistency516r.json`、故障修复记录、逐系统导出/凭证/官方 JSON、逐帧轻量 JSON 及日志；锁定原始 JSON 未改写。另存公开副本 `docs/RESULTS.md` §5.16R 与 `docs_RESULTS_5_16R.md`。
- E 盘本地备份根：`E:/projPaperNew_516r_work/backup/`（轻量 R 证据副本 `backup/R/…`、模型副本 `backup/models/…`、失败运行归档 `backup/failed_runs/s3407_J_attempt1/…`、移位的 sidecar `backup/relocated_sidecars/…`，均与原逻辑路径/哈希绑定并有逐文件 SHA 校核；原始评估中间输出在 `E:/projPaperNew_516r_work/eval_raw/`）。未清理任何原始数据、旧包、模型、缓存或敏感路径。
- 每个 checkpoint/config/light 资产的字节数、SHA256 及两份副本哈希记录在 `manifest516r.json`；历史回放、锁定的原始 JSON、测试数据、模型权重、构建缓存不提交；提交前检查暂存清单与脱敏。

## 6　回答 RUN 第 6 节八问（区分实测/历史引用/未测）

1. **旧 HN 是否恢复/历史 JSON 是否复算一致/修订何时锁定？** 旧 HN 未恢复（仍缺 444391395 字节、SHA `a7aec3bc…` 的原端点），历史 JSON 由 `audit516.py`/`revision516.py audit` 复算 700/28 一致（历史引用）；修订计划在 **2026-12-20T11:24:46Z** 锁定（`plan516r.json` SHA `3d751c73…`），历史归档仅作描述。历史归档未重放。
2. **多灯几何、方向核及 HU/HJ 配对验证是否通过？** 通过（实测）：n_shell=4551/n_local=57，A0/HU/J 键互异且非 Head 键；`verify516r` 全项通过；三正式种子 320 步 schedule/起点/光照绑定 check-gs 通过。
3. **HR 是否按原配置从头完成，和 HN-archive 差多少？** 是（实测）：原 YAML SHA `9c974170…`、seed 42、2000+320、field 改变；训练 13 h 58 min 47 s（进程）、峰值 2846 MiB；终点 `f3889403…`（444391395 B，非 HN）。相对 HN-archive（历史引用、无配对推断）：novel PSNR +0.011174 dB、LPIPS +0.000284（更差）、SSIM +0.000133；relight macro PSNR +0.268623 dB（ly/ball/cath +0.232959/+0.274921/+0.297989），SSIM +0.000120、LPIPS −0.000020。HR 仅是固定新参照，不宣称复现/全面超过 HN，未做统计学推断。
4. **HU−HR 重光照主判据及每环境四指标如何？** 未通过（实测）：pooled PSNR −1.209817 dB CI [−1.431173,−1.012742]，三训练种子 −1.195111/−1.245343/−1.188999，三环境 −1.091308/−1.283938/−1.254206，PSNR/SSIM/MAE wins 均 0/20；LPIPS 仅 lythwood 2/20 且均值更差；全部四指标 CI 方向均为负（HU 更差）。
5. **HU−HJ 壳层增益是否跨种子/环境稳定？** 是（实测）：重光照 pooled +1.950422 dB CI [+1.548492,+2.359080]，20/20 wins；三种子 +1.912421/+1.919496/+2.019349，三环境 +1.804346/+2.238704/+1.808215，CI 下界均 >0；SSIM +0.001433 CI +，LPIPS −0.001469 CI −，MAE −0.008728 CI −（三环境 PSNR 稳定，部分环境 SSIM/LPIPS CI 跨零；20/20 MAE wins）。
6. **新视角四指标、速度、显存如何？** HU−HR 未通过（实测）：pooled novel PSNR −1.611708 dB CI [−2.005581,−1.233358]，wins 0/20；SSIM −0.000956、LPIPS +0.002349、MAE +0.003548（均更差，SSIM CI 上界 +7e-6）；raw PSNR −1.245133；四旋转组 Δ 均为负。HU 快于 HR 三 GS 种子 35.30×/36.43×/36.25×（HR 73.636 s vs HU 2.046 s，median/P90 2.048/2.086 vs 73.594/74.307）；HR novel 峰值 5356 MiB vs GS 4328 MiB。HU−HJ novel +0.852508 dB CI +，四指标 CI 均改善（次级）。HU 相对 HN 仅描述性更差 −1.600535 dB；HR 相对 HN +0.011174 dB。
7. **计入光源构建校准后的真实成本如何？** 见第 4 节实测：一次性建灯链 1 h 34 min 29 s；一份独立部署 HU 平均 2 h 49 min 11 s（固定链摊销 31.5 min/种子 + u0 约 2 min + HU 训练约 73 min）；HU+HJ 三种子研究总计（含实测 seed3407 J 失败与 GS 评估）10 h 33 min 11 s；HR 分支单独 14 h 51 min 25 s；全部七系统（含失败）25 h 24 min 36 s（不含 24 h 11 min 23 s）。冷编译未单列，失败重试未精确计时部分已注明。
8. **哪些跨场景结论有证据、哪些仍缺原端点或更多训练重复？** 有实测证据：HU 的壳体校准相对 HJ 在 Hotdog 三环境重光照 PSNR/MAE 稳定提升（+1.95 dB，三种子 20/20 wins），新视角也优于 HJ（+0.85 dB）；HU 比原生 NeRF HR 快约 35–36×且显存更低。仍缺/未支持：历史 HN 原端点缺失；HU 相对新 HR 的重光照/新视角 PSNR 与质量全部落后约 1.2–1.6 dB（仅速度胜）；只有一个固定 HR 与一个场景、20 相机、3 GS 种子，bootstrap 只覆盖相机不确定性；不能将 HR 当作 3 个原生重复，也不能沿历史各场景因子的旧结论外推；需独立物体/新场景预注册验证后才可谈跨场景泛化。

## 7　附件与失败/提交状态
- 测试：旧 15/15、修订 12/12、CPU 20/20；日志 `R/logs/test516_rerun.log`、`test516r.log`、`cpu_test516r.log`；计划 `plan516r.json`；评分 `scores516r_gs.json` (600/24)、`scores516r_full.json` (700/28)；冻结 `lights516.json`、`endpoints516.json`、`hr516r.json`、`export_lock516r.json`。
- 失败/技术修复：见 `fault_fix_records.json`（13 条）与 `storage_relocations516r.json`；无被隐藏的失败训练重跑；HR 仅运行一次且成功，无测试后重训。
- 提交状态：最终归档/暂存检查与 commit/push 记录在对话回报中（本轮代码、协议包与轻量证据按项目规范提交；模型/原始数据/EXR/缓存不提交）。
