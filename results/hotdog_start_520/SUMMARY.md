# §5.20 Hotdog 固定 GS 光源的预训练依赖检查总结

- 基线 `3827f99bb258153665fc9fca9d7953d19e0ecf22`；工作目录 `E:\projPaperNew_520`；`plan520.json` SHA256 `9ba27bac6dc7eecaa134d0b0f70fd41cee22962705edeb651af1e9282a4ee489`；锁定 UTC `2026-12-22T13:28:45.242035+00:00`。本轮每进程只执行一次 MI 第 2000 步并丢弃更新，没有 320 步训练、没有保存模型、没有读取测试图片/掩码/重光照图；旧 `results/hotdog_guiding_519`、旧工作盘及历史证据未改写。
- 包 SHA256SUMS 7/7 通过；`test520.py` 14/14 通过；`audit520.py --arrays` 重算 57 条 §5.19 记录，36/36 份旧数组通过 `arrays_sha` 与三阶段方差迹闭合校验（`checked=True`）；`score520.py --repo .` 独立重放 18 个进程全部返回 `Replay OK`（`verify520/test520.log`、`audit520.log`、`score520_replay.log`）。计划/输入/源码哈希核验：source_match=True，input_match=True。

## 1　§5.19 复核、数组闭合与裁剪（表 1 对照）

- 旧工作盘 36 份 `arrays.npz` 全部存在，SHA256 与 §5.19 manifest 一致；每种子 F0..F5/G0..G5 的 6 次抽样数组闭合复算通过（`checked=True`），三种子 `sdf_grad_band`、`sdf_valid_band`、`sdf_update_band` 的 F/G 方差迹与 `scores519.json` 相对误差在 1e-8 内；`clip_max_abs` 最大 `1.490116e-9` ≤1e-7，`sdf_valid` 与 ±0.1 裁剪公式闭合。
- 表中原始=裁剪前 `sdf_grad_band`，裁剪后=`validate_gradient` 后 `sdf_valid_band`，实际更新=`sdf_update_band`；G/F 小于 1 表示 G 表面带方差较小。越界条数为 6 次抽样×7,104 个表面带元素（共 42,624）中 `|raw|>0.1` 的条目数；方差份额为曾越界体素占原始梯度方差的比例（描述性统计，不能由单步判质量）。

| seed | 原始梯度方差比 G/F | 裁剪后梯度方差比 G/F | 实际更新方差比 G/F | 数组闭合 / 裁剪闭合 | 越界条数 F/G / 总条目 | 越界体素占比 F/G；原始方差份额 F/G | §5.19 G 新建 G0+Grep s | §5.19 G 复用 G1–5 s |
|---|---|---|---|---|---|---|---|---|
| 5181 | 0.439095 | 1.080972 | 0.985500 | checked=True; trace 3/3; max|valid−clip|=1.490e-09 | F 47 / G 49 / 42624 | F 0.38% / G 0.37%；F 97.07% / G 92.57% | 总 0.4247 / 中位 0.2124 | 总 0.0234 / 中位 0.0045 |
| 5182 | 0.350398 | 0.958146 | 0.966847 | checked=True; trace 3/3; max|valid−clip|=1.490e-09 | F 55 / G 51 / 42624 | F 0.53% / G 0.58%；F 99.47% / G 98.60% | 总 0.5012 / 中位 0.2506 | 总 0.0291 / 中位 0.0061 |
| 5183 | 1.048592 | 1.039711 | 0.957696 | checked=True; trace 3/3; max|valid−clip|=1.490e-09 | F 87 / G 96 / 42624 | F 0.45% / G 0.52%；F 92.27% / G 92.59% | 总 0.5090 / 中位 0.2545 | 总 0.0275 / 中位 0.0049 |

- §5.19 总体计时（audit 重算）：B `n=9` 总 `87.3744 s` 中位 `7.8738 s`；L `n=6` 总 `72.8322 s` 中位 `8.9614 s`；F `n=21` 总 `0.1131 s` 中位 `0.0050 s`；G 新建 `n=6` 总 `1.4349 s` 中位 `0.2298 s`；G 复用 `n=15` 总 `0.0800 s` 中位 `0.0050 s`。旧工作盘范围仅作 §5.19 计时重算，不把不同构建/读回工作量当作训练加速倍数。
- 裁剪解释：5181 原始 `0.439→裁剪后 1.081→更新 0.986`；5182 `0.350→0.958→0.967`；5183 `1.049→1.040→0.958`。原始梯度中少量越界体素（占比约 0.37–0.58%）占据原始方差份额约 93–99%，裁剪使 5181/5182 的原始 G 优势基本消失，处理后方差比接近 1；因此原始梯度方差不能单独作为质量瓶颈，也不能把裁剪后更新差很小当作最终画质证据。

## 2　预注册配对结果（表 2 对照）

- 四个配对全部逐项通过（容差见 RUN §4：RGB/alpha L1 ≤1e-5；SDF/ρ 梯度（原始与处理后）全网格及表面带 L2 ≤1e-4；SDF 全网格与 ρ 实际更新 L2 ≤1e-3；SDF 表面带实际更新 ≤2e-3；且要求共同 `band` 相同）。共 12 配对×11 指标 =132/132 通过；`scores520.py` 给出三种子 verdict `first_step_supported`，`first_step_supported=true`，但 `full_training_allowed=false`（始终为 false）。

表 2：三个种子×四个配对的载入、场调用、分布、起点一致性、图像/梯度/实际更新差与首个异常（差值 rel 见括号口径；所有原始值均保留在 `table520.json`）。

| seed | 配对 | 载入 | 场调用 / 分布 | 起点一致性 | 图像差 | 梯度差 | 实际更新差 | 首个异常 |
|---|---|---|---|---|---|---|---|---|
| 5181 | W0_Wrep | W 1999+sidecar → W 1999+sidecar；torch [1, 1]/[1, 1]；pipeline [1999]/[1999] | 全 0；G-only 分布；G token `1664ee80fa0d` | W0=Wrep 同初值/MI/优化器；场 hash 同 665a4c4f | RGB 5.119e-08 / mask 1.488e-08 | SDF raw 7.265e-07/6.795e-07 (full/band)；valid 7.569e-07/7.086e-07；ρ 1.717e-07/1.717e-07 | SDF 2.838e-05/4.027e-05 (full/band)；ρ 3.360e-07 | 无 |
| 5181 | W0_C0 | W 1999+sidecar → C/X None；torch [1, 1]/[0, 0]；pipeline [1999]/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI/lr/voxel/opt_keys 同 W0；场 W 665a4c4f ≠ C 9c19220f | RGB 5.444e-08 / mask 1.511e-08 | SDF raw 7.971e-07/7.614e-07 (full/band)；valid 8.301e-07/7.937e-07；ρ 1.689e-07/1.689e-07 | SDF 2.989e-05/4.088e-05 (full/band)；ρ 3.409e-07 | 无 |
| 5181 | C0_X0 | C/X None → C/X None；torch [0, 0]/[0, 0]；pipeline []/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI同；C field 9c19220f → X 清零 f380ca8b | RGB 5.038e-08 / mask 1.474e-08 | SDF raw 8.617e-07/8.310e-07 (full/band)；valid 9.014e-07/8.708e-07；ρ 1.741e-07/1.741e-07 | SDF 9.021e-05/2.409e-04 (full/band)；ρ 3.534e-07 | 无 |
| 5181 | W1_C1 | W 1999+sidecar → C/X None；torch [1, 1]/[0, 0]；pipeline [1999]/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI/lr/voxel/opt_keys 同 W0；场 W 665a4c4f ≠ C 9c19220f | RGB 5.059e-08 / mask 1.484e-08 | SDF raw 4.255e-07/4.091e-07 (full/band)；valid 6.527e-07/6.423e-07；ρ 1.781e-07/1.781e-07 | SDF 4.249e-05/3.557e-05 (full/band)；ρ 3.390e-07 | 无 |
| 5182 | W0_Wrep | W 1999+sidecar → W 1999+sidecar；torch [1, 1]/[1, 1]；pipeline [1999]/[1999] | 全 0；G-only 分布；G token `1664ee80fa0d` | W0=Wrep 同初值/MI/优化器；场 hash 同 f4190c06 | RGB 5.193e-08 / mask 1.552e-08 | SDF raw 6.066e-07/5.637e-07 (full/band)；valid 7.633e-07/7.137e-07；ρ 1.607e-07/1.607e-07 | SDF 1.140e-05/2.441e-05 (full/band)；ρ 3.907e-07 | 无 |
| 5182 | W0_C0 | W 1999+sidecar → C/X None；torch [1, 1]/[0, 0]；pipeline [1999]/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI/lr/voxel/opt_keys 同 W0；场 W f4190c06 ≠ C 96cfde09 | RGB 5.252e-08 / mask 1.521e-08 | SDF raw 5.706e-07/5.363e-07 (full/band)；valid 7.053e-07/6.651e-07；ρ 1.538e-07/1.538e-07 | SDF 1.138e-05/2.016e-05 (full/band)；ρ 3.710e-07 | 无 |
| 5182 | C0_X0 | C/X None → C/X None；torch [0, 0]/[0, 0]；pipeline []/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI同；C field 96cfde09 → X 清零 f380ca8b | RGB 5.106e-08 / mask 1.607e-08 | SDF raw 7.944e-07/7.331e-07 (full/band)；valid 9.530e-07/8.755e-07；ρ 1.629e-07/1.629e-07 | SDF 8.403e-06/1.913e-05 (full/band)；ρ 3.795e-07 | 无 |
| 5182 | W1_C1 | W 1999+sidecar → C/X None；torch [1, 1]/[0, 0]；pipeline [1999]/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI/lr/voxel/opt_keys 同 W0；场 W f4190c06 ≠ C 96cfde09 | RGB 5.177e-08 / mask 1.627e-08 | SDF raw 6.110e-07/5.753e-07 (full/band)；valid 7.654e-07/7.215e-07；ρ 1.550e-07/1.550e-07 | SDF 6.542e-05/1.756e-04 (full/band)；ρ 3.608e-07 | 无 |
| 5183 | W0_Wrep | W 1999+sidecar → W 1999+sidecar；torch [1, 1]/[1, 1]；pipeline [1999]/[1999] | 全 0；G-only 分布；G token `1664ee80fa0d` | W0=Wrep 同初值/MI/优化器；场 hash 同 99468bbd | RGB 4.367e-08 / mask 1.501e-08 | SDF raw 2.516e-07/2.416e-07 (full/band)；valid 4.441e-07/4.366e-07；ρ 1.592e-07/1.592e-07 | SDF 5.182e-05/1.578e-04 (full/band)；ρ 3.507e-07 | 无 |
| 5183 | W0_C0 | W 1999+sidecar → C/X None；torch [1, 1]/[0, 0]；pipeline [1999]/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI/lr/voxel/opt_keys 同 W0；场 W 99468bbd ≠ C 157313b8 | RGB 4.581e-08 / mask 1.488e-08 | SDF raw 2.653e-07/2.544e-07 (full/band)；valid 4.352e-07/4.205e-07；ρ 1.759e-07/1.759e-07 | SDF 5.061e-05/1.566e-04 (full/band)；ρ 3.603e-07 | 无 |
| 5183 | C0_X0 | C/X None → C/X None；torch [0, 0]/[0, 0]；pipeline []/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI同；C field 157313b8 → X 清零 f380ca8b | RGB 4.746e-08 / mask 1.467e-08 | SDF raw 2.058e-07/1.925e-07 (full/band)；valid 3.845e-07/3.704e-07；ρ 1.704e-07/1.704e-07 | SDF 4.945e-05/1.541e-04 (full/band)；ρ 3.791e-07 | 无 |
| 5183 | W1_C1 | W 1999+sidecar → C/X None；torch [1, 1]/[0, 0]；pipeline [1999]/[] | 全 0；G-only 分布；G token `1664ee80fa0d` | 对象/MI/lr/voxel/opt_keys 同 W0；场 W 99468bbd ≠ C 157313b8 | RGB 4.745e-08 / mask 1.532e-08 | SDF raw 3.022e-07/2.969e-07 (full/band)；valid 4.290e-07/4.235e-07；ρ 1.718e-07/1.718e-07 | SDF 2.109e-05/4.587e-05 (full/band)；ρ 3.779e-07 | 无 |

- 说明：表中 W 为从该种子原 step-1999 checkpoint+sidecar 读取的暖启动；C/X 为 `loaded_step=None`、`checkpoint_loader=[False]`、`torch_count=[0,0]`、`pipeline_loads=[]` 的冷启动。C0/C1 不读取 u0/sidecar；其对象初值、MI 状态、lr、t、体素和优化器键与 W0 的记录相等，但 NerfactoField 参数摘要不同（C 随机初始化 vs W 训练权重）。X0 在绑定后把其私有 NerfactoField 的 12,208,656 个浮点参数清零，active hash 从该 seed 的 C 初始 hash 变为 `f380ca8b...`（三 seed 同一零场 hash），且 step 内保持清零。

## 3　五个问题的明确回答

1. **旧本地数组是否复现三阶段方差迹？裁剪解释原始到处理后的变化吗？** 是。36/36 份 `arrays.npz` 哈希匹配，三种子全部 `checked=True`，三阶段方差迹复算与 §5.19 JSON 在 1e-8 内闭合；`clip_max_abs=1.490116e-9` ≤1e-7，越界条数 F/G 为 5181 `47/49`、5182 `55/51`、5183 `87/96`（共 42,624 条目），越界体素占比约 `0.37–0.58%`，却占原始梯度方差份额 `92.27–99.47%`。裁剪把原始 G/F `0.4391/0.3504/1.0486` 变为 `1.0810/0.9581/1.0397`，实际更新 `0.9855/0.9668/0.9577`，因此原始梯度方差上的 G 优势主要是被裁剪的高尾样本贡献，不能单独作质量结论。
2. **Wrep 是否稳健？C0/C1 是否不读 u0/sidecar 且起点一致？** W0−Wrep 三种子全部 11 项远低于容差（例如 RGB 最大约 `5.2e-8`、SDF 梯度全网格约 `2.5e-7–7.3e-7`、SDF 全网格更新约 `1.1e-5–5.2e-5`），无异常；`nonmatching=[]`。C0/C1 的 `loaded_step=None`、`checkpoint_loader=[False]`、`torch_count=[0,0]`、`pipeline_loads=[]`，没有读取任何 u0/sidecar；其记录的 `init`、`mi_state`、`lr`、`t`、`voxel`、`opt_keys` 与 W0 相同，但 field 参数是冷启动随机初始化，确实没有拷贝 W 的模型或优化器状态。
3. **X0 参数是否真的变化？影响多少？** 是。C0 与其配对的 X0 在绑定后 `init_field` 相同（每 seed 随机 hash），X0 `active_field` 变为全零 hash `f380ca8b...`，12,208,656 个浮点字段参数被清零且 step 内不变（C0/C1 保持原 C hash）。对图像/梯度/实际更新，C0−X0 差三 seed 分别：RGB `5.0e-8/5.1e-8/4.7e-8`、SDF 全网格梯度 `8.6e-7/7.9e-7/2.1e-7`、SDF 表面带更新 `2.4e-4/1.9e-5/1.5e-4`、ρ 更新 `3.5e-7/3.8e-7/3.8e-7`，均在容差内且与数值复跑量级相近；即清零 field 参数对首步数值无实质影响。
4. **从框架初始化到首步结束何处仍依赖 NeRF？** 分项如下：
   - **NeRF 模块实例化：仍然发生。** 18/18 进程都实例化了 `SdfNerfactoModel`/`NerfactoField`（`init_field.count=12,208,656`）；冷启动 C/X 的 field 是随机初始化，不是无 field。每进程还载入 2 个 LPIPS 辅助指标权重（`alexnet-owt-7be5be79.pth` 244,408,911 B、`alex.pth` 6,009 B），属于指标网络权重，单独列出，不能声称框架初始化完全无神经网络/外部权重。
   - **NeRF 预训练权重加载：仅 W 发生。** W0/Wrep/W1 每进程 `torch_count=[1,1]`（checkpoint+sidecar）、`pipeline_loads=[1999]`、`loaded=1999`；C0/C1/X0 对应全零且 `loaded=None`，无 u0/sidecar 读取。共享的 `HU.pt`、`J.npz`、`geometry.pt`、初始体素等作为冻结输入读取（`unclassified_loads=[]`），`HU/J` 的历史来源不属本轮移除范围。
   - **NeRF 实际查询：首步监测区间为零。** 从 `Trace.install`/`setup` 到一次 MI 更新结束，18/18 进程的 `setup_calls`（10 个公开入口：`NeRFEmitter.eval`、`NerfactoField.forward/get_density/get_outputs`、`SdfNerfactoModel.forward/forward_grad/get_backward_outputs/get_point_lights/get_point_lights_for_camera_ray_bundle/get_rgb`）全 0；G0 构建段和步骤段 `calls` 与 `calls_during_build` 的 `nerf_eval/bundle/get_point_lights/pc/cluster/field_*` 全 0；`gs_counts=[300,114]`（三 seed 一致）为正；18/18 进程 G 新建固定 64 分量（`build_G.rays=458752`，`active=4603`，`local_mass_fraction=0.5014`），三 seed token 均为 `1664ee80fa0d…`；`pdf` 的 `sample_pdf_rel=0`、`min_pdf=0.0042817`、`integral_by_inverse_pdf=0.9679` 通过，且独立读取的 `proposal.npz` 字节 token 与 §5.19 锁定值一致。
   - **早期建灯/校准依赖：本轮未解除也未重跑。** `HU.pt`/`J.npz` 等是既有冻结资产；本轮没有建灯、校准或光源重建，因此不能说上游光源生成无 NeRF 依赖。W 的旧 u0 亦含 2000 步 NeRF 预训练历史（C/X 跳过的是该种子这次预训练）；即使通过也只证明给定既有 HU/J 下三固定种子的 MI 首步可跳过该种子的 NeRF 预训练，**不能证明完整 320 步轨迹一致、画质提升或端到端无 NeRF**。`full_training_allowed=false`。
5. **多少配对在容差内？异常最先出现在哪个状态或阶段？** 12/12 配对全部通过、132/132 指标检查通过；所有配对 `common_band=True`（表面带 7,104 个布尔站点一致），三种子 `nonmatching=[]`，`failures=[]`；**没有异常/失败状态或阶段可定位**。18 个进程均退出 0，无重试，`Trace` 未拒绝任何 checkpoint/sidecar 访问、未发现未分类加载。

## 4　耗时、资源与归档

- 本轮 18 个进程 `wall_s` 累计 `644.814 s = 0.179 h`；首进程开始至末进程结束端到端 `697.258 s = 0.194 h`（UTC `2026-12-22T13:29:24.927423+00:00` → `2026-12-22T13:41:02.185556+00:00`）。其中 pilot 6 进程合计 `217.547 s`（span `217.579 s`）；18 进程各自实际构建段 `build_seconds` 合计 `4.6806 s`（中位 `0.2590 s`，范围 `0.2064–0.3376 s`），setup 累计 `59.342 s`（中位 `3.219 s`）。按标签 wall：W0=112.1s/中位35.7s；Wrep=110.0s/中位36.4s；C0=104.5s/中位34.4s；X0=104.6s/中位34.8s；W1=108.7s/中位36.3s；C1=105.0s/中位35.0s。
- 写入资产：`results/hotdog_start_520/{plan520.json,pilot520.json,audit520.json,manifest520.json,scores520.json,jobs/,SUMMARY.md,table520.json,verify520.json,cost520.json,versions520.json,report_manifest520.json,verify520/}`；工作盘 `E:/projPaperNew_520` 的隔离日志、数组、每进程启动副本保留。工作盘仅含 3 个共享暖启动 checkpoint 副本/3 个 sidecar（`work_ckpt_count=3`, `shared=3`）；18 个 disposable job 目录中无输出 checkpoint/sidecar。阵列 `arrays.npz` 227.29 MiB、`proposal.npz` 0.04 MiB；工作盘 0.77 GiB，结果目录 0.51 MiB；完成后 E 盘剩余 17.07 GiB、D 盘剩余 3.91 GiB。无技术故障重试，无新误差发现；旧资产与历史结果未修改。
- **结论边界与下一步**：给定冻结 HU/J 与 G 方案，三固定种子、每种子一次性 MI 首步的 W/C/X 比较全部在容差内，报告 `first_step_supported=true`；这只支持“该种子的 NeRF 2000 步预训练在 MI 首步前可跳过”，不支持完整训练等价、最终画质或上游光源无 NeRF。按 RUN，`full_training_allowed` 保持 `false`；本轮不启动 320 步训练。后续质量研究优先考虑训练侧光源校准与物体反射率之间的耦合，本轮不执行该分支。

