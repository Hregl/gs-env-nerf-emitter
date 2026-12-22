# §5.19 Hotdog 光源采样依赖与单步复现实验总结

- 基线 commit `cdc82655091f8959de103b436ba4f84e14dc384e`；工作目录 `E:\projPaperNew_519`；`plan519.json` SHA256 `e4710adbc7bc9bdc01c64ca43b60d02dfc8bf968811fef0e3dbbb39a3cc426ea`；锁定 UTC `2026-12-22T05:08:46.351286+00:00`。本轮只做从三个种子 step-1999/u0 出发的一次性 MI 第 2000 步，不运行 320 步训练、不写新模型、不读取测试图像或历史评估图；旧 §5.18 证据未改写。
- 1) 包 SHA256SUMS 8/8 通过；`test519.py` 14/14 通过；`audit519.py` 复算 600 条新增记录、24 份凭证与 HR 100 条、4 份凭证，27 组配对指标通过（`verify519/test519.log`、`audit519.log`）。2) 已锁定计划；57 个独立单步进程（3 seed×19 label）全部完成并在 `score519.py --repo .` 独立重放 `Replay OK`（`verify519/score519_replay.log`）。

## 1　§5.18 独立附注（澄清口径，旧证据保留）

- `audit519.py` 按 600/24 + HR 100/4 共 27 组核对：HUM−HU0 重光照宏 PSNR `-0.464808 dB`、新视角 `-0.588542 dB`；HU0−HR `-1.140417 / -1.554422 dB`；HUM−HR `-1.605225 / -2.142964 dB`。
- HR 对照的 0/20 胜帧只适用于重光照宏平均；原照明新视角 HU0−HR、HUM−HR 各为 1/20，胜出相机分别为 `0069` 与 `0139`；不能把 0/20 写成所有任务。
- 反射率直接梯度相对差 `0.085551` 略大于重复差 `0.085189`，但低于原定 5 倍阈值 `0.425943`；不能写成“没有超过重复差”。SDF 的 `0.884943` 是相对于首个对照梯度范数的向量差，不是最终参数或几何错误的 88.49%。
- 原照明 LPIPS、MAE 的 4/20、3/20 是 HUM 较优（左减右 <0）的相机数，不是正值胜帧；HU0 的热时间均值和 P90 受慢帧影响，不能仅由 HUM/HU0=0.927 主张掩码带来加速。

## 2　实际调用链与来源（实测，非仅源码推断）

- 原生入口：MI step 0 前训练回调经 `mitsuba_sdf.py` 的 `check_build_proposal`→`should_build_emitter_proposal`（`no_update_nerf=True` 时仅 `i==0` 触发）→`build_emitter_proposal`→`VonMisesFisherGuiding.build_spherical_gaussian_clusters`→`extract_light_point_cloud`→`pipeline.model.get_point_lights_for_camera_ray_bundle`；运行时模型为 `SdfNerfactoModel`，方法 `SdfNerfactoModel.get_point_lights`，field 为 `nerfstudio.fields.nerfacto_field.NerfactoField`；`gmm_cluster_light.py` 在聚类前加 `torch.randn_like(position)*1e-6` 扰动并拟合 64 分量 GMM。
- B/L 原构建的实测计数（三 seed 均一致）：`bundle_rays=2949120`、`get_point_lights_for_camera_ray_bundle=1`、`get_point_lights=180`、`field_forward/get_density/get_outputs=180/180/180`、`extract_light_point_cloud=1`、`cluster_light=1`、`model_forward=0`、`nerf_eval=0`。即 MI 首步构建确实调用了 NeRF field，而非只调用一个同名空闲接口。
- F/G 的替换构建路径中，上述 `calls_during_build` 全部为 0（`bundle=cluster=pc=get_point_lights=field_*=0`）；实际辐射度 `vMF.eval` 走 GS 自定义算子（`gs_env_op`），不是 NeRF。G 只调用已绑定 HU 的 GS 方向核（7 个 canonical GL 原点×65,536 Fibonacci 方向=458,752 射线）并用命中贡献构造 64 分量。此结论仅覆盖 GS 绑定后到一次 MI 更新结束；u0、HU 灯、预训练历史中的 NeRF 成分仍存在，不能声称端到端完全无 NeRF。

## 3　表 1：按种子的原生来源、调用计数、有效分布差与 B/L/F/G 复跑差

B 为 B0 与 B1/B2 的配对差中位数（原生重新构建）；L 为 B0 与 L1/L2 的配对差中位数（仍重新构建但随后覆盖为 B0 分布）；F 为 F0−Frep 同种子重放（跳过原构建、载入 B0）；G 为 G0−Grep（只由 GS 构建）。`rel` 为相对 L2 差；表后补充 band/ρ 和 B0−F0 跳过差。

| seed | 原生分布来源与调用计数（构建段） | 有效分布差异（有效参数 token 覆盖前后） | SDF 梯度复跑差（全网格） | SDF 实际更新复跑差（全网格） |
|---|---|---|---|---|
| 5181 | `nerfstudio.models.sdf_nerfacto.SdfNerfactoModel` / `nerfstudio.fields.nerfacto_field.NerfactoField` via `SdfNerfactoModel.get_point_lights`；rays=2,949,120；bundle=1，get_point_lights=180，field fwd/dens/out=180/180/180，pc=1，cluster=1，nerf_eval=0 | B0/B1/B2：3 个不同有效 token（ea79b355, eb744ddf, 1a37deaa）；L1/L2 原 token dacf1b03,29a2b6a2，锁定后=B0；F0/Frep=B0；G0/Grep=G：token `1664ee80fa0d`，有效行 4603/4608，local_mass=0.5014 | B 0.6437<br>L 8.09e-07<br>F 6.63e-07<br>G 1.06e-06 | B 0.3749<br>L 1.19e-05<br>F 3.70e-05<br>G 9.05e-05 |
| 5182 | `nerfstudio.models.sdf_nerfacto.SdfNerfactoModel` / `nerfstudio.fields.nerfacto_field.NerfactoField` via `SdfNerfactoModel.get_point_lights`；rays=2,949,120；bundle=1，get_point_lights=180，field fwd/dens/out=180/180/180，pc=1，cluster=1，nerf_eval=0 | B0/B1/B2：3 个不同有效 token（52a3cc30, d6d34c95, 7396ee45）；L1/L2 原 token c09b1cdf,16e1c881，锁定后=B0；F0/Frep=B0；G0/Grep=G：token `1664ee80fa0d`，有效行 4603/4608，local_mass=0.5014 | B 0.1897<br>L 7.88e-07<br>F 8.42e-07<br>G 5.73e-07 | B 0.2323<br>L 6.10e-06<br>F 8.98e-06<br>G 1.52e-05 |
| 5183 | `nerfstudio.models.sdf_nerfacto.SdfNerfactoModel` / `nerfstudio.fields.nerfacto_field.NerfactoField` via `SdfNerfactoModel.get_point_lights`；rays=2,949,120；bundle=1，get_point_lights=180，field fwd/dens/out=180/180/180，pc=1，cluster=1，nerf_eval=0 | B0/B1/B2：3 个不同有效 token（4b2752db, 65d462c0, 7d8030c3）；L1/L2 原 token 7e3598ec,62348d5e，锁定后=B0；F0/Frep=B0；G0/Grep=G：token `1664ee80fa0d`，有效行 4603/4608，local_mass=0.5014 | B 0.1899<br>L 2.47e-07<br>F 2.64e-07<br>G 2.29e-07 | B 0.3148<br>L 2.36e-05<br>F 8.99e-06<br>G 1.79e-05 |

补充：表面带 `|SDF|<0.01` 与反射率复跑差（B/L/F/G 同格式）：

| seed | SDF 梯度差（表面带） | SDF 更新差（表面带） | ρ 梯度差 | ρ 更新差 |
|---|---|---|---|---|
| 5181 | B 0.6414 / L 7.71e-07 / F 6.10e-07 / G 1.03e-06 | B 0.5169 / L 2.66e-05 / F 3.62e-05 / G 2.42e-04 | B 0.0789 / L 1.79e-07 / F 1.68e-07 / G 1.68e-07 | B 0.1065 / L 3.33e-07 / F 3.27e-07 / G 3.49e-07 |
| 5182 | B 0.1886 / L 7.36e-07 / F 7.92e-07 / G 5.46e-07 | B 0.4221 / L 1.20e-05 / F 1.98e-05 / G 4.69e-05 | B 0.0694 / L 1.80e-07 / F 1.61e-07 / G 1.46e-07 | B 0.1274 / L 3.78e-07 / F 3.43e-07 / G 3.80e-07 |
| 5183 | B 0.1899 / L 2.42e-07 / F 2.61e-07 / G 2.20e-07 | B 0.4993 / L 8.97e-05 / F 2.75e-05 / G 3.41e-05 | B 0.0868 / L 1.83e-07 / F 1.75e-07 / G 1.72e-07 | B 0.1260 / L 3.57e-07 / F 3.96e-07 / G 3.57e-07 |

跳过原构建/独立重放核对（rel）：

| seed | B0−F0 SDF 梯度 | B0−F0 SDF 更新 | F0−Frep SDF 梯度 | G0−Grep SDF 梯度 |
|---|---|---|---|---|
| 5181 | 8.52e-07 | 3.62e-05 | 6.63e-07 | 1.06e-06 |
| 5182 | 5.22e-07 | 2.88e-06 | 8.42e-07 | 5.73e-07 |
| 5183 | 2.46e-07 | 4.32e-05 | 2.64e-07 | 2.29e-07 |

- 解释：B 的三个独立重建产生不同有效分布 token（seed 的 token 见上），而锁定为 B0 后 L 与跳过构建的 F 均把同一随机采样方向下的 SDF 梯度/参数更新差压到接近零；这支持“原生波动来自构建阶段随机 vMF 分布，而不是渲染/VJP 或优化器的不可消除重放差”。G 的 0/Grep 复跑也把全网格 SDF 梯度差压到零量级。

## 4　表 2：F/G 的平均图偏移、方差比、表面带更新余弦、构建时间与总资源

F 与 G 在 6 个独立种子上偏移（j=0..5 的渲染 seed 与 seed_grad 同时加 65536×j）；表中比值为 G/F，F<1 表示 G 方差更小。`mean rel_L1` 为 RGB 六次均值与 F 均值之间的相对 L1；“配对均值偏移量”为 RUN 定义的 `6‖mean(G−F)‖² / var_trace(G−F)`（≤3 入口）。表面带更新余弦、实际更新方差为首要指标。

| seed | RGB 平均图偏移 mean rel_L1 / 配对均值偏移 | 方差比 G/F（表面带更新 / RGB / ρ 更新） | 表面带更新均值余弦 | 表面带更新配对均值偏移 | 实际构建时间 s（B/L/F/G） |
|---|---|---|---|---|---|
| 5181 | 7.73e-04 / 0.9820 (0.077%) | 0.9855 / 1.0017 / 0.9350 | 0.9075 | 1.035 | B 7.87–14.65<br>L 8.42–13.09<br>F 0.0049–0.0051<br>G 0.2105–0.2142 |
| 5182 | 4.55e-04 / 0.9214 (0.046%) | 0.9668 / 1.0008 / 0.9604 | 0.9177 | 1.082 | B 7.45–13.28<br>L 9.50–28.06<br>F 0.0042–0.0086<br>G 0.2453–0.2558 |
| 5183 | 0.0013 / 0.9908 (0.131%) | 0.9577 / 1.0030 / 0.9227 | 0.9283 | 1.072 | B 7.09–7.57<br>L 6.74–7.02<br>F 0.0050–0.0059<br>G 0.2069–0.3021 |

全部 G/F 方差比（其他指标补充）：

| seed | SDF 梯度 | SDF 更新（全网格） | SDF 更新（表面带） | RGB | ρ 更新 |
|---|---|---|---|---|---|
| 5181 | 0.4385 | 1.0350 | 0.9855 | 1.0017 | 0.9350 |
| 5182 | 0.3500 | 0.9944 | 0.9668 | 1.0008 | 0.9604 |
| 5183 | 1.0480 | 0.9962 | 0.9577 | 1.0030 | 0.9227 |

- 方差改善/退化（正值=G 比 F 方差降低）：表面带更新 / RGB / ρ 更新按种子分别为 1.45%/-0.17%/6.50%；3.32%/-0.08%/3.96%；4.23%/-0.30%/7.73%。表面带更新方差比三个种子均 >0.80（仍需 ≤0.80 才满足方差筛选）；主指标实际下降仅约 1–4%，远低于 20% 门槛。RGB 方差几乎不变，ρ 更新下降约 4–8%；表面带更新余弦 0.908/0.918/0.928（阈值 ≥0.90），表面带配对均值偏移 1.035/1.082/1.072（阈值 ≤3）通过。

- 构建与总资源：57 个独立 job 的进程 `wall_s` 合计 `2169.8 s = 0.603 h`；首个 job 开始至最后结束端到端 `2239.9 s = 0.622 h`（UTC `2026-12-22T05:09:12.167159+00:00` → `2026-12-22T05:46:32.025215+00:00`）。分组构建实际耗时（`build_seconds` 累加）：B 87.374 s、L 72.832 s、F 0.1130 s、G 1.5150 s；分组 job wall 合计分别为 B 432.7 s、L 281.2 s、F 725.4 s、G 730.4 s。阵列合计 arrays.npz 719.75 MiB、proposal.npz 0.11 MiB；工作盘占用 1.34 GiB，结果轻量目录 0.89 MiB；完成后 E 盘剩余 17.84 GiB、D 盘剩余 3.93 GiB。无失败重跑；57/57 job 退出 0。


## 5　G 构造数值核验与工程判定

- G 的 7 个 canonical GL 原点×65,536 方向前向分解误差（`full` 内部 L1）最大 `5.238e-16`；有效行 4603/4603/4603 /4608，local_mass=0.5014/0.5014/0.5014；token 跨三个 u0 都为 `1664ee80fa0d`。GS 方向核 8192 canonical 射线的 GS 输出、ID、valid、keep 指纹与 B 记录一致；F/G 在替换后模型调用计数全为 0，`nerf_eval=0`，GS 查询计数正数。
- G PDF 数值检查（每个种子每发射体）：采样后与框架重求 `pdf_direction` 的相对差 `sample_pdf_rel` 最大值 `0.000e+00`（≤1e−5）；解析密度与采样方向重算 `analytic_rel` 最大 `3.625e-05`；等面积方向 `analytic_uniform_rel` 最大 `1.830e-05`（均 <1%）；最小密度 `4.282e-03` >0。逆密度积分 `0.9679` 仅作辅助检查（Monte Carlo/有限分量，不作无偏性断言）。
- 决策标志（`score519.decisions`）：`native_point_light_calls=True`, `native_field_calls=True`, `guiding_sensitive_seeds=3/3`, `stable_replay_seeds=3/3`, `mean_screen_seeds=3/3`, `variance_screen_seeds=0/3`, `guiding_sensitivity_supported=True`, `recommend_paired_training=False`。

按种子的锁定门槛明细：

| seed | 来源敏感性(influence) | 复跑稳定(≤0.10) | 均值筛选 RGB | 主要方差/余弦筛选 | 表面带更新方差比 |
|---|---|---|---|---|---|
| 5181 | True | True | True | False | 0.9855 |
| 5182 | True | True | True | False | 0.9668 |
| 5183 | True | True | True | False | 0.9577 |

- 对重点问题的数值摘要：原生 `B 重建` 的同种子 SDF 梯度复跑差（B0 对 B1/B2 中位数）按种子为 0.643692, 0.189740, 0.189920；实际 SDF 更新复跑差为 0.374884, 0.232273, 0.314804。原生复跑差大于 0.10 的种子为 3/3。锁定分布（L）与跳过构建（F）后的 SDF 梯度/更新差见上表。题述“88.49%”指 §5.18 单步探针中 HU0 对照重复的 `sdf.repeat=0.884943`（相对首个对照梯度范数的向量差，不是新三 seed 的原生中位数）；§5.19 直接验证同类原生构建波动的来源：B 重建调用 NeRF 点光/GMM 随机聚类并产生不同有效分布 token，而 L/F 固定分布后复跑差降到 10⁻⁶–10⁻⁵ 量级，故来源是原生 vMF 构建随机性及其中 NeRF 点光查询/拟合，不是渲染器或 VJP 的固有复跑随机性。注意不能把 0.884943 解释成最终参数或几何误差百分比。

## 6　结论（严格区分实测、统计、机制与边界）

- **实测**：B/L 原构建确实通过 `SdfNerfactoModel.get_point_lights` 调用 NeRF field（180 次 chunk 级查询、2,949,120 bundle 射线），而 F/G 替换构建段所有 NeRF/model/field 计数均为 0；G 只读 GS 方向核，PDF 采样/重算误差在 1e−5 与 1% 门槛内；G 的 GS 8192-ray 指纹未变。
- **统计/复跑**：同种子 B0/B1/B2 有效分布 token 不同且 SDF 梯度复跑差异明显；锁定为 B0 后 L、跳过构建 F 的梯度/更新差降到零量级；G 相对 F 的表面带更新方差仅下降约 1–4%，未达到锁定 ≤0.80 的工程筛选，`variance_screen_seeds=0/3`；最终锁定的 `decision` 为 `{"guiding_sensitive_seeds": 3, "guiding_sensitivity_supported": true, "mean_screen_seeds": 3, "native_field_calls": true, "native_point_light_calls": true, "recommend_paired_training": false, "stable_replay_seeds": 3, "variance_screen_seeds": 0}`。
- **机制假设与边界**：原生 vMF 的随机聚类/NeRF 点光用于构建训练采样分布；移除后（固定分布或 G）复跑稳定，但这只是 MI 单步、3 个固定 u0、同一 HU 光源的工程筛选，不能证明最终 2319 步画质或完整无 NeRF；本轮不启动 320 步训练，600 条旧分数不作调参/选 checkpoint。
- **进入完整配对重训的建议**：依据预注册 `recommend_paired_training=False`，不满足本轮预注册的完整配对重训建议条件。固定 B0 分布的确定性缓存可作为工程备选（须注明其一次性原构建仍依赖旧 NeRF 模型，不能声称端到端去 NeRF），G 的数值正确性和去 NeRF 构建已证实但方差收益不足；不以本轮单步结果启动 320 步训练或挑超参数。完整明细见 `table519.json`、`scores519.json`、`cost519.json`、`verify519.json` 与 `report_manifest519.json`。

