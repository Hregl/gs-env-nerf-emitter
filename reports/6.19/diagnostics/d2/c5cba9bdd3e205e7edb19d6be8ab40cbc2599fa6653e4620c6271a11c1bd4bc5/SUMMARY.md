# Hotdog §6.19-D2　0098 复现

工程类别 `raw_repeat_variation`。原 §6.19 仍中止，outcome 为空。

N 为原生 2027，S 为 2027 自身重装，T 为 123 宿主加载 2027 网格。各两次冷启动。下表为 0098 第二次抽样，差值取本次减历史。

| 作业 | 对 §6.18 ΔPSNR | 对 §6.19 ΔPSNR | 与 §6.18 前景相同 | 与 §6.19 前景相同 | 同种子原图相同 | 同输入再降噪相同 |
|---|---:|---:|---|---|---|---|
| N1 | -0.0004903641347 | +0 | False | True | False | True |
| T1 | -0.0004903641347 | +0 | False | True | False | True |
| S1 | +0 | +0.0004903641347 | True | False | False | True |
| S2 | -0.0004903641347 | +0 | False | True | False | True |
| T2 | -0.0004903641347 | +0 | False | True | False | True |
| N2 | -0.0004903641347 | +0 | False | True | False | True |

各层按全图逐位比较，fg 按降噪前景比较。0 和 1 为原抽样，R 为重复第二次抽样。

| 抽样 | 四个批次 | 降噪前 | 降噪后 | 降噪后前景 |
|---|---|---|---|---|
| 0 | within_arm_variation | within_arm_variation | uniform | uniform |
| 1 | within_arm_variation | within_arm_variation | within_arm_variation | within_arm_variation |
| R | within_arm_variation | within_arm_variation | within_arm_variation | within_arm_variation |

6 个进程对同一份 N1 原始输入共得到 1 种降噪结果。相同原图出现不同降噪输出的输入组数为 0。
批次或渲染结果存在差异的相机和抽样为 0004_0, 0004_1, 0000_0, 0000_1, 0006_0, 0006_1, 0012_0, 0012_1, 0018_0, 0018_1, 0024_0, 0024_1, 0030_0, 0030_1, 0036_0, 0036_1, 0042_0, 0042_1, 0048_0, 0048_1, 0050_0, 0050_1, 0056_0, 0056_1, 0062_0, 0062_1, 0068_0, 0068_1, 0074_0, 0074_1, 0080_0, 0080_1, 0086_0, 0086_1, 0092_0, 0092_1, 0098_0, 0098_1。
本轮 234 张 256 spp、936 个 64 spp 批次、246 次 OptiX。worker 合计 637.36 秒，PyTorch 分配峰值 2.596 GiB。
历史两轮缺少降噪前图。上述分层仅定位本次差异，不能直接给出历史因果归属，也不授权恢复原实验。
