# §5.24 工程适配修订 R1

基线 `81c3cf6a0b014b52e149fadea067c82606f979f2`。原包 `Hotdog_5_24` 锁定计划
`ac97ec62e02fa20321414dc266e71dd66acf4fe9abbd180b5ca4c2615dcc65bc` 的四帧先导通过
（249 批、探针最大 3.53e-6、历史复现 2.46e-11 dB、neural_calls=0），随后 `fit123`
在第 6 帧附近因 host `MemoryError: Unable to allocate 192 MiB` 失败（exit 1，wall 365.0 s）。

定位：`p.opt[SDF]` 是 Mitsuba AD 优化器持有的 device tensor；每次
`np.asarray(p.opt[SDF], dtype='f4')` 都额外保留 64 MiB host 内存（实测 5 次调用
RSS 2626→2966 MiB 线性增长）。原 `put()` 每次材质替换都完整复制并哈希 SDF 与 ALB，
32 帧拟合累计增长触发内存耗尽。对 device tensor 分块（16 个 z 切片）流式计算
与 `audit521.sig` 完全相同的 SHA256（实测分块摘要与原 sig 前缀一致，RSS 稳定）。

修订：仅将 `native524.py` 中重复的 `sig(array(ALB))` / `sig(array(SDF))` 校验替换为
`tensor_sig(ALB)` / `tensor_sig(SDF)`（相同 SHA256，覆盖全部 256^3x3 / 256^3x1 字节）；
`rho` 与 `Grid` 构造仍需的一次性 `array()` 保留。未改实验设计、条件、抽样、
统计、判据、模型或任何光源/几何/材质数值。原 `Hotdog_5_24` 保持不变。

失败现场保存在 `results/hotdog_material_524_failed_attempt1` 与
`E:/projPaperNew_524_failed_attempt1`；新计划使用全新工作/结果路径重新锁定。
旧哈希：
- native524.py da089edfa0d932a8854a39f3e108e6dbdcb5d78c21ef69ada1634bd0ca84dc21
新哈希见 SHA256SUMS.txt。
