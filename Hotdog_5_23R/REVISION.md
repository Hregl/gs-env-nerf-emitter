# §5.23 工程适配修订 R1

原因：首次按原包锁定（plan523.json SHA256 `7a9b52f127d3c2fbfe3227b84fd1e214902e77e45790137e9c3521796d039eb9`）
在四帧先导的第一次 `C/O` 路径钩子处失败：`ValueError: ('strategy vs foreground', 16777216)`。
诊断确认 Dr.Jit 数组不支持逐元素 Python `==` / `!=`（退化为标量对象比较），原写法
`self._strategy==4` 与 `miss!=alt` 均不是逐元素掩码；改为 `dr.eq(self._strategy, mi.Float(4.0))`
和 `dr.neq(miss, alt)` 后，同一原生渲染上两标签零失配。同步为 CPU mock `dr` 补充 eq/neq。

仅工程适配：未改变实验设计、条件、采样、统计、判据或任何模型/数据。原目录 Hotdog_5_23
保持不变；失败先导结果保留在 results/hotdog_near_523_failed_attempt1，工作目录保留在
E:/projPaperNew_523_failed_attempt1。本修订另锁新计划并使用新工作目录。

旧哈希：
- native523.py 70acbe73c306106587b90011e6cd0271773375b3b2c7f12e54401b81fa80988d
- test523.py b80711e2579b568491d058a9976b7cc9362598e069478a60dc283f46051e27a3
新哈希见 SHA256SUMS.txt。
