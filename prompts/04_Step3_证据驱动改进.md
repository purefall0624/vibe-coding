# 04 · Step 3：证据驱动改进与模型选型（约 50–80 分钟）

> 参考手册：[Step3](../guide/Step3_证据驱动改进与模型选型.md)、[决策树 Tree 3–4](../guide/li_exam_decision_tree.md)。

```text
现在做 Step 3：针对 Step 2 暴露的问题做改进。每一项改进都必须能回答：它修的是哪个已观察到的问题？为什么选它而不选另一个常见方案？

# Part A：先给我一个改进计划表，等我确认后再写代码
列为：要解决的问题（引用 Step 1/2 的数字）| 选用方法 | 放弃的替代方案及原因 | 预期影响的指标 | 预计耗时。
规则：
- 至少 3 项改进（如果题目要求“至少 3 种技术”，逐项对应到题目列出的技术类别）。
- 方案必须在剩余时间内跑完；GPU 不可用时按 CPU 路线（冻结骨干提特征 + 轻量头 / 传统模型 / 1 层 GRU）。
- 常用对照（按任务选）：
  - 表格：Ridge vs Lasso（正则强度用对数网格扫描）；MLP（Linear→BN→ReLU→Dropout，回归输出层不加激活）或 HistGBDT。
  - 时序：单向 GRU（clip_grad_norm_=1.0）或树模型（有上升趋势时预测季节差分）；不用双向 RNN；小样本不用 Transformer。
  - 图像：RandomResizedCrop / ColorJitter / RandomErasing 等增强（按 Step 1 观察到的尺度、光照、背景问题选）；冻结 → 解冻顶层 + 差异化学习率；Label Smoothing；Cosine 学习率；TTA。
  - 不平衡二分类：class_weight → 概率校准（Platt / Temperature，在 Val 或 OOF 上拟合）→ 阈值选择（最大化 F1，或在 Recall 下限约束下最大化 Precision）。

# Part B：实现（我确认计划后）
- 每项改进单独一个单元格或可开关的参数，方便做消融。
- 训练过程画 Train/Val loss 与主指标曲线，并保存 Val 上最优的 checkpoint（早停只看 Val）。
- 做一个消融表：Baseline → +改进1 → +改进2 → +改进3（或逐项去掉），列为：配置 | Val 主指标 | Val 次指标 | 耗时(s) | 相对上一行变化。

# Part C：看曲线与结果后的判断（写进 Markdown）
- 对每条曲线写 2–3 句诊断：过拟合（Train 好、Val 回落）/ 欠拟合（两者都差）/ 震荡或 NaN / Val 高于 Train（检查是否因强增强或 Dropout，否则回查泄漏）。
- 若某项改进让 Val 指标下降：先排查 bug（eval 模式、预处理是否一致、还原、学习率），确认无误后保留这个负结果，写清“假设 → 结果（带数字）→ 原因分析 → 不采用”。
- 最后用 2–3 句说明最终选定的配置，以及为什么这些架构和超参适合本数据集（引用 Step 1 的数据特点）。

全程不碰 Test。做完停下，等我贴输出。
```
