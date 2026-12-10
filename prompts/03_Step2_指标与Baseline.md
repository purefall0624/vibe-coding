# 03 · Step 2：损失、指标与 Baseline（约 35–50 分钟）

> 参考手册：[Step2](../guide/Step2_目标损失指标与极速Baseline.md)。

```text
现在做 Step 2：确定损失与指标，并跑最便宜的 Baseline。Baseline 的用途是暴露问题，不是追求高分。

# Part A：损失与指标（写成 Markdown，5–8 句）
- 回归：说明 MSE 对应“同方差高斯噪声”假设；根据 Step 1 的偏度/异方差证据，决定是否对 y 做 log1p（评估前必须 expm1 还原到原单位）；离群点多时说明是否改用 MAE/Huber。真实值接近 0 的比例高时，说明不用 MAPE。
- 分类：说明用交叉熵而不是 MSE 的理由（1 句）；根据 Step 1 统计的【训练切分】类别分布决定主指标：
  - 多分类：Accuracy + Macro-F1（不平衡时以 Macro-F1 为主）+ per-class F1；
  - 二分类极度不平衡：PR-AUC + 少数类 F1/Recall/Precision，说明 Accuracy 和 ROC-AUC 为什么会虚高；
  - 只有训练切分本身不平衡时，才把 class_weight 列为待用手段。
- 写出最终的“主指标 1 个 + 次指标 1–3 个”，后面所有对比表都用这一组，不再更换。

# Part B：两个 Baseline
1. 零成本参照：分类猜多数类 / 回归猜 Train 均值 / 时序 Naive（y_{t-1} 或 y_{t-周期}）。
2. 快速可解释 Baseline（任选其一，按任务）：
   - 表格回归：OLS（打印 max|w|）；表格分类：不加权 LogisticRegression（阈值 0.5）；
   - 时序：Ridge（lag + sin/cos 日历特征）或 ARIMA；
   - 图像：冻结预训练骨干（如 ResNet18）+ 线性头，或 3 层小 CNN。在注释里说明它和 Step 3 的 Improved 差在哪几项，确保后面的对比有信息量。
训练类模型要画 Train/Val loss 与主指标曲线。

# Part C：Baseline 结果表 + 诊断
- 表格列：方法 | 关键设置 | Train 主指标 | Val 主指标 | Val 次指标 | 耗时(s)。
- 表下写 2–3 句：Baseline 暴露了哪 2 个具体问题（各带一个数字，例如“Train 0.99 vs Val 0.71，过拟合”“最差 10 类 F1 均值 0.32”）→ 分别准备在 Step 3 用什么方法解决。

# 自查（回复末尾列出结果）
- [ ] 指标在 Val 上计算，Test 未使用；
- [ ] 回归指标已还原到原单位；
- [ ] 零成本参照的分数已列入表格。

做完停下，等我贴输出。
```
