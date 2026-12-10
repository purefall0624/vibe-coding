# 示例 · Oxford Flowers 102（已填好的 00 系统规则开头）

> 对应作业 PDF《AI-Assisted Coding Assignment: Fine-Grained Image Classification》。把下面的“任务背景”替换进 `00_系统规则` 的同名部分即可；其余部分不用改。

```text
# 任务背景（由我填写）
- 题目要求：用 AI 编程助手在 Google Colab 上完成 Oxford Flowers 102 细粒度图像分类。Notebook 必须包含：
  (1) 数据加载、切分核验、类别分布检查；
  (2) 至少一个简单 baseline 与 AI 协助探索出的 improved pipeline 的对比；
  (3) 说明所选架构和超参为什么适合本数据集；
  (4) 定量评估：accuracy、macro-F1、per-class 或混淆矩阵误差分析；
  (5) 至少使用以下 4 类技术中的 3 类：预处理与增强（可变分辨率、类别不平衡）/ 迁移学习或微调 / 训练与正则（学习率调度、label smoothing、class weighting、dropout）/ 可解释性与误差分析（Grad-CAM、错例检查）；
  (6) Method Discussion：Advantages / Limitations / Generalization / AI-Agent Reflection。
  最终输出必须显示：切分与类别不平衡摘要、Train/Val loss 与 accuracy 曲线、最终 test accuracy 与 macro-F1、包含至少 3 个错例的样例预测及简要分析、完整 Method Discussion。
  不得硬编码测试标签、不得把 val/test 泄漏进训练、不得挑选结果。
- 数据：Oxford Flowers 102，8,189 张图，102 类，每类 40–258 张。来源：https://www.kaggle.com/datasets/waseemalastal/the-oxford-flowers-102-dataset（也可用 torchvision.datasets.Flowers102）。
- 我已知的数据特点：
  · torchvision 官方切分为 train 1020 / val 1020 / test 6149，train 和 val 每类各 10 张（均衡），不均衡主要在 test。若用 Kaggle 版本，以实际目录统计为准。
  · 分辨率和长宽比不一；类间差异细微；背景（叶子、土壤）杂乱；尺度、姿态、光照变化大。
- 算力：【CPU / T4 GPU】　总时限：【120】分钟，现在已用【0】分钟
- 报告语言：English
- 评分重点：方法探索与论证是否有意义；批判性分析的深度（优势、局限、泛化、失败案例）；AI 协作过程的真实性（对话记录与验证笔记）。
```

## 针对本题的额外提醒（可在相应 Step 追加给 AI）

| 时机 | 追加一句 | 原因 |
| :--- | :--- | :--- |
| Step 0 | “请分别统计 train/val/test 每类数量，确认官方 train 是否每类 10 张。” | 决定 class weight 有没有意义，避免 AI 把它当成改进 |
| Step 1 | “Val 每类只有 10 张，请说明它作为早停与选模依据的噪声有多大（例如 1 张图 = 该类 10% 的 Recall）。” | 这是 Limitations 中有依据的一条 |
| Step 2 | “Baseline 用冻结 ResNet18 + 线性头；Improved 至少比它多出增强、微调、正则中的 2 项。” | 保证 baseline 和 improved 有可比的差距 |
| Step 3 | “不要在训练中使用 val 做增强或合并训练；如需更多训练数据，先问我。” | 防止 train+val 合并后失去选模依据 |
| Step 4 | “Grad-CAM 至少展示 3 个错例，并说明高亮落在花还是背景。” | 直接支撑 Generalization 中关于背景的讨论 |
| Step 5 | “Generalization 需要讨论不在 102 类里的花：闭集分类器会高置信度归入已知类。” | 题目明确要求讨论分布外花卉 |
