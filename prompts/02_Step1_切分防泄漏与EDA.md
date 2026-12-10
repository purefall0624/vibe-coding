# 02 · Step 1：切分、防泄漏与 EDA（约 10–35 分钟）

> 参考手册：[Step1](../guide/Step1_切分防泄漏与深度EDA.md)、[决策树 Tree 1–2](../guide/li_exam_decision_tree.md)。

```text
现在做 Step 1：切分、防泄漏与 EDA。请基于 Step 0 已确定的切分方式和变量角色继续。

# Part A：切分（先做，EDA 在切分之后）
按下面规则选一种，并在代码注释里写明选择理由：
- 官方已给 train/val/test → 直接沿用，assert 三者无重叠。
- 有时间戳 → 按时间顺序切 Train < Val < Test，禁止 shuffle；打印每段的起止时间。
  若时间跨度很短或 Val 正例 < 50：说明问题，给出备选（整周期切分 / 训练期内 TimeSeriesSplit 多折），由我决定。
- 有实体 ID 且要预测新实体 → GroupShuffleSplit / StratifiedGroupKFold，assert 各 split 实体无交集。
- 独立样本 → 分类用 stratify=y，回归可对 y 分箱后分层。
输出一张切分摘要表：split | 样本数 | 时间范围或实体数 | 目标分布（正例率 / 各类计数 / y 均值）。

# Part B：预处理管线（只定义，不 fit 到 Val/Test）
用 sklearn Pipeline / ColumnTransformer（表格）或 transforms（图像）写清楚：删哪些列、怎么填缺失、怎么编码、怎么缩放、是否对 y 做 log1p。所有 fit 只用 Train。

# Part C：EDA（只在 Train 上看 y；每张图都要能导出一个决定）
按任务类型选做，不要为了凑数量画图：
- 共通：目标分布图；缺失与重复处理结果；特征间相关热力图（阈值：|r|>0.95 近似重复删其一；0.85–0.95 或 VIF>10 记为共线性留给正则处理；与 y 的 |r|>0.95 核查泄漏）。
- 表格：数值特征偏度表（skew>1 的列考虑 log1p）；互信息 vs Pearson（MI 高但 r 低 → 需要非线性模型）；关键类别特征的分组目标均值 + 卡方检验（分类任务）。
- 时序：全时段曲线并标出切分线；局部 7 天放大图；ACF(lags≥2×主周期)；ADF 检验；按小时/工作日分组曲线。
- 图像：各 split 类别分布柱状图（train/val/test 分开）；宽高散点图；每类抽样网格（至少 4 类 × 4 张，挑选最相似的类放在一起）。
- 跨期漂移（有时间戳时）：Train vs Val 的对抗验证 AUC + Top-5 漂移特征的 PSI 与 KDE 对比。AUC>0.75 时不要直接删列，标记为“Step 3 做单列消融”。

# 每张图/表下的文字（写进 Markdown）
2–4 句，顺序固定：具体数值或形态 → 说明了什么数据机制 → 因此在后续做什么（引用具体步骤，例如“Step 3 采用 RandomResizedCrop”）。

# 本步收尾：写一个「EDA 结论 → 建模决策」表
列为：发现（带数字）| 证据（图/检验名）| 决策 | 在哪一步执行。至少 4 行，每一行都要对应到后面的具体动作。

做完停下，等我贴输出。
```
