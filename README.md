# 监督学习与序列模型（L01–L02）考场手册：通用流程 + 3 个非图像演练（`vibe/`）

> **考场铁律：动手写任何模型前，第 0 步永远是“读懂数据与每个变量的业务含义”**——只有先搞清楚每一列是什么（实体 ID？时间戳？目标？目标的拆分泄漏列？脱敏特征？），你才能正确决定切分方式、删哪一列、怎么预处理。

> [!NOTE]
> 仓库只跟踪 Markdown：下文提到的 `*.ipynb` 与 `data/*.csv` 被 `.gitignore` 排除，需要本地自备（链接在 GitHub 上是打不开的）。
>
> **guide/ 里的文档是给人看的参考手册，不是直接给 AI 的 Prompt。** 要让 AI 干活，请用 [prompts/](prompts/README.md) 里的模板（系统规则 + Step 0–5 分步 Prompt + 代码审核 Prompt）。

## Prompt 模板（给 AI 用）

- [prompts/README.md](prompts/README.md) — 使用顺序、占位符说明、Oxford Flowers 102 完整示例

## 考场标准 6 步流程（每一步均有独立详尽手册）

- **工具速成**：[Colab_零基础考场速成指南.md](guide/Colab_零基础考场速成指南.md) — Google Colab 界面操作、4 种数据导入方式（`kagglehub`/`torchvision`/`wget`/Drive）、预训练权重下载与新手 5 大避坑
- **全分支决策树**：[li_exam_decision_tree.md](guide/li_exam_decision_tree.md) — 2 小时全流程 Tree 0–Tree 6 细粒度操作分支与考场应急树
- **总览思考树**：[HIGH_LEVEL_SUMMARY.md](HIGH_LEVEL_SUMMARY.md)（Thinking Before Doing 6 层决策树 + 全工具箱 + 7 大考题预测 + Kaggle 闭环范本）
- **Step 0**：[Step0_数据与变量含义审计.md](guide/Step0_数据与变量含义审计.md) — 样本粒度、错判代价、变量角色审计、开场 Prompt 与体检代码
- **Step 1**：[Step1_切分防泄漏与深度EDA.md](guide/Step1_切分防泄漏与深度EDA.md) — 切分红线、6 大防泄漏边界、KS/PSI/卡方/MI/VIF/对抗验证与三大题型 EDA 图
- **Step 2**：[Step2_目标损失指标与极速Baseline.md](guide/Step2_目标损失指标与极速Baseline.md) — MSE 高斯推导、`log1p` 原理、不平衡指标陷阱与防傻基线设计
- **Step 3**：[Step3_证据驱动改进与模型选型.md](guide/Step3_证据驱动改进与模型选型.md) — 表格/时序/图像升级树、概率校准与 OOF 阈值调优、训练曲线看病开药表
- **Step 4**：[Step4_误差分析可解释性与失败案例.md](guide/Step4_误差分析可解释性与失败案例.md) — Test 集终评规范、照妖镜诊断图、Top-3 失败样本抽取代码与三段式解剖
- **Step 5**：[Step5_四维深度讨论与考场应急终检.md](guide/Step5_四维深度讨论与考场应急终检.md) — 4 维讨论高分模板、AI 抓包清单、负结果写法、突发应急救援树与终检 Checklist

---

## 3 份数据集的变量字典与角色说明

### 1. 信用卡欺诈检测 — `data/creditcard_fraud.csv`（284,807 行，31 列）
- **Notebook**：[01_imbalanced_fraud_classification.ipynb](01_imbalanced_fraud_classification.ipynb)
- **一行代表什么**：欧洲持卡人 2 天（48 小时）内的**单笔信用卡交易**（注意：**没有 `user_id` 列**，无法按人聚合，只能单笔分类 + 按 `Time` 切分防连环盗刷泄漏）。

| 变量名 | 中文含义 | 角色与建模注意 |
| :--- | :--- | :--- |
| `Time` | 距离数据集中第一笔交易经过的**秒数**（0 ~ 172,792 秒，共 48 小时） | **切分依据**（按时间顺序切 60/20/20，不直接喂给线性分类器，防死记具体时刻） |
| `V1` ~ `V28` | 银行因隐私脱敏、对原始交易信息做 **PCA 降维后的 28 个主成分数值** | **核心输入特征**（已近似正交；但对抗验证发现 `V12/V11/V3` 存在明显昼夜漂移） |
| `Amount` | 该笔交易的**消费金额**（欧元，最小 0，最大 25,691） | **输入特征（严重右偏 `skew=16.98`）** → 必须 `np.log1p(Amount)` 再 `StandardScaler` |
| `Class` | 是否为欺诈交易（`0` = 正常，`1` = 欺诈） | **预测目标（二分类，正例仅 `0.17%`）** → 锁定 PR-AUC / Fraud-F1，禁用纯 Accuracy |

---

### 2. 加州房价预测 — `data/california_housing.csv`（20,640 行，10 列）
- **Notebook**：[02_housing_regression_regularization.ipynb](02_housing_regression_regularization.ipynb)
- **一行代表什么**：加州人口普查中的**一个居住街区（Block Group）**，不含时间戳，各街区独立。

| 变量名 | 中文含义 | 角色与建模注意 |
| :--- | :--- | :--- |
| `longitude` | 街区经度（越西越靠海） | **输入特征**（与 `latitude` 强负相关 `r=-0.92`，含强非线性空间规律） |
| `latitude` | 街区纬度（越北/越靠湾区房价差异大） | **输入特征** |
| `housing_median_age` | 该街区房屋的**房龄中位数**（年） | **输入特征** |
| `total_rooms` | 该街区所有房屋的**房间总数** | **输入特征（右偏 + 与 households 共线性 `r=0.92`）** → 需 `np.log1p` 压长尾 |
| `total_bedrooms` | 该街区所有房屋的**卧室总数** | **输入特征（含 207 个缺失值！且与 households `r=0.98`）** → Train 中位数填充 + `log1p` |
| `population` | 该街区**总人口数** | **输入特征（右偏 + 强共线性）** → `np.log1p` |
| `households` | 该街区**总户数** | **输入特征（右偏 + 强共线性）** → `np.log1p` |
| `median_income` | 该街区住户的**收入中位数**（单位：万美元） | **最强预测特征**（与房价正相关最高） |
| `ocean_proximity` | 距海远近类别（如 `INLAND`, `<1H OCEAN`, `NEAR BAY`） | **类别特征** → One-Hot 编码（以 Train 列对齐） |
| `median_house_value` | 该街区房屋的**房价中位数**（美元） | **预测目标（右偏 `skew=0.98` + 4.8% 截断在 $500,001）** → `np.log1p` 训练、`np.expm1` 还原 |

---

### 3. 每小时共享单车需求预测 — `data/hour.csv`（17,379 行，17 列）
- **Notebook**：[03_timeseries_hourly_forecasting.ipynb](03_timeseries_hourly_forecasting.ipynb)
- **一行代表什么**：华盛顿特区 2011–2012 年**每一个小时**的租车总数与气象记录（连续时间序列，中间缺失 165 个小时需 `asfreq('h').ffill()` 补齐）。

| 变量名 | 中文含义 | 角色与建模注意 |
| :--- | :--- | :--- |
| `instant` | 原始行号索引（1 ~ 17379） | **无用索引列** → 删掉 |
| `dteday` | 日期（如 `2011-01-01`） | 与 `hr` 合并构造精确时间戳索引 `timestamp`（用于严格时间切分） |
| `season` | 季节（1=春, 2=夏, 3=秋, 4=冬） | 时间辅助特征 |
| `yr` | 年份（0=2011, 1=2012） | 注意：2012 年整体需求高于 2011 年（存在向上趋势漂移） |
| `mnth` | 月份（1 ~ 12） | 时间特征 |
| `hr` | 小时（0 ~ 23） | **核心周期特征** → 转为 `sin/cos` 周期三角编码（让 23 点与 0 点相邻） |
| `holiday` | 是否法定节假日（0/1） | 外部事件特征 |
| `weekday` | 星期几（0 ~ 6） | **周期特征** → 转为 `sin/cos` 编码 |
| `workingday` | 是否工作日（非周末且非节假日，0/1） | 决定早 8 点/晚 6 点通勤双峰是否出现 |
| `weathersit` | 天气等级（1=晴, 2=阴雾, 3=小雨雪, 4=暴雨雪） | 强外部驱动（Top-3 错例常见于 `weathersit=3` 暴雨） |
| `temp` | 归一化实际气温 | 核心气象特征 |
| `atemp` | 归一化体感温度 | **高度冗余列**（与 `temp` 相关系数 `r=0.9877`）→ 删掉 |
| `hum` | 归一化空气湿度 | 气象特征 |
| `windspeed` | 归一化风速 | 气象特征 |
| `casual` | 当小时**非注册临时用户**租车数 | **🚨 致命目标泄漏列！** `casual + registered == cnt`，**必须删掉！** |
| `registered` | 当小时**注册会员**租车数 | **🚨 致命目标泄漏列！** `casual + registered == cnt`，**必须删掉！** |
| `cnt` | 当小时**总租车数**（目标） | **预测目标**（由此构造防泄漏的 `lag_1 / lag_24 / lag_168` 与 `lookback=24` 序列） |
