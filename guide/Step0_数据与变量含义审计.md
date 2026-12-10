# Step 0：数据与变量含义审计（动手前前 10 分钟）

> **核心原则**：在写下第一行建模代码之前，必须先搞清楚**“这一行代表什么、错判代价是什么、每一列能用还是不能用、手里算力有多少”**。这一步决定你整场考试有没有走偏方向。

---

## 一、 动手前必答 4 问（思考树）

```text
拿到考题与数据，先过这 4 关：
│
├─ [1] 业务决策与错判代价是什么？
│   ├─ 漏判代价 >> 误判代价（欺诈检测、疾病筛查、故障告警）
│   │   └─ 主指标锁定 PR-AUC / Recall / F1；后续必做代价加权与阈值调优
│   ├─ 误判与漏判代价对称（常规多分类）
│   │   └─ 主指标锁定 Accuracy + Macro-F1（不平衡时以 Macro-F1 为准）
│   └─ 连续数值预报（房价、用电负荷、销量）
│       ├─ 极端大误差代价重 ──▶ 主看 RMSE（对大误差平方惩罚）
│       └─ 看重平均物理偏差或离群点多 ──▶ 主看 MAE / Huber
│
├─ [2] “一行数据”代表什么粒度？
│   ├─ 独立样本（每行互不影响，如街区房价、独立花卉照片）──▶ 常规表格/图像监督学习
│   ├─ 同一实体的多次观测（含 user_id / patient_id / device_id）
│   │   ├─ 任务是判断“未见新实体” ──▶ 必须按实体整组留出（Group Split）
│   │   └─ 任务是利用“单实体历史轨迹” ──▶ 按实体分组构造序列（适用 GRU/LSTM）
│   ├─ 全局时间流（有 Timestamp，但无实体 ID）
│   │   ├─ 相邻两行属不同陌生个体（如无卡号交易表）──▶ 【严禁强上 GRU！】提取周期特征用表格/MLP
│   │   └─ 单一系统的连续监测（如城市用电/单车）──▶ 真正时间序列（适用滞后特征 / ARIMA / GRU）
│   └─ 图像网格 ──▶ 保留局部空间结构，适用 CNN 归纳偏置
│
├─ [3] 逐列做“变量角色审计”（画一张变量字典表）
│   ├─ 预测目标列（Target）──▶ 看类型：连续 / 二分类 / 多分类 / 有序等级
│   ├─ 致命泄漏列（事后才知道，或几列相加直接等于目标 y）──▶ 立刻删除并记录为高分证据！
│   ├─ 纯索引/流水号列（如 instant, id）──▶ 删除，防止模型死记行号
│   ├─ 高度冗余列（两列相关系数 |r| > 0.95）──▶ 删其一，或留作对比 L2/L1 正则的素材
│   ├─ 脱敏黑盒列（如 PCA 匿名列 V1–V28）──▶ 绝不凭猜测乱删！一切增删靠验证集消融说话
│   └─ 缺失值列 ──▶ 先想“缺失本身是不是一种业务状态？”（如“无泳池”填 'None' 而非删行）
│
└─ [4] 算力环境检测：torch.cuda.is_available()
    ├─ True（GPU）──▶ 可做轻量骨干渐进解冻微调 + AMP 混合精度
    └─ False（CPU）──▶ 立刻锁定低算力高分路线：传统 ML / 轻量 MLP / 1 层 GRU / 预训练冻结提特征+轻量头
```

---

## 二、 Step 0 必跑体检代码模板（直接复制到 Colab 第 1 个代码格）

```python
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 表格/时序通用体检（图像题改为扫描路径、类别数、高宽与通道 mode）
def quick_audit(df, target_col):
    print(f"Shape: {df.shape} | Exact duplicates: {df.duplicated().sum()}")
    miss = df.isna().sum()
    print("\nMissing columns:\n", miss[miss > 0] if (miss > 0).any() else "None")
    print("\nDtypes:\n", df.dtypes.value_counts())
    if pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > 15:
        print(f"\nTarget (Regression) -> min={df[target_col].min()}, max={df[target_col].max()}, skew={df[target_col].skew():.2f}")
    else:
        vc = df[target_col].value_counts()
        print(f"\nTarget (Classification, K={len(vc)}) -> max/min ratio={vc.max()/vc.min():.2f}")
        print(vc.head(10))
```

---

## 三、 给 AI 的开场定调 Prompt（保证对话记录拿高分）

```text
我正在 Google Colab 上完成一道 2 小时机器学习/深度学习实验题（当前算力：[CPU / GPU]）。
数据概况：[名称、行数/图数、目标列、我已观察到的关键列含义如 Time/ID/类别不平衡]。

请严格遵守以下规范，不要一次性输出整个 notebook，我们分步做：
1. 先帮我做 Step 0–1：数据清洗（查重、查缺失、查疑似泄漏列）、合规切分验证（无重叠、时序禁 shuffle）、以及核心 EDA 可视化；
2. 所有预处理（Scaler/填充/重采样）只能 fit 在 Train 上，Test 集只在最后评估一次；
3. 模型选型必须匹配当前算力，先跑快速 Baseline 暴露问题，再基于证据做改进；
4. 每画完一张图或跑完一张表，都给出简短的「观察结论 -> 下一步动作」。
```

---

## 四、 报告开篇的专业叙述规范（正面写作准则）

在 Notebook 的首个 Markdown 章节中，应避免堆砌零散术语，按照**“业务背景 → 变量字典 → 指标定义”**三段式清晰叙述：
1. **交代决策场景与误差代价**：用 2–3 句自然语言说明预测结果最终服务于什么现实决策（如调度、风控、诊断），以及高估/低估、误报/漏报各自带来什么后果；
2. **呈现完整变量字典表**：在清洗任何列之前，用表格逐列说明每个字段的业务含义、单位/取值范围与初步角色判断（特征 / 目标 / 时间戳 / 实体 ID / 疑似泄漏列），确保读者无需翻看原始文档即可读懂数据；
3. **直观解释评估指标含义**：用业务单位解释所选指标（例如“MAE 表示平均每小时偏差多少辆车；RMSE 对高峰大误差施加平方惩罚；PR-AUC 衡量极度不平衡下查准率与查全率的综合平衡”），并说明为何放弃不匹配的指标。

## 五、 Step 0 完成自检清单
- [ ] 是否清晰叙述了业务背景、全部变量含义与核心指标定义？
- [ ] 是否明确写清了一行数据的业务粒度（有无实体 ID？有无时间戳？）
- [ ] 是否检查并处理了精确重复行、纯索引列、疑似目标泄漏列？
- [ ] 是否检测了 `cuda` 设备并据此定下了 2 小时内跑得完的算力上限？
