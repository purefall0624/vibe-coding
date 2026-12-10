# ML/DL 全分支思考与实战决策树手册

> [!TIP]
> 本手册面向限时 2 小时的 Google Colab 开放式建模任务。先通读开篇的**「常见做法与优劣势总览」**建立全局选型直觉，再顺着 **Tree 0 → Tree 6** 逐层推进：遇到任何数据异常、曲线异动或算力受限，直接按对应叶子节点执行操作与分析。

---

## 开篇导览：常见建模路线与优劣势全景表

在进入细粒度分支前，先明确各类常见方法“擅长什么、怕什么、什么时候必须果断放弃”：

| 方法 / 网络家族 | 常见应用场景 | 核心优势 | 核心短板 / 禁用边界 | 典型算力 (CPU) |
| :--- | :--- | :--- | :--- | :---: |
| **线性模型（OLS / Ridge L2 / Lasso L1 / Logistic）** | 极速基线、高维共线性回归、可解释二/多分类 | 速度快、数学透明、L2 稳权重、L1 自动稀疏选特征、天然支持线性外推 | 仅限线性边界，抓不住复杂非线性交互；正交特征（如 PCA）强行 L1 归零会伤精度 | `< 1s` |
| **随机森林（Random Forest）** | 表格非线性对照、中等规模回归/分类 | 多棵树并联抗噪声稳健、无需特征缩放、对离群点相对不敏感 | **无法外推超出训练集范围的趋势**；高维稀疏特征不如线性/深度模型 | `1–5s` |
| **GBDT（XGBoost / LightGBM / HistGBDT）** | 表格与表格化时序主力模型 | 串联接力拟合残差，非线性精度极高、特征交互能力强、速度极快 | **同样无法外推超出训练集最大值**（趋势时序必配周差分 $\Delta y = y_t - y_{t-168}$） | `0.5–5s` |
| **MLP（多层感知机 + ReLU）** | 表格非线性交互、无 `user_id` 交易分类、图像冻结特征分类头 | 通用非线性逼近、线性输出层可外推、配合 `Dropout/AdamW` 泛化稳 | 对未缩放或极端右偏输入极敏感（需 `log1p + StandardScaler`）；图像不可直接拉直像素 | `3–25s` |
| **CNN / 预训练迁移学习** | 细粒度图像分类、医疗/工业视觉识别 | 局部感受野与参数共享匹配空间平移不变性；预训练小样本迁移极强 | 易学到背景捷径（需 `RandomErasing` + Grad-CAM）；CPU 上全量微调极慢（应先冻结提特征） | `CPU 2–5m` / `GPU 30s` |
| **ARIMA / SARIMA** | 单变量、差分后呈线性滞后的时间序列 | 差分项 $I$ 原生支持非平稳趋势外推；残差自相关诊断清晰 | 难融合大量非线性外部协变量；长期外推易受趋势假设拖偏 | `1–10s` |
| **单向 GRU / LSTM（含 Covariate Fusion）** | 单实体连续时间序列（电力、交通、气象）；双向 BiGRU 仅限整段文本/传感器分类 | 门控机制缓解长序列梯度消失；输出层无界可外推；融合目标已知日历与 `lag_168` 可精准抬起尖峰 | **预测未来严禁双向**；必须加 `clip_grad_norm_(1.0)` 防梯度爆炸；无实体 ID 的跨人表禁用 | `15–40s` |
| **Transformer / Self-Attention** | 大样本长序列、跨步长全局依赖建模 | 全局并行交互、大样本容量上限高 | **小样本自由度过高极易过拟合**；缺位置编码丢失顺序；显存随长度平方增长 | `CPU 慢` / `GPU 1–3m` |
| **常见后处理与抗漂移手段** | 极度不平衡分类、跨期水平偏移 | **概率校准（Platt/Temp）+ OOF 阈值调优**解耦概率与边界；**周差分 / RevIN / 滚动重训**抗水平漂移 | 严禁在小验证集（正例 < 50）上硬搜阈值；严禁盲目删除高漂移核心特征（先单列消融！） | `< 1s` |

---

## 全局总览图（2 小时主流程）

```mermaid
flowchart TD
    S["Tree 0: 开考定调 (算力 + 变量审计 + 数据与任务粒度)"] --> D["Tree 1: 切分与防泄漏 (锁定 Train/Val/Test/OOF + 漂移体检)"]
    D --> E["Tree 2: 全面 EDA 体检 (全量可视化 + 定量统计检验)"]
    E --> M["Tree 3: 模型阶梯 (快速 Baseline -> 证据驱动 Improved)"]
    M --> T["Tree 4: 训练看病开药 (看 Loss/指标/校准/权重 -> 针对性调优)"]
    T --> A["Tree 5: 误差分析与讨论 (可解释性 + 3错例图 + 二轮闭环 + 4维讨论)"]
    A --> F["终检提交 (Restart & Run All + 导出完整 AI 对话记录)"]
    T -. "突发 OOM / 超时 / 负结果" .-> R["Tree 6: 考场应急救援树"]
    R -. "恢复正轨" .-> A
```

---

## Tree 0：开考第 0 分钟——深度理解任务特点、变量含义与算力判定树

```text
拿到考题 & 打开 Google Colab（先深度理解任务，再动第一行代码）
│
├─ [1] 深度理解任务背景、任务特点与变量字典（一切后续决策的逻辑起点）
│   ├─ 任务背景与决策后果：预测结果服务于什么现实决策？不同方向误差的业务代价是否对称（漏判 vs 误判、低估 vs 高估）？
│   ├─ 任务固有特点剖析：该任务是否具有时间连续性、空间局部性、实体分组性、类别极度稀缺性或物理上下界？
│   ├─ 完整变量名与业务含义解释：整理变量字典表，逐列解释变量名、物理/业务含义、单位与取值范围（用 df.info(), df.dtypes, df.describe(), df.head() 核对）
│   └─ 评估指标与任务对齐：用业务语言解释所选主指标的含义，说明为何它匹配上述任务特点与误差代价
│
├─ [2] 算力环境检测：torch.cuda.is_available()
│   ├─ True（有 T4/L4 GPU）
│   │   ├─ 图像题：预训练轻量骨干（ResNet18 / EfficientNet-B0），先冻结热身，再渐进解冻最后 1–2 个 stage + AMP
│   │   ├─ 时序/文本题：可跑 1–2 层 GRU/BiGRU（epochs=15–30）
│   │   └─ 表格题：优先 CPU 跑 sklearn / HistGBDT，MLP 用 GPU/CPU 皆可
│   └─ False（纯 CPU / GPU 排队）
│       ├─ 图像题【高分生存策略】：
│       │   ├─ Baseline：极简 2–3 层 CNN 或冻结 ResNet18 无正则线性头
│       │   └─ Improved：预训练 ResNet18/EfficientNet-B0 冻结提特征缓存 -> 带 L2/Class Weight 的 Logistic/2层MLP + Label Smoothing + TTA（< 3 分钟）
│       ├─ 时序题：Naive + Ridge/Lasso + 周差分 HistGBDT（< 1s）+ 单向 1 层 Covariate-Fused GRU（~20s）
│       └─ 表格题：OLS / Ridge / Lasso / Logistic / HistGBDT + 轻量 MLP（CPU 完全无压力）
│
├─ [3] 数据形态与粒度判定（先问“一行代表什么”！）
│   ├─ 图像（文件夹 / 路径表 / torchvision） ──▶ 进 Tree 2A & Tree 3A
│   ├─ 连续时间序列（单一系统的连续时间观测） ──▶ 进 Tree 2B & Tree 3B
│   ├─ 整段文本 / 传感器序列分类（整段已给全） ──▶ 进 Tree 2D & Tree 3D（此时 BiGRU 合法！）
│   └─ 表格（独立行样本，或带 Time 但无 user_id 的跨人记录） ──▶ 进 Tree 2C & Tree 3C（无 user_id 严禁强上 GRU！）
│
└─ [4] 目标变量类型判定（决定损失函数与核心指标）
    ├─ 连续数值（回归）
    │   ├─ 损失：MSE（同方差高斯假设）/ MAE 或 Huber（抗厚尾离群点）
    │   └─ 核心指标：RMSE + MAE + R²（真实值近 0 时慎用 MAPE）
    ├─ 二分类（0 / 1）
    │   ├─ 损失：BCEWithLogitsLoss / Logistic NLL（绝不用 MSE）
    │   └─ 核心指标：PR-AUC（极度不平衡首选！）+ 少数类 F1 + Recall/Precision（警惕 Accuracy & ROC-AUC 虚高）
    ├─ 多分类（K ≥ 3，无顺序）
    │   ├─ 损失：CrossEntropyLoss（Softmax + NLL）
    │   └─ 核心指标：Accuracy + Macro-F1（不平衡必看）+ Per-class F1
    └─ 有序等级（如 低/中/高、1–5 星）
        └─ 模型/指标：有序逻辑回归 / 回归取整对照；同时报 Macro-F1 + MAE
```

---

## Tree 1：切分、防泄漏与分布漂移判定树（一票否决红线）

```text
拿到完整数据集
│
├─ [1] 切分方式判定（用“上线那天手里有什么”倒推）
│   ├─ 官方已给标准 train / val / test ──▶ 直接沿用！assert 索引/文件名无重叠
│   ├─ 带时间戳（上线永远用过去测未来，无论回归还是分类）
│   │   ├─ 严禁 shuffle！严禁 KFold(shuffle=True)！
│   │   ├─ Val 也必须按时间排在 Train 后（模拟 Test 漂移，避免造出温室验证集）
│   │   ├─ 常规切分：前 60% Train / 中 20% Val / 后 20% Test + 3 折 TimeSeriesSplit 核验稳定性
│   │   └─ 【短跨度或 Val 正例极少（< 50）】：按整周期切分（如 Day 1 → Day 2），在训练期内做 **K-Block 时间分块 OOF**，用满全部正例做 CV、概率校准与阈值调优，再用完整训练期重训后测 Test！
│   │       └─ ⚠️ 仅限行间无时序依赖（如无 user_id 的单笔交易）；块间留 gap；有 lag 特征的真时序一律用 TimeSeriesSplit（只用过去验未来）
│   ├─ 有实体 ID（patient_id / user_id / building_id），预测未见新实体
│   │   └─ 严禁随机切！必须用 GroupShuffleSplit / StratifiedGroupKFold 按实体整组留出
│   └─ 独立样本（无时间、无实体分组）
│       ├─ 分类：必须 stratify=y 分层切分
│       └─ 回归：常规随机切分
│
├─ [2] 预处理 6 大防泄漏边界（全部仅在 Train 上 fit！）
│   ├─ 标准化（StandardScaler / 图像均值方差）──▶ fit(Train) -> transform(Val/Test)
│   ├─ 缺失填充 ──▶ 表格统计量只从 Train 算；时序缺口用 asfreq + ffill()，严禁 bfill()
│   ├─ 离群点剔除（IQR）──▶ 只删 Train 异常行，Val/Test 原封不动
│   ├─ 特征选择 / PCA / 词表构建 / 目标编码 ──▶ 仅限 Train
│   ├─ 过采样（SMOTE / WeightedRandomSampler）──▶ 仅限 Train，Val/Test 保持真实分布
│   └─ 测试集神圣原则 ──▶ Test 只在最终定稿后评估唯一一次！
│
└─ [3] 隐形泄漏与分布漂移定量体检
    ├─ 精确重复行 / 图像 MD5 查重 ──▶ 剔除重复样本并记录数量
    ├─ 定量漂移检验（PSI / KS 检验 + 对抗验证 Train=0 vs Val=1，不碰真实标签 y）
    │   ├─ Adv AUC ≈ 0.50 且 PSI < 0.10 ──▶ 分布高度一致，本地验证完全可信
    │   └─ Adv AUC > 0.75 或 PSI > 0.25 ──▶ 存在显著分布漂移！
    │       ├─ 切忌为了消漂移而退回随机打乱！
    │       ├─ 打印 Top 漂移特征 + 单特征时间一致性检验（Train 准、Val 反转）
    │       └─ 【必须先做单列消融再决定删留】：删掉后 Val 指标不变/上升才删；若 Val 指标暴跌说明是核心信号，必须保留并靠正则/非线性/校准/滚动重训缓解！
```

---

## Tree 2：系统性观察、可视化与统计检验分支树（每一步操作必有前置证据）

> **核心逻辑**：任何清洗、删列、变换或建模决策都不应凭先验猜测直接执行，而应建立在**系统性全量观察**之上——先通过标准化的可视化与定量统计函数摸清全部变量的分布、关系与潜在机制，再由观察到的客观证据自然推导出下一步处理理由。“全量”指**全部变量**；用到目标 y 的分析只在 Train 上做，Test 的 y 在最终评估前不看。
>
> **相关性阈值统一口径**：特征间 `|r| > 0.95` → 近似重复，删其一；`0.85 < |r| ≤ 0.95` 或 `VIF > 10` → 共线性，用 L2/L1 对比；特征与目标 `|r| > 0.95` → 核查泄漏。对抗验证 `AUC > 0.75` 视为显著漂移。

### 常见观察手段、可视化与具体 Python 函数速查（写进 Notebook Text 说明）

| 观察维度 | 常见可视化手段 | 具体 Python 方法 / 函数名 | 观察到的证据 → 驱动的合理动作 |
| :--- | :--- | :--- | :--- |
| **完整性与脏数据** | 缺失率条形图 | `df.isna().mean()`, `df.duplicated().sum()`, `df.asfreq(freq).isna().sum()` | 确认重复行 → `drop_duplicates()`；确认缺失含义 → 业务填充 / `SimpleImputer` / 时序 `ffill()` |
| **目标与特征分布** | 直方图 + KDE + 箱线图 | `sns.histplot(..., kde=True)`, `sns.boxplot()`, `s.skew()`, `value_counts().plot(kind='bar')` | 右偏/异方差 (`skew > 1`) → `np.log1p`；类别长尾 → `class_weight` + `Macro-F1`/`PR-AUC`；近零值多 → 慎用 MAPE |
| **变量间线性与非线性关系** | 全量相关性热力图 + 散点图 | `df.corr()`, `sns.heatmap()`, `sns.scatterplot()`, `variance_inflation_factor()`, `mutual_info_classif/regression()` | 与目标 `|r| > 0.95` → 核查并剔除事后泄漏列；特征共线性 `|r| > 0.85` / `VIF > 10` → 删冗余或对比 L2/L1；MI 高但 Pearson 低 → 引入非线性模型 |
| **分维度业务规律与显著性** | 分组折线图 / 分组箱线图 | `df.groupby(...).mean().plot()`, `pd.crosstab()`, `scipy.stats.chi2_contingency()` | 卡方 `p < 0.05` 且分组曲线形态显著分化（如工作日双峰 vs 周末单峰、凌晨高发）→ 引入周期编码与交互建模 |
| **时间平稳性与周期结构** | 全时段折线图 + 局部放大图 + ACF/PACF | `df.plot()`, `statsmodels.tsa.stattools.adfuller()`, `statsmodels.graphics.tsaplots.plot_acf()` | `ADF p > 0.05` 或跨年抬升 → 趋势漂移处理（差分 / RevIN）；ACF 在 `lag=24/168` 冒头 → 构造滞后特征与 `lookback ≥ 主周期` |
| **跨期/跨集分布漂移** | KDE 分布对比图 + 特征漂移排序 | `scipy.stats.ks_2samp()`, 自定义 `PSI`, 对抗验证 `LogisticRegression` + `roc_auc_score()` | `PSI > 0.25` 或 `Adv AUC > 0.75` → 单特征时间一致性检验 + 单列消融验证后再决定留删与抗漂移策略 |
| **图像尺度、通道与视觉结构** | 高宽散点图 + 同类多图网格 | `PIL.Image.open().size/.mode`, `plt.scatter(w, h)`, `plt.subplots(3, 4)` | 长宽比跨度大 → `RandomResizedCrop`；非 RGB → `.convert('RGB')`；背景杂乱 → `RandomErasing` + Grad-CAM |

### Tree 2A：图像数据分支
```text
检查图像数据集（全量统计 + 抽样可视化）
├─ [1] 类别分布柱状图（train / val / test 分别画）：
│   ├─ 训练切分本身 max/min > 3 ──▶ CrossEntropyLoss(weight=balanced) / WeightedRandomSampler + 主指标 Macro-F1
│   └─ 训练切分均衡、只有 test 长尾（如 Flowers102 官方切分）──▶ 加权无作用；主指标仍用 Macro-F1，并报告 test 上大类/小类的 F1 差异
├─ [2] 高宽散点图 plt.scatter(w, h) 跨度大？──▶ 禁用直接 Resize 拉伸！Train 用 RandomResizedCrop，Val/Test 用 Resize+CenterCrop
├─ [3] 通道与损坏审计 Image.open(p).mode ──▶ 强制 .convert('RGB') + 过滤损坏图
├─ [4] 样本网格观察光照/角度/背景：
│   ├─ 光照色偏大 ──▶ ColorJitter
│   ├─ 角度多变 ──▶ RandomHorizontalFlip / Rotation（⚠️ 医学左右不对称或数字路标禁用水平翻转！）
│   └─ 背景杂乱/小目标 ──▶ 加 RandomErasing(p=0.25) 防背景作弊 + 后续 Grad-CAM 核查
└─ [5] 每类样本极少（< 100）？──▶ 严禁从头训深层 CNN！用 ImageNet 预训练 + Label Smoothing(0.1) + 差异化 LR
```

### Tree 2B：连续时间序列分支
```text
全面体检（全量相关性热力图 + 目标分布 + 分小时/工作日/天气/年份分组图 + 全时段图 + ACF + ADF）
├─ [1] 泄漏列与共线性审计（全量热力图）──▶ 删目标拆分列（如 casual+registered=cnt）与 |r|>0.98 冗余列
├─ [2] 时间戳连续性 df.asfreq(freq).isna().sum() ──▶ 有缺口用 ffill() 补齐（严禁 bfill）
├─ [3] 平稳性与跨期漂移（年份对比图 / adfuller p > 0.05）
│   ├─ ARIMA 设差分 d=1；树模型有上升趋势必改预测周差分 Δy = y_t - y_{t-168}
│   └─ 深度模型可对比 Direct GRU vs 差分 GRU / RevIN，听验证集反馈选型
├─ [4] 周期性（ACF 在 lag=24 / 168 冒头）──▶ 构造 lag_1/24/168 + shift(1).rolling() + sin/cos 周期编码；GRU lookback ≥ 主周期
├─ [5] 目标近零值占比高（如夜间 ≤ 5）──▶ 声明 MAPE 分母失真，主看 RMSE + MAE
└─ [6] 多步预测未来 H 步 ──▶ 所有滞后与滚动特征必须至少平移 H 步（从 lag_H 起步）
```

### Tree 2C：表格数据分支
```text
全面体检（全量相关性热力图 + VIF + 目标直方图/偏度 + 互信息 MI + 卡方检验）
├─ [1] 与目标 |r| > 0.95 ──▶ 核查业务定义，属事后/拆分泄漏列立刻删除
├─ [2] 特征间共线性 |r| > 0.85 或 VIF > 10 ──▶ 删冗余或用 Ridge(L2)/Lasso(L1) 对比
├─ [3] 目标或计数输入特征严重右偏（skew > 1）──▶ 目标与极端右偏输入均做 np.log1p（防 0 报错且防 MLP+expm1 爆炸），评估前 np.expm1 还原
├─ [4] 分类目标与时间/类别相关性 ──▶ 用卡方检验 chi2_contingency 证实显著性（如凌晨高发 → 提取 hour_sin/cos）
├─ [5] 缺失值审计 ──▶ 判断缺失是否代表“无”（填 'None'）或仅在 Train 上中位数填充
└─ [6] 量纲悬殊 ──▶ 线性/MLP 必做 StandardScaler（树模型不受单调缩放影响）
```

### Tree 2D：整段文本 / 传感器序列分类分支
```text
检查序列长度分布、类别不平衡与词表/通道统计
├─ 词表/Tokenizer/Scaler 严格仅在 Train 上构建（防测试词泄漏）
├─ 序列长度画直方图定截断/Padding 长度（如 P95 分位）
└─ 因整段输入已给全（非预报未来）──▶ 双向 BiGRU / 1D-CNN / 轻量 Attention 均完全合法！
```

---

## Tree 3：模型选型与算力权衡决策树

```text
遵循“防傻基线 → 线性/轻量基线 → 证据驱动升级”，每次选型写清“为什么选 A 且放弃 B”
│
├─ [分支 3A：图像分类]
│   ├─ Baseline：3 层小 CNN 或 冻结 ResNet18 无正则线性头
│   └─ Improved（≥ 3 项技术）：
│       ├─ CPU：冻结预训练骨干提特征缓存 + 正则化 Logistic/2层MLP + Label Smoothing + TTA（Class Weight 仅当训练切分不均衡时才算一项技术）
│       └─ GPU：渐进解冻顶层 + 差异化 LR（骨干 1e-4 / 头 1e-3）+ AMP + RandomErasing/ColorJitter + CosineAnnealingLR + TTA
│
├─ [分支 3B：连续时间序列预测]
│   ├─ 第 0 阶：Naive（lag_1 或 lag_24）
│   ├─ 第 1 阶：ARIMA（单变量）或 Ridge/Lasso（滞后 + 周期特征）+ 3 折 Walk-Forward
│   └─ 第 2 阶（可同台对比）：
│       ├─ 表格树路线：HistGBDT / RandomForest（注意对比直接预测 vs 周差分 Δy = y_t - y_{t-168} 破外推天花板！）
│       ├─ 深度序列路线：单向 1 层 GRU（clip_grad_norm_=1.0，无输出激活）→ 进阶 Covariate-Fused GRU（预测头拼接目标时刻已知日历 + lag_168，精准压低陡峭尖峰误差！）
│       └─ 明确放弃谁：严禁双向 LSTM（偷看未来）；小样本慎用 Transformer（易过拟合）
│
├─ [分支 3C：表格回归 / 分类]
│   ├─ Baseline：OLS（+ Poly-3 演示过拟合权重爆炸）或无加权默认 Logistic（+ Dummy 暴露 Accuracy 陷阱）
│   └─ Improved：
│       ├─ 线性正则对比：Ridge(L2) vs Lasso(L1)（扫描宽范围 α 或 C=1e-4..1.0，看 Val 证据选留，正交特征不迷信 L1）
│       ├─ 非线性升级：MLP（Linear+BN+ReLU+Dropout+AdamW，回归输出无激活）或 HistGBDT
│       └─ 不平衡后处理：class_weight='balanced' / pos_weight -> Platt/Temp 校准 -> Val/OOF 阈值调优 τ*
│
└─ [分支 3D：整段文本 / 传感器序列分类]
    ├─ Baseline：TF-IDF + Logistic / Ridge（文本）或统计摘要特征 + Logistic（传感器）
    └─ Improved：轻量 1D-CNN 或 双向 BiGRU（合法！）+ Attention 权重可视化
```

---

## Tree 4：训练曲线、指标、校准与权重“看病开药”诊断树

```text
跑完一轮训练后，按顺序检查【曲线 → 指标与校准 → 权重】
│
├─ [诊室 1：Train vs Val Loss/Metric 曲线]
│   ├─ 剪刀差（Train 极好、Val 反弹）──▶ 过拟合：调大 L2/Weight Decay、加 Dropout/Label Smoothing/增强、开 Early Stopping
│   ├─ 双高走平（Train/Val 都差）──▶ 欠拟合：降正则、换非线性（MLP/GRU/GBDT）、解冻骨干、补特征
│   ├─ 剧烈震荡或 NaN ──▶ 查 StandardScaler 与 NaN、学习率 ÷10、RNN 加 clip_grad_norm_(1.0)
│   └─ Val 反超 Train ──▶ 核查是良性（Train 开了强 Dropout/增强）还是恶性（立刻复查 Tree 1 防泄漏！）
│
├─ [诊室 2：指标背离与概率校准]
│   ├─ Accuracy 高（99%）但 PR-AUC / F1 极低 ──▶ 多数类霸屏：加代价加权 + 校准 + Val/OOF 阈值调优（目标：最大化 F1，或在 Recall 下限约束下最大化 Precision）
│   ├─ PR-AUC 很高（0.80）但 Test F1 突然崩盘（0.49）──▶ 【经典坑：小验证集阈值过拟合！】改用 K-Block OOF 集齐全部正例重做校准与阈值扫描
│   ├─ 置信度虚高（预测 0.95 实际只对 75%）──▶ 画 calibration_curve，用 Label Smoothing / Platt / Temperature Scaling（优化 Val NLL）校准
│   ├─ RMSE 正常但 MAPE 爆表 ──▶ 真实值含近零点，解释分母失真，以 RMSE/MAE 为准
│   └─ R² 为负或打不过 Naive ──▶ 查 expm1 / inverse_transform 还原与标签对齐，或查右偏输入经 expm1 爆炸
│
└─ [诊室 3：模型权重与正则诊断]
    ├─ OLS 权重出现百万级正负大数 ──▶ 共线性/过拟合铁证，换 Ridge/Lasso 对比
    └─ Lasso 归零数为 0 或全归零 ──▶ 调整对数网格范围（注意 Logistic 里 C=1/λ，C 越小正则越强）
```

---

## Tree 5：可解释性、误差分析与 4 维讨论分支树

```text
Test 集唯一一次终评后，按【可解释性 → 诊断图 → 3 错例解剖 → 二轮闭环（时间够时）→ 4 维讨论】收尾
│
├─ [5A 图像分类]：最差 Top-10 类别 F1 柱状图 + Top-5 易混淆类对 + Grad-CAM + 至少 3 张高置信度错例图
│   └─ 归因：类间极似 / 背景伪相关 / 长尾小类 / 极端光照遮挡 / 数据集标签噪声
├─ [5B 时间序列]：标准化系数 / 置换特征重要性（Permutation Importance）+ 7 天叠加图 + 残差 ACF + 3 个间隔 ≥24h 的错例前后 48h 波形图
│   └─ 归因：滞后一拍 / 残留 24h 周期 / 跨期漂移 / 早高峰陡峭跳变缺目标已知日历与 lag_168 / 暴雨节假日突发
├─ [5C 表格任务]：回归 Pred vs Residual 散点图（U 型/喇叭口/截断斜线）+ Top-3 最大误差样本表；分类 PR 曲线 + 混淆矩阵 + 校准曲线 + Top-3 错例
├─ [5D 误差驱动二轮改进（时间充裕时的满分亮点）]：
│   └─ 若 3 个错例暴露同一系统性根因（如早高峰低估或树撞天花板）→ 立刻实施定向修复（Covariate-Fused GRU / 周差分 GBDT / OOF 阈值），重新验证这 3 个具体错例的误差降幅！
└─ [5E Method Discussion 4 维模板]：
    ├─ Advantages（数据痛点 → 所选方法 → 量化收益 + 算力耗时）
    ├─ Limitations（引用具体最差类别/3 错例/脱敏或信息上限/指标局限）
    ├─ Generalization（OOD/跨域/跨年漂移推演 + 滚动重训/PSI 监控/RevIN 等缓解方案）
    └─ AI-Agent Reflection（AI 建议了什么 + 我核查并修正了哪 2–4 个具体漏洞 + AI 的固有盲区）
```

---

## Tree 6：考场突发状况应急救援树

```text
考场突发意外！2 分钟冷静止损
├─ [意外 1：训练太慢，仅剩 40 分钟] ──▶ 立刻停止！图像切“冻结 ResNet18 提特征 + 轻量头”；时序/表格切 Ridge + 周差分 HistGBDT / 10 epoch GRU。完整 6 节闭环永远高于跑不完的大模型！
├─ [意外 2：Improved 跑不过 Baseline / 某修复掉分]
│   ├─ 先 3 分钟排 Bug（eval() / StandardScaler / expm1 / 右偏输入爆炸 / LR）
│   └─ 确认无 Bug 仍掉分 ──▶ 严禁造假！如实记录“假设 → 负反馈 → 原因洞察 → 否决该方案并采纳有效替代”的科学闭环！
├─ [意外 3：爆内存 OOM] ──▶ batch_size 砍半、评估全包 torch.no_grad()、降分辨率、torch.cuda.empty_cache()
├─ [意外 4：数据下载卡壳] ──▶ 优先 kagglehub / torchvision.datasets；否则本机下载 zip 传 Drive 后 cp 到 /content/ 解压
└─ [意外 5：断连变量清空] ──▶ 靠顺序干净代码直接 Runtime -> Restart session and run all 一键重现（交卷前 15 分钟必跑！）
```

---

## 考场反面清单（Kaggle 爱用但 2 小时考场【禁用】的 3 个坑）

1. **禁止多架构超大 Ensemble / 5-Fold × 5-Seed 堆叠**：2 小时跑不完，且评分看的是分析深度与方法论，不是刷榜那 0.3%。
2. **禁止黑盒暴力特征 + Optuna 几百轮搜参**：耗尽算力却写不出基于理论的 design justification。
3. **禁止伪标签（Pseudo-Labeling）**：用测试集预测结果反哺训练，在考场极易被误判为触碰/泄漏测试集。
