# Step 1：防泄漏切分与深度 EDA（定量统计 + 可视化体检）

> **核心原则**：切分方式必须由**“模型上线那天能拿到什么数据”**倒推决定；EDA 不能只画图凑数，必须用**定量统计检验**发现真问题，直接驱动后续预处理与模型设计。

---

## 一、 切分逻辑决策树（一票否决红线）

```text
如何切分 Train / Val / Test？
│
├─ [情况 1] 官方已提供标准 train / val / test 切分
│   └─ 严格沿用官方切分！assert 三者索引/文件名交集为空，绝不混在一起重切
│
├─ [情况 2] 带时间戳（上线永远是用过去预测未来——不论回归还是分类！）
│   ├─ 原则：严格按时间先后切（Train < Val < Test），严禁 shuffle=True！
│   ├─ 为什么 Val 也要排在 Train 之后？
│   │   └─ Val 必须模拟 Test 的真实难度（包含时间漂移）。Train+Val 随机打乱会造出“温室验证集”，选出的超参和阈值在未来 Test 上会失效
│   ├─ 区分“离线切分”与“在线推理”：
│   │   └─ 离线拿前段训练 ≠ 上线要干等前段；只要 Train 覆盖完整周期（如完整 24h），上线后任意时刻进来单笔样本都能立刻预测
│   └─ 特殊情况：若数据跨度极短（如仅 48 小时）或单次 Val 正例太少（< 50 笔）
│       ├─ 选法 A：按整周期切分（如 Day 1 训练 → 完整 Day 2 测试）
│       ├─ 选法 B（极推荐）：在训练期内做 **K-Block 时间分块 OOF**（如 Day 1 切 4 个 6h 块轮流当验证）用满全部正例做 CV、校准和选阈值，再重训完整 Day 1 去测 Day 2！
│       └─ 选法 C：用 TimeSeriesSplit(n_splits=3) 跑多折 Walk-Forward 报 Mean ± Std
│
├─ [情况 3] 有实体 ID（patient_id / user_id / building_id），预测未见新实体
│   └─ 必须用 GroupShuffleSplit / StratifiedGroupKFold 按实体整组留出，防止模型靠记住个体作弊
│
└─ [情况 4] 独立样本（无时间、无实体分组）
    ├─ 分类：train_test_split(..., stratify=y) 强制分层，保证小类比例一致
    └─ 回归：普通随机切分（或对 y 分箱后分层切分）
```

---

## 二、 预处理 6 大防泄漏边界（全部只能 `fit` 在 Train！）

1. **标准化（`StandardScaler`）**：$x_{\text{scaled}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$，`Val/Test` 只能调 `.transform()`。
2. **缺失值填充**：表格中位数/众数只从 Train 算；**时间序列缺口**先 `asfreq(freq)` 对齐，再只用**前向填充 `ffill()`**（严禁 `bfill()` 偷看未来！）。
3. **离群点剔除（IQR / 3-sigma）**：**只能删 Train 里的异常点**，Val 和 Test 一行都不能删。
4. **过采样 / 重采样（SMOTE / `WeightedRandomSampler`）**：只能在 Train 里做，Val 和 Test 保持真实分布。
5. **时序多步特征**：预测未来第 $H$ 步时，所有 `lag` 和 `rolling` 特征必须至少平移 $H$ 步（且滚动统计必须**先 `shift(H)` 再 `rolling()`**）。
6. **测试集神圣原则**：Test 集不参与调参、早停、概率校准、阈值扫描，**只在全部定稿后评估唯一一次**。

---

## 三、 6 大定量统计检验方法（用数据证伪/证实假设）

| 要检验什么 | 方法与 Python 函数 | 判定标准 | 怎么指导下一步 |
| :--- | :--- | :--- | :--- |
| **1. 数值特征两时段有没有漂移？** | **KS 检验** `scipy.stats.ks_2samp(d1, d2)` + **PSI** | `PSI < 0.1` 稳定；`0.1–0.25` 中度；**`> 0.25` 严重漂移**（不受大样本量干扰） | 精准排序漂移最严重的列 |
| **2. 分类目标与时间/类别是否显著相关？** | **卡方检验** `scipy.stats.chi2_contingency(pd.crosstab(feat, y))` | `p < 0.05` 显著拒绝独立假设 | 证明“凌晨欺诈率高”等时间/类别规律具统计显著性 → 合法引入 `hour_sin/cos` |
| **3. 是否存在非线性强相关特征？** | **互信息** `mutual_info_classif(X, y)` / `mutual_info_regression` | `MI = 0` 独立，越大越强（能抓 Pearson=0 的 U 型关系） | 发现线性相关低但 MI 高的特征 → 决定必须上非线性模型（MLP/树） |
| **4. 特征随时间有无单调漂移？** | **Spearman 秩相关** `df[c].corr(df['Time'], method='spearman')` | `|rho|` 越大说明随时间单调趋势越强 | 揪出暗含时间流逝的列 |
| **5. 某漂移列在未来还有没有用？** | **单特征时间一致性检验**（Kaggle 冠军杀招） | 仅用单特征在 Train 训模型测 Val AUC；若 `Tr_AUC > 0.55` 但 `Va_AUC < 0.50` → 有害漂移噪声 | 区分“核心有用漂移列”和“只背前期噪声的有害列” |
| **6. 有无三列以上联合共线性？** | **VIF 方差膨胀因子** `variance_inflation_factor` | `VIF > 10` 严重多重共线性 | 解释为什么 OLS 权重会爆炸，驱动引入 L2/L1 正则 |

---

## 四、 对抗验证（Adversarial Validation）的正确使用姿势

* **原理**：把 `X_train` 标 `0`、`X_val`（或最终复盘时的 `X_test`）标 `1`，**彻底扔掉真实标签 $y$**，训极简 `LogisticRegression` 看 ROC-AUC。
* **为什么不算泄漏**：不碰任何 `y_test`，且分类器仅作一次性“分布体检仪”，不参与主模型训练（洁癖做法：调参阶段只跑 `Train vs Val`，终审复盘才跑 `Train vs Test`）。
* **看到高 AUC（如 `> 0.75`）怎么处理？（严禁盲目删列！）**
  1. 打印 Top-5 漂移特征权重，画 KDE 分布对比图；
  2. 对每个高漂移特征在 **Val 上做单列消融（Drop 1 feature）**：
     * 删掉后 Val 主指标**暴跌** → 漂移列正是核心信号（必须保留，靠 L2/Dropout/非线性/定期重训缓解）；
     * 删掉后 Val 主指标**上升或不变** → 纯漂移噪声，果断删除。

---

## 五、 系统性观察手段、可视化与具体函数清单（每一步操作必有前置理由）

> **核心逻辑**：特征删改、变换与模型选型都不是凭主观经验拍板，而是由系统性全量观察自然推导出来的。在对全部变量完成分布、关系与分组机制的观察后，每一项后续操作都能在图表和统计函数输出中找到明确依据。

* **通用系统观察（明确在 Text 中注明所用方法与函数）**：
  1. **变量关系全量扫描**：用 `df.corr()` + `sns.heatmap()` 画全量相关性热力图，配合 `variance_inflation_factor()`（VIF）与 `mutual_info_classif/regression()`（互信息），客观识别泄漏关系、多重共线性与非线性强相关；
  2. **目标与特征形态观察**：用 `sns.histplot(..., kde=True)`、`sns.boxplot()`、`s.skew()`、`value_counts().plot(kind='bar')` 观察偏度、离群点、截断上限、近零值占比与类别不平衡度；
  3. **分维度机制与显著性验证**：用 `df.groupby(...).mean().plot()`、分组箱线图与 `scipy.stats.chi2_contingency()`（卡方检验）检验不同时段、工作日/周末、天气、年份间的差异是否统计显著；
  4. **连续变量交互观察**：用 `sns.scatterplot()` 观察关键特征与目标的非线性形态与异方差特征。
* **图像题专项**：`PIL.Image.open().size/.mode` + `plt.scatter(w, h)`（分辨率/长宽比与通道审计）；`plt.subplots(3, 4)`（同类样本网格观察光照、尺度与背景）。
* **时序题专项**：`df.plot()`（全时段趋势与切分线）+ 局部 7 天放大图 + `statsmodels.tsa.stattools.adfuller()`（平稳性检验）+ `statsmodels.graphics.tsaplots.plot_acf(lags=48)`（周期自相关诊断）。
* **跨期漂移专项**：`scipy.stats.ks_2samp()`（KS 检验）+ `PSI` + `sns.kdeplot()` 分布重叠对比 + 对抗验证 `roc_auc_score()`。

> **图表叙述规范**：每张图下方紧跟一段连贯文字，注明所用检验/绘图函数，按**“图上呈现的具体数值/形态 → 揭示的数据机制或隐患 → 推导出的下一步处理理由”**三步完整表述。
