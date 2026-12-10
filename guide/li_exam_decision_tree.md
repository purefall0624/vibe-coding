# ML/DL 全分支思考与实战决策树手册

> [!TIP]
> 本手册专为 **2 小时 Google Colab 开放式考试（Li：监督学习与序列模型）** 设计。考场上只需顺着 **Tree 0 → Tree 6** 逐层往下走，遇到任何数据异常、曲线异动或算力受限，直接按对应叶子节点执行代码与写作动作。

---

## 全局总览图（2 小时主流程）

```mermaid
flowchart TD
    S["Tree 0: 开考定调 (检查 GPU/CPU + 判断数据与任务类型)"] --> D["Tree 1: 切分与防泄漏 (锁定 Train/Val/Test + 预处理边界)"]
    D --> E["Tree 2: EDA 体检 (按数据形态找异常 + 决定预处理/增强)"]
    E --> M["Tree 3: 模型阶梯 (快速 Baseline -> 算力适配 Improved)"]
    M --> T["Tree 4: 训练看病开药 (看 Loss/指标/权重 -> 针对性调优)"]
    T --> A["Tree 5: 误差分析与讨论 (残差/混淆矩阵 + 3错例 + 4维讨论)"]
    A --> F["终检提交 (Restart & Run All + 导出完整 AI 对话记录)"]
    T -. "突发 OOM / 超时 / 掉分" .-> R["Tree 6: 考场应急救援树"]
    R -. "恢复正轨" .-> A
```

---

## Tree 0：开考第 0 分钟——环境、算力与任务判定树

```text
拿到考题 & 打开 Google Colab
│
├─ [1] 算力环境检测：torch.cuda.is_available()
│   ├─ True（有 T4/L4 GPU）
│   │   ├─ 图像题：可用预训练轻量骨干（ResNet18 / EfficientNet-B0），先冻结热身，再解冻最后 1–2 个 stage 微调
│   │   ├─ 时序题：可跑 2 层 GRU/LSTM（epochs=20–40）
│   │   └─ 表格题：优先 CPU 跑 sklearn（比搬上 GPU 更快），MLP 用 GPU/CPU 皆可
│   └─ False（纯 CPU / GPU 排队）
│       ├─ 图像题【核心救命策略】：
│       │   ├─ Baseline：极简 2–3 层 CNN（或缩图 64x64 跑 3–5 epoch）
│       │   └─ Improved：预训练 ResNet18/MobileNetV3 冻结骨干 -> 一次性提取特征缓存到内存 -> 在特征上训练带 L2/Class Weight 的 LogisticRegression 或 2 层 MLP（总耗时 < 3 分钟）
│       ├─ 时序题：Naive + ARIMA / Ridge / Lasso + 轻量 1 层 GRU（hidden=32/64，epochs=15–20）
│       └─ 表格题：OLS / Ridge / Lasso / Logistic + 轻量 MLP（CPU 完全无压力）
│
├─ [2] 数据形态判定
│   ├─ 图像（文件夹 / 路径表 / torchvision） ──▶ 进 Tree 2A & Tree 3A
│   ├─ 时间序列（有时间戳、按顺序观测）      ──▶ 进 Tree 2B & Tree 3B
│   └─ 表格（独立行样本，无强时间先后）      ──▶ 进 Tree 2C & Tree 3C
│
└─ [3] 目标变量类型判定（决定损失函数与核心指标）
    ├─ 连续数值（回归）
    │   ├─ 损失：MSE（假设同方差高斯噪声）/ MAE / Huber（抗离群点）
    │   └─ 核心指标：RMSE + MAE + R²（慎用 MAPE，见 Tree 4）
    ├─ 二分类（0 / 1）
    │   ├─ 损失：BCEWithLogitsLoss / Logistic NLL（绝不用 MSE）
    │   └─ 核心指标：Accuracy + F1 + PR-AUC（不平衡必看 PR-AUC）
    ├─ 多分类（K ≥ 3，类别无顺序）
    │   ├─ 损失：CrossEntropyLoss（Softmax + NLL）
    │   └─ 核心指标：Accuracy + Macro-F1（不平衡必看 Macro-F1）+ Per-class F1
    └─ 有序等级（如 低/中/高、1–5 星）
        ├─ 损失/模型：有序逻辑回归（Ordinal Logistic）或把分类与 MAE 结合评估
        └─ 核心指标：Macro-F1 + MAE（衡量错得离谱的程度）
```

---

## Tree 1：切分与防泄漏判定树（一票否决红线）

```text
拿到完整数据集
│
├─ [1] 官方是否已经给好 train / val / test 文件夹或切分文件？
│   ├─ 是 ──▶ 直接沿用官方切分！打印三者数量与重叠检查（assert 交集为空），绝不把 val/test 混回 train 重切
│   └─ 否（只有一整份数据）──▶ 看数据独立性
│       ├─ 时间序列（行之间有时间先后）
│       │   ├─ 严禁 shuffle！严禁 KFold(shuffle=True)！
│       │   └─ 按时间顺序切片：前 60% Train / 中 20% Val / 后 20% Test（或 70/15/15）
│       ├─ 分组数据（同一病人/同一设备/同一楼宇有多条记录）
│       │   └─ 严禁随机切！必须用 GroupShuffleSplit 按实体整组留出，防止同一人同时进训练和测试
│       └─ 独立样本（普通表格 / 独立图像）
│           ├─ 分类任务：必须分层切分 train_test_split(..., stratify=y)
│           └─ 回归任务：普通随机切分（或按目标分箱后分层切分）
│
└─ [2] 预处理防泄漏检查（以下 5 项全必须仅在 Train 上 fit）
    ├─ 标准化/归一化（StandardScaler / MinMaxScaler / 图像均值方差）──▶ fit(X_train) -> transform(val/test)
    ├─ 缺失值填充（中位数/众数）──▶ 统计量只从 Train 算（时序用 ffill，严禁 bfill）
    ├─ 离群点剔除（IQR / 3-sigma）──▶ 只删 Train 里的异常行，Val 和 Test 一行都不能删！
    ├─ 特征选择 / PCA / 类别编码（Target Encoding）──▶ 只能在 Train 上学习映射
    ├─ 过采样（SMOTE / WeightedRandomSampler）──▶ 只能在 Train 上做，Val 和 Test 保持真实分布！
    ├─ [Kaggle 进阶 1] 隐形重复检查（MD5 / 精确行重复）──▶ 确认 Train 与 Val/Test 无跨集重复样本
    └─ [Kaggle 进阶 2] 对抗验证（Adversarial Validation）──▶ Train 标 0、Val/Test 标 1（去真实标签）跑极简分类器：
        ├─ AUC ≈ 0.50 ──▶ 分布一致，本地验证完全可信
        └─ AUC > 0.70 ──▶ 存在分布漂移！打印特征重要性揪出漂移源（写入 EDA & Generalization）
```

---

## Tree 2：EDA 异常诊断与预处理分支树

### Tree 2A：图像数据分支
```text
检查图像数据集（抽样可视化 + 统计脚本）
│
├─ [问题 1] 类别分布柱状图：max_count / min_count > 3 ?
│   ├─ 是（不平衡，如 Flowers 102 差 6 倍）
│   │   ├─ 训练调整：nn.CrossEntropyLoss(weight=balanced_weights) 或 WeightedRandomSampler
│   │   └─ 评估调整：主指标锁定 Macro-F1，报告必须单列最差 Top-5 类别 F1
│   └─ 否（均衡）──▶ 常规 CrossEntropyLoss，Accuracy 与 Macro-F1 一致
│
├─ [问题 2] 高宽散点图 plt.scatter(w, h)：分辨率/长宽比跨度大？
│   ├─ 是 ──▶ 禁用直接 Resize((224,224))（会压扁物体！）
│   │         改为 Train: RandomResizedCrop(224, scale=(0.7, 1.0))；Val/Test: Resize(256)+CenterCrop(224)
│   └─ 否（已统一尺寸）──▶ 直接做标准化与轻量翻转即可
│
├─ [问题 3] 通道与损坏检查：遍历 Image.open(p).mode
│   ├─ 发现 'L'(灰度) / 'RGBA'(4通道) / 损坏报错 ──▶ Dataset 里强制 .convert('RGB') + 过滤损坏路径
│   └─ 全是 'RGB' ──▶ 记录已核查无脏图
│
├─ [问题 4] 样本网格肉眼观察：背景杂乱 / 光照变化大 / 主体很小？
│   ├─ 光照/色偏大 ──▶ 加 ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
│   ├─ 姿态/角度多变 ──▶ 加 RandomHorizontalFlip() + RandomRotation(15)（注意：数字/路标分类慎用水平翻转！）
│   └─ 背景杂乱/小目标 ──▶ 加 RandomErasing(p=0.25)（随机挖黑一块防死记背景）+ 后续用 Grad-CAM 核查
│
└─ [问题 5] 每类样本极少（如每类 < 100 张）？
    ├─ 是 ──▶ 严禁从头训练深层 CNN（必过拟合）！必须用 ImageNet 预训练迁移学习 + Label Smoothing(0.1) + 差异化学习率（骨干 1e-4，头 1e-3）
    └─ 否（每类 > 1000 张）──▶ 可比较从头训练小 CNN vs 预训练微调
```

### Tree 2B：时间序列分支
```text
检查时间序列（全时段折线图 + 局部7天图 + ACF/PACF + adfuller）
│
├─ [问题 1] 时间戳连续性检查：df['time'].diff().value_counts()
│   ├─ 有缺失步长/重复时间戳 ──▶ 去重 + asfreq(freq) + 前向填充 ffill()（记录缺失比例）
│   └─ 完全均匀连续 ──▶ 直接进入平稳性与周期检查
│
├─ [问题 2] 平稳性检查：折线图有明显升降趋势 OR adfuller(y_train)[1] > 0.05 ?
│   ├─ 是（非平稳）
│   │   ├─ ARIMA 路线：设差分阶数 d=1（差分后再测一次 adfuller 确认平稳）
│   │   └─ ML/GRU 路线：加入时间索引/年趋势特征，或把预测目标改为差分 Δy = y_t - y_{t-1}
│   └─ 否（平稳）──▶ ARIMA 设 d=0，直接建模原值
│
├─ [问题 3] 周期性检查：ACF 图在 lag=24 / 7 / 168 有显著周期尖峰？
│   ├─ 是（强季节性）
│   │   ├─ 统计路线：SARIMA（带季节项）或 Holt-Winters
│   │   ├─ 表格 ML 路线：必造 lag_1, lag_24, lag_168 + 周期三角编码 sin/cos(hour), sin/cos(dayofweek)
│   │   └─ 深度序列路线：滑窗长度 lookback 至少覆盖 1 个完整主周期（如 >= 24）
│   └─ 否（仅短滞后相关）──▶ 看 PACF 截尾位置定 AR 阶数 p，滑窗取 6–12 即可
│
├─ [问题 4] 数值特征检查：存在大量接近 0 的谷值（如夜间光伏=0）？
│   ├─ 是 ──▶ 报告中提前声明：MAPE 在 y≈0 时分母爆炸会失真，必须以 RMSE + MAE 为主
│   └─ 否 ──▶ RMSE + MAE + MAPE 可同时作为有效参考
│
├─ [问题 5] 极端尖峰 / 节假日突变？
│   ├─ 是 ──▶ 检查是否有外部变量（天气、是否工作日/节假日）；若无外部变量，在 Limitations 里提前注明纯历史模型必然平滑掉突发尖峰
│   └─ 否 ──▶ 常规均方误差训练即可
│
└─ [问题 6] 多步预测（预测未来 H 步）& 树模型外推检查？
    ├─ 预测未来 H 步（如 H=24）──▶ 滞后特征与滚动统计必须至少平移 H 步（从 lag_H 开始，严禁用 lag_1 防推理不可得！）
    └─ 存在明显上升趋势且用树模型（RF/XGB）──▶ 树模型无法外推超出训练集最大值，必须改预测差分 Δy 或先去趋势
```

### Tree 2C：表格数据分支
```text
检查表格数据（info/describe + 目标直方图/箱线图 + 相关性热力图）
│
├─ [问题 1] 相关性热力图：某特征与目标 y 相关系数 > 0.95？
│   ├─ 查业务含义属于“事后才知道”或“目标拆分项”（如 casual+registered=cnt）
│   │   └─ 确认是目标泄漏列！立刻剔除，并写进报告与 AI-Agent Reflection
│   └─ 确属合理强因果特征（如面积与房价）──▶ 保留
│
├─ [问题 2] 特征间多重共线性：两特征相关系数 > 0.9（如 temp 与 atemp）？
│   ├─ 是 ──▶ 删除其一，或在模型阶段明确对比 OLS（权重炸裂）vs Ridge（L2 稳定）vs Lasso（L1 稀疏归零）
│   └─ 否 ──▶ 正常保留
│
├─ [问题 3] 目标分布偏态（回归）：skew() > 1 或箱线图有极远离群点？
│   ├─ 目标全为正且严重右偏（如房价、收入）
│   │   └─ 训练对目标做 y_log = np.log1p(y)，评估前 np.expm1(y_pred) 还原回原单位算 RMSE/MAE
│   └─ 含少量明显脏数据离群点 ──▶ 仅在 Train 上用 IQR 裁剪，Val/Test 原封不动
│
├─ [问题 4] 缺失值比例检查：df.isna().mean()
│   ├─ 某列缺失 > 50% ──▶ 考虑直接丢弃，或新建二值列 is_missing 保留“缺失本身的信息”
│   ├─ 数值列少量缺失 ──▶ SimpleImputer(strategy='median')（仅 fit 在 Train）
│   └─ 类别列少量缺失 ──▶ 填为新类别 'Missing'
│
└─ [问题 5] 特征量纲差异大（如 0.01 vs 100000）？
    ├─ 用线性模型（Ridge/Lasso/Logistic）或 MLP ──▶ 必须 StandardScaler（否则 L1/L2 正则惩罚不公平、梯度难收敛）
    └─ 只用树模型（RF/XGBoost）──▶ 不受单调缩放影响，但若与线性模型对比建议统一放进 sklearn Pipeline
```

---

## Tree 3：模型选型与算力权衡决策树（紧扣 监督学习基础–L02）

```text
选择 Baseline 与 Improved（原则：先快后稳、有对照、有理论取舍）
│
├─ [分支 3A：图像分类]
│   ├─ Baseline（选最快的 1 个）
│   │   ├─ 方案 1：3 层自定义小 CNN（Conv-ReLU-Pool x3 + Linear），证明纯从头学容易过拟合/欠拟合
│   │   └─ 方案 2（若数据极小）：冻结 ResNet18 + 默认无正则 Linear 头（不加数据增强）
│   └─ Improved（至少叠加 3 项技术，逐项写理由）
│       ├─ 算力=CPU：预训练 ResNet18/EfficientNet-B0 冻结提特征 + 增强特征/TTA + 带 L2/Class Weight 的 Logistic/2层MLP + Label Smoothing
│       ├─ 算力=GPU：预训练 ResNet18/EfficientNet-B0 渐进解冻最后 1–2 个 block（差异化 LR：骨干 1e-4 / 头 1e-3）+ AMP 混合精度提速 + Data Augmentation(含 RandomErasing) + Class Weight / Label Smoothing + CosineAnnealingLR + 推理 TTA（原图+水平翻转平均）
│       └─ 【必须写清放弃了谁】：为什么不用拉直像素接 MLP（丢失空间局部性与平移不变性，参数爆炸）？为什么不用超大 ViT（小样本缺卷积归纳偏置易过拟合 + 算力超限）？
│
├─ [分支 3B：时间序列预测]
│   ├─ 验证升级（可选加分）：除单次 60/20/20 切分外，可用 TimeSeriesSplit(n_splits=3) 跑 3 折前向滚动验证（Walk-Forward）报 Mean ± Std
│   ├─ 第 0 阶（防傻基线）：Naive 预测（ŷ_t = y_{t-1} 或昨日同时刻 y_{t-24}）
│   ├─ 第 1 阶（Baseline）：
│   │   ├─ 单变量且差分后呈线性滞后 ──▶ ARIMA(p, d, q)
│   │   └─ 有多变量/天气/时间特征 ──▶ Ridge / Lasso（输入滞后特征 + 周期编码）
│   └─ 第 2 阶（Improved）：
│       ├─ 序列含非线性弯曲与长距离依赖 ──▶ 单向 GRU（首选，比 LSTM 参数少、CPU 快）或 LSTM（对比 Vanilla RNN 解决梯度消失）
│       └─ 【必须写清放弃了谁】：为什么禁用 Bidirectional LSTM（偷看未来帧造成数据泄漏）？为什么小样本不上 Transformer（自由度过高易记忆训练集、且对短滞后不如局部/循环结构稳健）？多步预测说明 Direct vs Recursive 的误差累积权衡。
│
└─ [分支 3C：表格回归 / 分类]
    ├─ Baseline：
    │   ├─ 回归：无正则 LinearRegression（可顺手跑一个 3–5 次多项式演示过拟合）
    │   └─ 分类：无正则 LogisticRegression（Softmax）
    └─ Improved：
        ├─ 特征多/共线性强/需要可解释性 ──▶ 系统对比 Ridge(L2) vs Lasso(L1)（在 Val 上调 λ，展示 L1 稀疏特征选择）
        ├─ 残差图显示明显非线性/特征交互 ──▶ MLP（Linear + ReLU + Dropout + Weight Decay），并用 L01 解释为什么必须有 ReLU（否则多层线性塌缩成单层）
        └─ 样本极大（数十万行内存吃紧）──▶ 在线学习 / Mini-batch SGD（SGDRegressor / SGDClassifier），讨论学习率过大震荡、过小不收敛
```

---

## Tree 4：训练曲线、指标与权重“看病开药”诊断树

```text
跑完一轮训练后，按顺序检查【曲线 → 指标 → 权重】
│
├─ [诊室 1：看 Train vs Val Loss/Metric 曲线]
│   ├─ Train 极好、Val 很差或中期反弹（剪刀差）──▶ 【诊断：过拟合】
│   │   ├─ 动作 1：增大 L2 正则（Ridge 调大 alpha / PyTorch 调大 weight_decay）
│   │   ├─ 动作 2：加 Dropout(0.3–0.5) / Label Smoothing(0.1) / 数据增强
│   │   ├─ 动作 3：减少模型复杂度（减小 hidden_dim / 降低多项式阶数）
│   │   └─ 动作 4：加 Early Stopping（记录最佳 Val epoch）
│   │
│   ├─ Train 和 Val 都很差且早早走平 ──▶ 【诊断：欠拟合】
│   │   ├─ 动作 1：检查正则是否太大（把 alpha / weight_decay 缩小 10–100 倍）
│   │   ├─ 动作 2：换更有表达力的模型（线性 -> MLP+ReLU / GRU；冻结全层 -> 解冻顶层）
│   │   └─ 动作 3：检查特征工程是否漏掉关键滞后/周期/交互特征
│   │
│   ├─ Loss 剧烈震荡或直接变成 NaN ──▶ 【诊断：学习率过大 / 梯度爆炸 / 未标准化】
│   │   ├─ 动作 1：检查输入 X 是否忘了 StandardScaler（或存在 NaN/Inf）
│   │   ├─ 动作 2：学习率除以 10（如 1e-2 -> 1e-3 -> 1e-4）
│   │   └─ 动作 3：RNN/GRU 加 clip_grad_norm_(model.parameters(), 1.0)
│   │
│   └─ Val 表现居然比 Train 还好？！ ──▶ 【警惕！两种可能】
│       ├─ 良性原因：Train 开着很强的 Dropout + 数据增强，而 Val 关掉了（正常，可在报告里解释）
│       └─ 恶性原因：存在数据泄漏，或 Val 碰巧分到了极其简单的样本（立刻复查 Tree 1！）
│
├─ [诊室 2：看指标背离与后处理白捡分]
│   ├─ Accuracy 很高（如 92%），但 Macro-F1 很低（如 55%）
│   │   └─ 【诊断：模型靠猜多数类混分，少数类全军覆没】──▶ 加 class_weight + **在验证集上做决策阈值调优（Threshold Tuning）** 找最优 F1 阈值再用于 Test
│   ├─ 置信度虚高（如预测 0.95 但实际只对 75%）
│   │   └─ 【诊断：模型概率未校准（过度自信）】──▶ 画 calibration_curve 可靠性曲线，用 Label Smoothing 或验证集 Temperature Scaling 校准
│   ├─ RMSE 很好，但 MAPE 突然飙到 200%+
│   │   └─ 【诊断：真实值里有接近 0 的点】──▶ 不是模型崩了，写清 MAPE 分母失真原理，以 RMSE/MAE 为准
│   ├─ 回归 R² 为负数，或时序模型打不过 Naive 基线
│   │   └─ 【诊断：严重 Bug 或极度过拟合】──▶ 检查预测还原（expm1 / inverse_transform）有没有漏掉、标签有没有错位 1 格！
│   └─ 分类测试集 Accuracy 接近 1/K（瞎猜水平）
│       └─ 【诊断：标签映射错位或学习率崩坏】──▶ 打印一个 batch 的 (x, y, logits, preds) 人工核对
│
└─ [诊室 3：看模型权重（L01 专属加分项）]
    ├─ OLS 权重出现几十、几百甚至上万的正负大数 ──▶ 过拟合/共线性铁证，换 Ridge/Lasso 后再打印对比
    ├─ Lasso 跑完发现所有权重都变成 0 ──▶ alpha 太大了，对数网格缩小 alpha
    └─ Lasso 跑完一个 0 都没有 ──▶ alpha 太小了（退化成 OLS），调大 alpha 看特征稀疏路径
```

---

## Tree 5：误差分析、可解释性与 4 维讨论分支树

```text
在 Test 集跑完最终评估（只报一次！）后，按任务分支做深度解剖
│
├─ [分支 5A：图像分类误差分析]
│   ├─ 必画 1：Per-class F1 最低的 Top-10 柱状图（附带训练集样本数 support）
│   ├─ 必画 2：Top-5 最易混淆类对表（真实类 -> 错判类 -> 次数）
│   ├─ 必画 3：至少 3 张“高置信度错例”原图（尽量覆盖不同错因；时间够叠加 Grad-CAM）
│   └─ 错例归因 5 分支：
│       ├─ 错因 1（类间极度相似）：花瓣颜色/纹理高度接近 -> 建议提高分辨率或用细粒度局部裁剪
│       ├─ 错因 2（背景干扰/伪相关）：Grad-CAM 落在绿叶/背景上 -> 建议加 RandomErasing/随机裁剪或目标检测框
│       ├─ 错因 3（长尾小类欠拟合）：该类训练样本极少 -> 建议强增强或收集数据
│       ├─ 错因 4（光照/遮挡/视角极端）：OOD 视觉条件 -> 直接连到 Generalization 讨论
│       └─ 错因 5（标签噪声审计）：高 Loss 样本肉眼看本身模糊/多主体/疑似标错 -> 诚实写入数据集本身的标签噪声局限
│
├─ [分支 5B：时间序列误差分析]
│   ├─ 必画 1：测试集连续 1–2 周的 True vs Pred 叠加曲线
│   ├─ 必画 2：残差（y - ŷ）随时间变化图 + 残差 ACF 图
│   ├─ 必列 3：绝对误差最大的 Top-3 时间点（打印日期、小时、真实值、预测值、当时天气/特征）
│   └─ 诊断 4 分支：
│       ├─ 预测曲线滞后真实曲线 1 步 ──▶ 退化成了 Naive，需增加外部特征或改为多步/差分建模
│       ├─ 残差 ACF 在 lag=24/168 冒头 ──▶ 周期性没吃透，需加长滑窗或补季节特征
│       ├─ 残差整体偏正或偏负 ──▶ 测试期发生分布漂移（如年份增长），静态模型外推受限
│       └─ Top-3 错例全在尖峰/节假日 ──▶ MSE 倾向平滑均值，且缺少突发事件特征
│
├─ [分支 5C：表格回归/分类误差分析]
│   ├─ 回归必画：预测值 vs 残差散点图 + Top-3 最大误差样本原始特征对比表
│   │   ├─ 散点呈“U型/弯曲” ──▶ 仍有未捕捉的非线性关系（线性的局限）
│   │   └─ 散点呈“喇叭口” ──▶ 存在异方差（违背平方误差等方差假设）
│   └─ 分类必画：混淆矩阵 + PR 曲线 + Top-3 高置信度错判样本的特征表
│
└─ [分支 5D：AI-Agent Reflection 必写“抓包”清单（至少写 2–3 条真实记录）]
    ├─ 抓包 1：AI 默认用了随机切分 / 全量 StandardScaler ──▶ 我拦截并改为防泄漏切分与 Train-only fit
    ├─ 抓包 2：AI 在不平衡任务里只报 Accuracy ──▶ 我要求补上 Macro-F1 和每类最差 F1
    ├─ 抓包 3：AI 写了个 CPU 跑不动的重型模型/50 epoch ──▶ 我主动降级为冻结特征+轻量头/早停，控制耗时
    ├─ 抓包 4：AI 把 MSE/RMSE 混写，或漏掉了目标还原（expm1/inverse_transform）──▶ 我核对代码并修正
    ├─ 抓包 5：AI 对错例原因泛泛而谈 ──▶ 我结合具体 3 张图/3 行数据亲自修正了物理/视觉归因
    └─ 抓包 6：AI 在结论里过度吹嘘泛化能力 ──▶ 我要求它结合 OOD 场景和最差类别客观写 Limitations
```

---

## Tree 6：考场突发状况应急救援树（救命专用）

```text
考场突发意外！先别慌，按对应分支 2 分钟止损
│
├─ [意外 1] Colab 训练太慢，眼看只剩 40 分钟还没跑完 Improved？
│   ├─ 立刻按停止键！
│   ├─ 图像题：立刻切到“预训练 ResNet18 冻结提特征并存为 numpy -> 跑 sklearn LogisticRegression / MLPClassifier”（2 分钟出完所有结果和图表）
│   ├─ 时序/表格题：减少 epochs 到 10–15，或改用 Ridge + Lasso + 轻量 MLP，把“2 小时计算预算下的模型权衡”正面写进报告！
│   └─ 原则：宁可模型轻量化但完整跑完 6 节，也绝不卡死在训练格导致没时间写误差分析与讨论！
│
├─ [意外 2] Improved 模型在验证集上居然不如 Baseline？！（超高频考场痛点）
│   ├─ 第一步（3 分钟速查 Bug）：有没有忘做 `model.eval()` / `StandardScaler` / `expm1`？学习率是不是太大/太小？数据增强是不是太猛把物体裁没了？
│   ├─ 如果修完反超 ──▶ 太棒了！把“发现并修复掉分 Bug”的排查过程写进 AI-Agent Reflection，双倍加分！
│   └─ 如果时间不够或依然打不过 ──▶ **千万别造假/硬改结果！**
│       └─ 高分科学写法：如实报告负结果（Negative Result），用 Li 课上理论深度分析原因（例如“数据量小导致高容量 MLP/GRU 过拟合，反而说明带 L2 正则的简单线性模型更匹配当前数据规模与噪声水平”），这种批判性思维在老师邮件里是**明确高度嘉奖**的！
│
├─ [意外 3] Colab 爆内存（OOM / CUDA out of memory）？
│   ├─ `batch_size` 砍半（64 -> 32 -> 16），评估阶段必须包在 `with torch.no_grad():` 里
│   └─ 图像分辨率从 224 降到 128 或 160，并调用 `del model; torch.cuda.empty_cache()`
│
├─ [意外 4] Kaggle 数据下载失败 / 需要 API key 折腾太久？
│   ├─ 图像：优先检查 `torchvision.datasets` 是否自带（如 `Flowers102`, `CIFAR10`, `OxfordIIITPet`）
│   ├─ 通用：本机浏览器手动下载 zip -> 直接拖进 Colab 左侧文件栏或 Google Drive 挂载读取（别在命令行死磕认证超过 5 分钟）
│   └─ 实在数据量过大解压慢：在保证分层/时间顺序的前提下，明确声明按固定随机种子抽样（如每类保持原比例），并在 Limitations 里坦诚说明受限于平台 I/O。
│
└─ [意外 5] Colab 会话突然断开、变量全清空？
    └─ 因为你一直遵守“按 6 节顺序写干净代码”，直接点 `Runtime -> Restart session and run all` 即可重现；**最后 15 分钟务必预留给从头到尾跑通一遍 + 导出完整 AI 对话记录**。
```

---

## 考场反面清单（Kaggle 爱用但 2 小时考场【禁用】的 3 个坑）

1. **禁止多架构超大 Ensemble / 5-Fold × 5-Seed 堆叠**：2 小时跑不完，且评分看的是分析深度与方法论，不是刷榜那 0.3%。
2. **禁止黑盒暴力特征 + Optuna 几百轮搜参**：耗尽算力却写不出“基于课程概念的设计理由”。
3. **禁止伪标签（Pseudo-Labeling）**：用测试集预测结果反哺训练，在考场极易被误判为“触碰/泄漏测试集”。
