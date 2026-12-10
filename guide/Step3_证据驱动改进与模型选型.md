# Step 3：证据驱动改进、模型选型与校准调优（40–75 min）

> **核心原则**：严禁盲目堆砌黑盒技巧！**每一项改进都必须回答两个问题：① 它是为了修 Step 2 暴露的哪个病症？② 为什么选架构 A 且明确放弃架构 B？**

---

## 一、 三大题型的“对症升级路径”决策树

### 1. 表格回归 / 分类升级链
```text
Baseline 暴露的问题 → 对应升级武器
│
├─ 高维过拟合 / 共线性权重爆炸
│   ├─ 对比 Ridge (L2, 压小全部权重稳共线性) vs Lasso (L1, 0 点恒定拉力压成精确 0 做稀疏特征选择)
│   ├─ 注意 sklearn 坑：LogisticRegression 里 C = 1/λ（C 越小正则越强！要扫到 1e-4 才能看清 L1 稀疏路径）
│   └─ 科学态度：如果特征已正交无冗余（如 PCA 特征），强行 L1 归零会掉 PR-AUC → 看验证集证据留下 L2！
│
├─ 残差图显弯曲 / 线性超平面漏检组合异常
│   ├─ 升级轻量 MLP（Linear -> BatchNorm -> ReLU -> Dropout -> Linear）+ AdamW (weight_decay)
│   ├─ L01 理论必写：为什么必须有 ReLU？（无非线性激活，多层矩阵乘仍塌缩成一个单层线性模型）
│   ├─ 输出层铁律：回归任务最后一层 nn.Linear(d, 1) 绝不加激活函数！分类输出原始 logits 喂给 BCE/CE
│   └─ 防雷经验：如果计数型输入特征（如人口/房间数）严重右偏，先做 log1p 再标准化，否则经 MLP+expm1 会在离群点指数级爆炸！
│
└─ 带时间戳但无实体 ID（如无 user_id 交易表）
    ├─ 明确拒绝 GRU/LSTM（相邻行属于不同陌生人，不构成单实体连续行为链！）
    └─ 提取周期三角编码 hour_sin/cos = sin/cos(2π * hour / 24) + 非线性 MLP，合法吃进昼夜风险规律
```

### 2. 时间序列预测升级链
```text
真正单实体连续时间序列（如城市负荷、单车需求）
│
├─ 概念绝不混淆：
│   ├─ lag_1 / lag_24 / lag_168：回头看第 k 步的【单个数值】（喂给 Ridge / Lasso / 树）
│   └─ lookback = 24：过去连续 24 步组成的【完整波形序列】（喂给 GRU / LSTM）
│
├─ 模型阶梯与“放弃谁”：
│   ├─ 差分后仅剩线性滞后、单变量 ──▶ ARIMA(p, d, q)
│   ├─ 多变量表格化 ──▶ Ridge / Lasso（滞后特征 + 周期 sin/cos）
│   │   └─ 若对比树模型（RF/XGB）且存在上升趋势：树不能外推超训练集最大值 → 必须改预测差分 Δy = y_t - y_{t-24}！
│   ├─ 非线性波形与长依赖 ──▶ 单向 1 层 GRU（比 LSTM 参数少、CPU 快；门控解 Vanilla RNN 梯度消失）
│   │   ├─ 必加安全气囊：torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) 防梯度爆炸
│   │   └─ 严禁 bidirectional=True（预报未来时右边不存在，双向会偷看未来！）
│   └─ 为什么小样本/短周期放弃 Transformer？──▶ 自由度过高易记忆训练集，且缺局部/循环归纳偏置
│
└─ 文本 / 传感器整段序列分类（如影评情感、人体活动 HAR）：
    └─ 整段输入已给全，此时 **双向 BiGRU / 1D-CNN / 轻量 Attention** 完全合法！
```

### 3. 图像分类升级链（CPU 与 GPU 双方案）
```text
图像分类（先写清为什么不用拉直像素接 MLP：参数爆炸 + 丢失局部空间平移不变性）
│
├─ 纯 CPU 极速高分方案（2–5 分钟跑完）：
│   ├─ 预训练轻量骨干（ResNet18 / EfficientNet-B0）冻结参数 -> 一次性提特征缓存到内存
│   ├─ 在特征上训练带 L2 / Class Weight 的 LogisticRegression 或 2 层 MLP + Label Smoothing
│   └─ 推理加 TTA（原图 + 水平翻转概率取平均，3 行代码零训练成本白捡分）
│
└─ 有 GPU 标准高分方案：
    ├─ 渐进解冻最后 1–2 个 stage + **差异化学习率**（骨干 1e-4 保护预训练特征 / 新头 1e-3 快速适配）
    ├─ 开启 AMP 混合精度（torch.amp.autocast）提速 1.5–2 倍 + CosineAnnealingLR
    └─ 针对性增强：RandomResizedCrop（防拉伸）+ ColorJitter（抗光照）+ RandomErasing（随机遮挡防死记背景）
       *(⚠️ 医疗影像左右不对称或数字路标分类，严禁盲目加水平翻转！)*
```

---

## 二、 概率校准与决策边界解耦（分类题杀手锏）

> **核心思想**：把**“学出诚实的概率”**和**“定一个 0/1 报警门槛”**彻底拆成两步！

1. **什么时候概率会失真（过度自信）？**
   - 深度网络过拟合，或者不平衡分类里用了 `class_weight='balanced'` / `pos_weight`。
2. **怎么检查？**
   - 用 `calibration_curve(y_val, y_prob, n_bins=8)` 画 **可靠性曲线（Reliability Diagram）** + 看 Val NLL（`log_loss`）。点掉在 45° 对角线下方 = 过度自信。
3. **怎么校准（让概率变诚实）？**
   - **训练期**：加 `nn.CrossEntropyLoss(label_smoothing=0.1)`（不逼网络把 logit 推向正无穷，同时抗标签噪声）。
   - **推理后**：在 **验证集 / OOF logits** 上拟合 **Temperature Scaling**（优化单标量 $T>0$ 最小化 NLL，不改 Top-1 准确率）或 **Platt Scaling**（1 维 Logistic 顺带修正 `class_weight` 带来的先验偏移）。
   - *理论加分点*：为什么校准优化 NLL 而不是 MSE？因为 NLL 对“极度自信但猜错”惩罚趋近无穷大，能狠狠把虚高概率压平！
4. **怎么定最终决策阈值 $\tau^*$？**
   - 基于校准后的概率，在 **验证集（正例少时务必用 K-Block OOF！）** 上扫描 $\tau \in [0.05, 0.95]$ 最大化 F1/Recall，固定 $\tau^*$ 后用于 Test。
   - **血泪教训**：如果单次 Val 只有 30–50 笔正例，直接搜阈值极易过拟合（如搜出 $\tau=0.07$ 导致 Test Precision 崩盘）→ **用 K-Block OOF 集齐全部正例再做校准和搜阈值**！

---

## 三、 训练曲线“看病开药”速查表

| 曲线 / 指标现象 | 诊断结论 | 立刻执行的调整动作 |
| :--- | :--- | :--- |
| **Train 极好、Val 反弹或剪刀差大** | **过拟合** | 增大 L2 / Weight Decay、加 Dropout / Label Smoothing / 数据增强、开 Early Stopping |
| **Train 和 Val 双双很差且早早走平** | **欠拟合** | 调小正则 `alpha`/`weight_decay`、换非线性模型（MLP/GRU）、解冻更多层、补特征 |
| **Loss 锯齿剧烈震荡或出 `NaN`** | **学习率过大 / 梯度爆炸 / 未标准化** | 查 `StandardScaler` 与 `NaN`、学习率除以 10、RNN 加 `clip_grad_norm_(1.0)` |
| **Val 竟然比 Train 还好** | **强增强良性现象 OR 恶性数据泄漏** | 检查是否训练开了强 Dropout/增强；若没有，立刻重查 Step 1 防泄漏！ |
| **某修复把漂移降了，但 Val 主指标暴跌** | **副作用压过收益（如滑动去均值抹掉真信号）** | **果断否决该修复**，如实记录“尝试 → 负反馈 → 否决”的完整闭环！ |
