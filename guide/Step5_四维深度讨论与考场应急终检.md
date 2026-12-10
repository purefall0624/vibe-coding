# Step 5：四维深度讨论、负结果写法与考场应急终检（90–120 min）

> **核心原则**：PDF 评分标准里 **Depth of critical analysis** 和 **Authenticity of the AI-assisted workflow** 占极高权重。最后 30 分钟一定要留给深度 Markdown 讨论、从头到尾零报错复跑，以及完整对话记录导出！

---

## 一、 `Method Discussion` 4 大必写模块高分模板

### 1. Advantages（优势：必须紧扣“这个数据集的特点”）
- **怎么写**：别写“深度学习很强大”这种废话，必须写成 **“数据痛点 → 所选方法 → 量化收益”** 的因果句：
  - *例*：“针对本数据集类间差异细微、每类训练图仅 10 张的小样本特点，采用 ImageNet 预训练轻量骨干 + `RandomResizedCrop/RandomErasing` + `Label Smoothing`，在纯 CPU X 分钟内将 Macro-F1 从 Baseline 的 X 提升至 Y；测试集 40–258 张/类的长尾下，最差 10 类的平均 F1 从 A 升至 B。”（X/Y/A/B 一律从实际输出粘贴；只有训练切分本身不均衡时才把 `Class Weight` 写进来）

### 2. Limitations（局限：必须引用 Step 4 的真实数字和 3 个错例）
- **怎么写**：诚实交代模型哪里依然不行，直指根本原因：
  - 引用最差类别 F1 / Top-3 失败案例的具体特征或视觉条件；
  - 点出数据本身限制（如标签噪声、上限截断、隐私脱敏无法做物理归因、缺少外部突发事件或 `user_id` 历史信息）；
  - 点出指标或方法权衡（如夜间 $y\approx 0$ 导致 MAPE 失真；单次短跨度切分导致验证正例少）。

### 3. Generalization（泛化：推演 OOD 分布外场景 + 缓解策略）
- **图像题**：遇到未见光照、手机随手拍复杂背景、不同医院/相机设备，或**闭集分类器遇到训练集之外的新物种（OOD）时会被强行高置信度分入已知类** → 缓解：概率校准 + 低置信度拒识（Abstention）+ 领域增强。
- **时序/风控题**：遇到跨年通胀/趋势漂移、极端天气或黑产新手法（Concept Drift，可引用对抗验证高 AUC 为证）→ 缓解：周期性 Walk-Forward 滚动重训 + PSI/对抗 AUC 线上监控告警 + 动态阈值重校准。
- **表格空间题**：若迁移到其他地区/年份，绝对经纬度或静态水平失效 → 缓解：用相对领域特征替代绝对坐标。

### 4. AI-Agent Reflection（AI 协作反思：标红最高权重项！）
必须严格写出 3 块真实内容（与你提交的聊天记录一一对应）：
1. **What the AI suggested**：AI 给出的合理架构、绘图或代码脚手架建议；
2. **What I verified or fixed（最核心加分点！）**：列举 2–4 个你亲自抓包并修正的真实问题（见下表抓包清单）；
3. **Where the AI fell short**：指出 AI 的固有盲区（如无法自动识别业务泄漏列、对图像错例和脱敏特征的物理归因仍需人工核对、容易盲目推荐 CPU 跑不动的大模型或堆砌无收益的技巧）。

---

## 二、 考场高频“抓包 AI”清单（随时留意并留痕！）

1. **切分与预处理泄漏**：AI 默认写 `train_test_split(shuffle=True)` 或先对全量 `df` 做 `StandardScaler`；
2. **漏查脏数据与泄漏列**：漏删精确重复行、漏删 `casual+registered=cnt` 这类目标拆分列；
3. **指标偷懒或公式写混**：不平衡任务只报 Accuracy、混写 MSE 与 RMSE、或忘了 `expm1` 还原回物理单位；
4. **算力失控**：CPU 环境下写 50 epoch 大网络，或者无 `user_id` 时胡乱推荐 GRU；
5. **只画图不解读 / 堆技巧无反馈**：画完对抗验证 AUC 很高却不分析漂移列，或者把 L1 搜参下限设太高导致 0 个归零看不出区别；
6. **结论盲目吹牛**：夸模型“泛化极好”，被你打断要求结合 3 个错例与 OOD 场景客观写短板。

---

## 三、 如何把“负结果”写成满分科学分析？

考场上如果遇到 **① Improved 跑不过 Baseline**，或 **② 某项高级修复（如滑动去均值 / 强 L1 稀疏）反而掉分**：
1. 先花 3 分钟排 Bug（查 `model.eval()`、`StandardScaler`、`expm1` 还原、离群点指数爆炸、学习率）；
2. 如果确认无 Bug 依然掉分 → **绝对不要造假或藏起来！**
3. **高分写法**：把“提出假设 → 实验测试 → 观察到负反馈（精确报出 Val 指标变化）→ 分析背后原因（如样本小高容量模型过拟合 / PCA 特征正交删列伤信号 / 滑动去均值抹掉绝对水平信号）→ 果断否决该方案并采纳实测有效方案”完整写进 Notebook——这恰恰是最顶级的批判性思维！

---

## 四、 考场突发状况应急救援树

```text
突发意外！2 分钟冷静止损：
├─ [训练太慢，只剩 40 分钟还没跑完 Improved]
│   └─ 立刻点停止！图像切“冻结 ResNet18 提特征 + sklearn Logistic/MLP”；时序/表格降 epoch 到 10–15 或用 Ridge+MLP
│      原则：完整的 6 节闭环（含 3 错例 + 4 维讨论）永远比一个跑不完的大模型分数高！
├─ [爆内存 OOM]
│   └─ batch_size 砍半（64->32->16），评估全包 with torch.no_grad():，降分辨率，del model; torch.cuda.empty_cache()
├─ [Kaggle 下载认证卡壳 > 5 分钟]
│   └─ 查 torchvision.datasets 是否自带，或本机下载 zip 直接拖进 Colab 左侧文件栏 / Google Drive 挂载
└─ [Colab 断连变量清空]
    └─ 靠干净的顺序代码直接 Runtime -> Restart session and run all 一键恢复
```

---

## 五、 交卷前 15 分钟终检 Checklist（105–120 min）
- [ ] 点击 Colab **`Runtime -> Restart session and run all`**，确保从第 1 格到最后 1 格**零报错**跑通；
- [ ] 核对最终输出是否全部显示：切分与不平衡/分布摘要、Train/Val 曲线、Test 最终指标（只报一次）、至少 3 个失败案例及分析、完整 4 节 Method Discussion；
- [ ] 导出/保存从第一句 Prompt 到定稿的**完整 AI 对话记录**（保留你纠错改代码的轮次），随 Notebook 一并提交！
