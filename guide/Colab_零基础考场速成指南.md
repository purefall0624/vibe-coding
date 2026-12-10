# Google Colab 零基础考场速成指南（含数据导入、权重下载与避坑）

> **一句话理解 Colab**：它就是 Google 免费借给你的一台**装好 Python、PyTorch、sklearn、pandas 的云端 Linux 电脑**，打开浏览器就能写代码和 Markdown 报告，而且在 Google 机房里**下载数据集和预训练权重极快（秒级）**。

---

## 一、 5 分钟上手基本操作

1. **打开与新建**：
   - 浏览器打开 [colab.research.google.com](https://colab.research.google.com)，登录你的 Google 账号。
   - 点左上角 **`File → New notebook`** 新建笔记本；点左上角文件名（如 `Untitled0.ipynb`）改名（例如 `Final_Exam_Li.ipynb`）。
2. **两种格子（Cell）**：
   - **`+ Code`（代码格）**：写 Python 代码；在格子里写 **`!` 开头的命令**就是运行 Linux 终端命令（例如 `!ls`、`!unzip`、`!pip install`）。
   - **`+ Text`（文字格）**：写 Markdown 标题、分析报告和 `Method Discussion`（双引号/井号排版，右边实时预览）。
   - **最常用快捷键**：按 **`Shift + Enter`** 运行当前格并自动跳到下一格。
3. **切换 GPU / CPU**：
   - 顶部菜单点 **`Runtime → Change runtime type`**（代码执行程序 → 更改运行时类型）。
   - 硬件加速器选 **`T4 GPU`** 点保存；如果提示 GPU 暂时不可用/排队，**立刻切回 `CPU`**（按我们准备的轻量路线，CPU 照样拿高分！）。
   - 第一个代码格先跑 `import torch; print(torch.cuda.is_available())` 确认当前是不是 GPU。
4. **常用包不需要重装**：
   - Colab 默认**已经装好了** `numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, statsmodels, torch, torchvision, timm`。
   - 万一缺某个小包，在代码格里运行一行：`!pip install -q 包名`（`-q` 表示安静模式不刷屏）。

---

## 二、 考场导入数据的 4 种方式（按最快到最稳排序）

### 方式 1：用 `kagglehub` 一行下载 Kaggle 数据集（遇到 PDF 那种 Kaggle 链接首选！）
无需手动折腾 `kaggle.json`（公开数据集大多支持免密直接拉取）：
```python
!pip install -q kagglehub
import kagglehub, os

# 把 Kaggle URL 里 datasets/ 后面的 "作者/数据集名" 填进去即可
path = kagglehub.dataset_download("waseemalastal/the-oxford-flowers-102-dataset")
print("Dataset downloaded to:", path)
print("Files:", os.listdir(path))
```

### 方式 2：直接用 `torchvision.datasets`（经典图像数据集 1 行搞定）
比如 PDF 样例里的 Oxford Flowers 102，PyTorch 官方库直接自带：
```python
from torchvision import datasets

# 自动下载并按官方标准分好 train / val / test！
train_ds = datasets.Flowers102(root="/content/data", split="train", download=True)
val_ds   = datasets.Flowers102(root="/content/data", split="val",   download=True)
test_ds  = datasets.Flowers102(root="/content/data", split="test",  download=True)
print(len(train_ds), len(val_ds), len(test_ds))
```

> [!IMPORTANT]
> torchvision 的官方切分是 **train 1020 / val 1020 / test 6149**：train 和 val **每类各 10 张（完全均衡）**，题目说的 40–258 张/类的不均衡几乎全部落在 test。这会直接影响你的方法论：① class weight 在这个 train 上无作用；② 必须在 EDA 里分别统计 train/val/test 的类别分布并写清楚；③ Kaggle 版本的目录结构可能不同，一律以你实际加载到的 split 统计为准。

### 方式 3：题目给了直链 URL（如 UCI / GitHub / 学校网盘直链）
用 `!wget` 直接从云端机房秒下，再解压到 `/content/data`：
```python
!mkdir -p /content/data
!wget -q -O /content/data/dataset.zip "这里填数据下载链接"
!unzip -q -o /content/data/dataset.zip -d /content/data
!ls -lh /content/data
```

### 方式 4：手动上传 / 挂载 Google Drive（万能兜底）
- **文件很小（< 30 MB，比如单个 CSV）**：点界面最左侧的 **📁 文件夹图标** → 点左上角“上传”图标（或直接把电脑里的文件拖进去），路径就是 `/content/你的文件名.csv`。
- **文件很大（> 100 MB，比如几百 MB 图片包）**：
  1. 先把 zip 传到你的 Google Drive；
  2. 在 Colab 运行下面两行挂载网盘，并**先复制到 `/content/` 解压再读取**（⚠️ 千万别直接从 Drive 文件夹里逐张读几千张图片，I/O 会慢 20 倍！）：
```python
from google.colab import drive
drive.mount("/content/drive")  # 弹出授权框点允许

!mkdir -p /content/data
!cp "/content/drive/MyDrive/你的zip文件名.zip" /content/data/
!unzip -q -o /content/data/你的zip文件名.zip -d /content/data
!ls /content/data
```

---

## 三、 下载与使用预训练权重（1–2 秒搞定）

在 Colab 机房里，PyTorch 和 `timm` 会自动从官方 CDN 下载权重，**不需要任何代理或手动下载 `.pth` 文件**：

### 1. 用 `torchvision.models`（最标准、零依赖）
```python
import torch
import torch.nn as nn
from torchvision import models

# 自动下载 ImageNet 预训练 ResNet18 权重（约 45MB，Colab 约 1 秒下完）
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# 【CPU 极速方案】冻结骨干参数，只把最后一层换成你的类别数 num_classes
for param in model.parameters():
    param.requires_grad = False

num_classes = 102
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to("cuda" if torch.cuda.is_available() else "cpu")
```

### 2. 用 `timm`（想换 EfficientNet-B0 / ConvNeXt-Tiny 等现代轻量模型时）
```python
import timm

# 一行下载预训练权重并自动替换分类头为 num_classes
model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=102)
```

*(提示：如果用 **CPU 提特征缓存法**，把 `model.fc = nn.Identity()`，用 `with torch.no_grad():` 扫一遍 Train/Val/Test 提取出 `(N, 512)` 特征矩阵存成 numpy 数组，后面在特征上跑 `LogisticRegression` 或 2 层 MLP 只需几秒钟！)*

---

## 四、 新手必看 5 大避坑指南

1. **代码会自动保存，但 `/content/` 里的文件断连后会清空！**
   - 你的 `.ipynb` 笔记本默认自动保存在 Google Drive 的 `Colab Notebooks` 文件夹里，关掉网页也不会丢；
   - 但左侧 `/content/` 下的数据集和临时文件在**约 90 分钟无操作断开或重启运行时后会被清空**——所以务必把“下载/解压数据”写成第 1–2 个代码格，随时一键重跑即可恢复。
2. **禁止跳格乱序运行导致“隐形状态”**：
   - 新手常改完第 5 格又回头跑第 2 格，结果变量顺序全乱。
   - **交卷前 15 分钟必做动作**：点顶部菜单 **`Runtime → Restart session and run all`**，亲眼看着它从第 1 格到最后一格一路绿灯跑完，保证阅卷老师打开时 100% 可复现！
3. **跑代码卡死了怎么强制停止？**
   - 点当前代码格左上角旋转的 **停止方块 ⏹**；如果彻底卡死，点 **`Runtime → Interrupt execution`**（中断运行）或 **`Restart session`**。
4. **评估和推理务必包在 `with torch.no_grad():` 里**：
   - 否则 PyTorch 会把整个测试集的梯度计算图塞进显存/内存，直接把 Colab 搞崩溃（OOM）。
5. **考完怎么下载交卷？**
   - 点左上角 **`File → Download → Download .ipynb`**（下载包含所有代码、运行输出和图表的完整笔记本文件）；
   - 如果需要交 PDF 报告，点 **`File → Print → 保存为 PDF`**。

---

## 五、 考前 10 分钟热身演练（亲手点一遍就不慌了）

进考场前，打开 Colab 新建一个空白笔记本，花 10 分钟依次试跑下面 3 件小事：
1. 切换一次 `Runtime → Change runtime type`，看能不能拿到 `T4 GPU`，再切回 `CPU` 感受一下；
2. 试跑一次上面的 **`datasets.Flowers102`** 或 **`!wget` 下载 `hour.csv`**，确认数据下载解压顺畅；
3. 试跑一次 **`models.resnet18(weights=models.ResNet18_Weights.DEFAULT)`**，确认预训练权重秒下无报错，最后点一次 **`Restart session and run all`** + **`Download .ipynb`** 熟悉交卷动作。
