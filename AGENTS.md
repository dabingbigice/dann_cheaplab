# AGENTS.md · 项目必读与交接文档

> 适用对象：任何接手本项目的 Agent（Claude / GPT / 小浣熊 / 其他）。
> **接手后先完整读完本文，再改任何代码或数据。**
> 最后更新：2026-12-28（基于当时工作区实际文件逐项核对）。
> 约定：每次改动代码 / 数据 / 配置 / 结论后，请更新第 2 节「状态快照」和第 8 节「变更日志」，本文档是唯一权威说明。

---

## 0. 30 秒速览

| 项 | 内容 |
|---|---|
| 项目名 | `dann_cheaplab`（DANN + CheapLab） |
| 一句话 | 用自研轻量分割模型 **CheapLab**（DeepLabV3+ 变体）做「核桃仁 → 板栗仁」的**跨域二分类语义分割**（类别 0 背景 / 1 仁），域自适应用 **DANN**（梯度反转 + 域分类器） |
| 源域（有标注） | `VOCdevkit_1-2仁/` 4102 张核桃 1/2 仁，2048×1536，mask 像素值仅 {0,1} |
| 目标域（无标注） | `banli/` 1058 张板栗仁，**只有图片，没有 SegmentationClass** |
| 主训练脚本 | `train_dann_vis_target_cheap_two_domain.py`（最新，2026-01-17 修改，双域分类器，320×320，相对路径） |
| 上一版训练脚本 | `train_dann_vis_target_cheap.py`（2025-11-18，单域分类器，640×640，**路径写死 F:/H: 盘**） |
| 推理 | `predict_dann.py`（配置在 `Config` 类，需改 `model_path`）→ 输出 `*_mask_vis.png`（黑底红目标） |
| 表型提取 | `椭圆拟合.py`（输入 mask 图，输出 Excel + 可视化 + 报告） |
| 论文稿 | `20251015004.docx`（《基于轻量级CheapLab模型的核桃仁动态分级方法研究》，昆明理工大学） |
| ⚠️ 关键事实 | ① **仓库里没有任何 `.pth` 权重**（`logs/` 被 `.gitignore`，当前目录也不存在）；② 当前机器**未安装 torch**，训练/推理**未在本机验证**；③ `DeepLab.forward` 有一处未初始化属性 bug（§6.1）；④ Git 有大量未提交变更，**禁止 reset/clean/checkout** |

---

## 1. 项目定位与背景

- 课题来源：论文稿 `20251015004.docx`。论文提出 **CheapLab** 轻量分割模型（GhostNet 式骨干 + DSWTConv 小波卷积 ASPP + LRSA 局部自注意力），在核桃仁上 MIoU 98.04%、体积 1.62 MB、FLOPs 0.46 GFLOPs、参数量 0.40 M；并基于分割出的形态学参数做重量预测（R²=0.82、RMSE=0.22 g、重量系数 0.4536 g/cm²）与气吹式动态分级（1/2仁-优 / 1/2仁 / 1/4仁，准确率 76.19% / 95.71% / 95.71%，效率 142 g/min）。
- 本仓库 = 在 CheapLab 上继续做**跨域迁移**：源域核桃仁有标注，目标域板栗仁无标注，用 **DANN 域对抗**让模型适应板栗仁外观，再把分割掩码送进 `椭圆拟合.py` 提取板栗仁表型（面积、长短轴、周长、体积…）并导出 Excel。（「源域=核桃仁、目标域=板栗仁」依据论文对象与目录命名 `1-2仁`/`banli` 推断，仓库内没有 README 明文说明。）
- 命名对应：代码里的 `backbone="ghostnet"` 就是论文中的轻量骨干（GhostModule 堆叠，即论文所称 Cheap-S6），沿用 `ghostnet` 名字。
- 类别定义：**2 类**（`num_classes=2`）：`0=背景`，`1=仁`。所有 mask 均为 8 位单通道 PNG，像素值只有 0/1。

---

## 2. 当前状态快照（2026-12-28）

| 维度 | 状态 |
|---|---|
| Git HEAD | `6279cee 项目全面纳入 Git 管理`（2026-12-28）。工作区**干净**；大型数据集（`VOCdevkit_1-2仁/`、`banli/`、`1-2仁/`、`target_voc/`、`datasets/`）、运行产物（`output_masks/`、`.test/`、`logs/`、`*.pth`）、`kaggle-studio/state/`、`.idea/` 等已由 `.gitignore` 排除；本地领先 `origin/master` 1 个提交（推送需配置 GitHub 凭据） |
| 最近修改时间 | 主训练脚本 `train_dann_vis_target_cheap_two_domain.py` 2026-01-17；`test.xlsx` / `.test/` 2026-06-25；其余多为 2025-11 |
| 权重 | **无**（`find . -name "*.pth"` 为空；`logs/`、`model_data/` 均不存在） |
| 运行环境 | 当前机器无 torch（`python -c "import torch"` 失败）；无 `requirements.txt`（已删除，内容见 §5.1） |
| 训练可用性 | 静态阅读通过；**未实跑**。已知会阻断运行的问题见 §6.1 / §6.2 |
| 推理可用性 | 需先准备权重并改 `predict_dann.py` 的 `Config`，否则必然失败（`model_path` 指向不存在的文件） |
| 表型脚本 | `椭圆拟合.py` 逻辑完整、已有成功产物（`板栗特征统计.xlsx` 1059 行、`test.xlsx` 1 行） |
| Kaggle 云端工具 | `kaggle-studio/` 从 `D:\video-studio-shortdrama` 独立复制并隔离：端口 **8801**（源项目 8800），state/cred/skill/邮件配置在 `%USERPROFILE%\.workbuddy\skills\dann-kaggle\`（新目录，未导入账号），Kaggle kernel 名 `dann-cheaplab-gen`；已改造为 **DANN CheapLab 云端训练控制台**（`/train`）：`train_notebook.py` / `train_engine.py` / `train_bridge.py` / `train_routes.py` / `train.html`，流程=打包上传数据集 → 推送训练 Notebook 到 Kaggle GPU → Jupyter 直连实时拉取进度/日志/权重/可视化到 `logs/cloud/<job_id>/`；本机无 torch，未实跑云端训练（详见 `kaggle-studio/训练控制台说明.md`） |

---

## 3. 目录与文件地图

### 3.1 核心脚本（按重要性）

| 文件 | 作用 | 备注 |
|---|---|---|
| `train_dann_vis_target_cheap_two_domain.py` | **当前主训练脚本**。DeepLabDANN（双域分类器：backbone 96ch + ASPP 128ch）+ 源/目标双 DataLoader + 每 epoch 可视化 + 每 10 epoch 源域 mIoU | 相对路径 `VOCdevkit_1-2仁` / `banli`；320×320；300 epoch |
| `train_dann_vis_target_cheap.py` | 上一版单域分类器 DANN（仅 backbone 96ch 一个域分类器） | 640×640；500 epoch；`source_VOCdevkit_path`、`target_VOCdevkit_path` **写死为 `F:\BaiduNetdiskDownload\VOCdevkit_1-2仁` 与 `H:\板栗\VOCdevkit`**，跑之前必须改 |
| `predict_dann.py` | 推理脚本：加载 `DeepLabDANN` 权重 → 批量预测 → 保存 `*_mask_vis.png` | 配置在 `Config` 类；`__main__` 里 `batch_image_dir="test"`、`save_mask_dir="test"` |
| `train_dann_predict.py` | 另一份推理/可视化脚本（含单图/视频/摄像头/FPS/dir 模式、类别统计） | 配置写死 `dir_origin_path='F:\BaiduNetdiskDownload\胡桃仁-3-23\二路'`、`num_classes=3`；当前基本不用 |
| `椭圆拟合.py` | 表型提取：读 mask → 形态学闭运算 → 最大轮廓 → `cv2.fitEllipseDirect` → 标定换算 → Excel + 可视化 + 报告 | 入口在 `__main__`；标定系数 `PX_AREA = 69.27/2048/1536`、`PX_LONG = sqrt(PX_AREA)`、`H_THICKNESS=5.0` |
| `json_to_dataset.py` | labelme JSON → VOC 格式 jpg + png（`datasets/before` → `datasets/JPEGImages` & `datasets/SegmentationClass`） | `classes = ["_background_","hutao_all"]`；需 `labelme==3.16.7` |
| `voc_annotation.py` | 由 `SegmentationClass` 生成 `ImageSets/Segmentation/{trainval,train,val,test}.txt`（9:1） | ⚠️ 路径写死 `F:\BaiduNetdiskDownload\VOCdevkit_1-2仁`，且 `ftrain` 的输出路径被改成 `'banli/VOC2007/ImageSets/Segmentation/train.txt'`（子目录 bug），见 §6.4 |
| `get_miou.py` | 原版 mIoU 评估（走 `deeplab.py` → `DeepLab.forward`） | ⚠️ 受 §6.1 bug 影响；`num_classes=21`、VOC 类别，未适配本项目 |
| `deeplab.py` / `predict.py` | 上游 bilibili 仓库的 DeepLabV3+ 推理封装（`DeeplabV3` 类） | 已改成 `ghostnet`/`num_classes=3`/`input_shape=[320,320]`；受 §6.1 影响 |
| `train.py` + `utils/utils_fit.py` | 上游原版训练脚本（无 DANN、无目标域） | 受 §6.1 影响；本项目未使用 |
| `summary.py` | 看网络结构/参数量/FLOPs（thop + torchsummary） | 默认 `mobilenet`、21 类，需自行改 |
| `图片裁剪.py` | 中心裁剪到指定尺寸（默认 1024×768） | `__main__` 写死 `H:\板栗\VOCdevkit\...`，目标 1600×1024 |
| `filename_update.py` | 把 `.JPG` 改小写 `.jpg` | 工具 |
| `utils_rename_data.py` | 批量重命名图片为 `前缀+序号` | 工具 |
| `utils_getdata_txt.py` | 提取文件夹图片名（无后缀）写 txt | 工具，可用于生成 ImageSets |

### 3.2 模型与网络

| 文件 | 内容 |
|---|---|
| `nets/deeplabv3_plus.py` | **当前使用**。含 `ResNet18`、`ResNet34`、`MobileNetV2`、`ASPP`、`ASPP_wt`、`GhostModule`、`GhostNet`、`LRSA`（本地定义）、`DeepLab`。`DeepLab(backbone="ghostnet")` = GhostNet + ASPP_wt + shortcut_conv + cat_conv + cls_conv |
| `nets/deeplabv3_plus_clear.py` | 同结构的另一版本，`aspp_lrsa` **启用**（LRSA 在 ASPP 前）。当前脚本未 import 它；可作为修 §6.1 的参考 |
| `nets/deeplabv3_plus_1.py` | 精简旧版（MobileNetV2 + ASPP + DeepLab，189 行），未使用 |
| `nets/LRSAmodule.py` | LRSA 局部区域自注意力（patch_divide/patch_reverse/Attention/LRSA） |
| `nets/WTConv_module.py` | 小波变换卷积 `WTConv2d`（`pywt`），ASPP_wt 与 cat_conv 用 |
| `nets/deeplabv3_training.py` | `CE_Loss` / `Focal_Loss` / `Dice_loss` / `weights_init` / `get_lr_scheduler` / `set_optimizer_lr` |
| `nets/mobilenetv2.py`、`nets/xception.py` | 上游 backbone 定义（`ghostnet` 不用它们，但 import 时仍会加载） |

### 3.3 数据工具与通用工具

| 文件 | 作用 |
|---|---|
| `utils/dataloader.py` | `DeeplabDataset(annotation_lines, input_shape, num_classes, train, dataset_path, is_target=False)`；源域读 `SegmentationClass/*.png`，目标域（`is_target=True`）**不读 mask，生成全 0 虚拟标签**；训练增强：缩放/长宽扰动(0.25~2)、翻转、灰条填充(128)、高斯模糊、±10° 旋转、HSV 色域；返回 `(jpg, png, seg_labels, name)` |
| `utils/utils.py` | `cvtColor`、`resize_image`、`seed_everything`、`show_config`、`download_weights`、`preprocess_input`。⚠️ 文件里 `preprocess_input` **定义了两次**，后者覆盖前者：生效的是 **`image /= 255.0`**（不是 ImageNet 标准化），与推理脚本一致 |
| `utils/callbacks.py` | `LossHistory`（tensorboard + `epoch_loss.txt`/`epoch_val_loss.txt`/`loss.png`）、`EvalCallback`（每 `period` epoch 在源域 val 上算 mIoU，写 `epoch_miou.txt`，临时目录 `.temp_miou_out`） |
| `utils/utils_metrics.py` | `compute_mIoU` / `show_results` 等 mIoU 计算 |
| `utils/utils_fit.py` | 上游 `fit_one_epoch`（train.py 用） |
| `.gitignore` | 忽略 `logs/`、`model_data/`、`datasets/`、`VOCdevkit/`、`.temp_miou_out/`、`__pycache__/` 等（注意：`VOCdevkit_1-2仁/`、`banli/`、`target_voc/`、`1-2仁/` **不在**忽略列表，已被 git 跟踪/待提交） |

### 3.4 数据资产（均已逐项核对）

| 目录 | 图片 | 掩码 | ImageSets | 说明 |
|---|---|---|---|---|
| `VOCdevkit_1-2仁/VOC2007/` | 4102 jpg（另有 1 个 README.md） | 4101 png（另有 1 个 README.md） | `train.txt` 3246、`val.txt` 811、`trainval.txt` 4054、`train_all.txt` 3290、`test.txt` 0 | **源域主数据**，2048×1536，mask {0,1}。train∩val=0；有 1 张图无 mask |
| `1-2仁/VOC2007/` | 1196 jpg | 1196 png | `train.txt` 956、`val.txt` 240、`trainval.txt` 1196、`test.txt` 0 | 源域子集（1196 个名字全部包含在 `VOCdevkit_1-2仁` 中） |
| `banli/VOC2007/` | 1058 jpg | **无 SegmentationClass** | `train.txt` 1058 | **目标域主数据**（板栗仁），仅图片 |
| `target_voc/VOC2007/` | 735 jpg（+40 个 json） | 25 png | `train.txt` 735、`train_labeled.txt` 25、`train_unlabeled.txt` 710 | 目标域精选子集（735 个名字全部来自 banli）。25 张有标注；**这 25 张的 mask 与源域同名 mask 逐像素一致**，且 25 张全部在源域目录有同名图+mask |
| `datasets/` | `JPEGImages` 363 jpg + 32 json；`before/` 348 jpg + 47 json | 47 png | — | labelme 标注工作区（`json_to_dataset.py` 的输入 `datasets/before`、输出 `datasets/JPEGImages` / `datasets/SegmentationClass`）。47 张 mask 包含 target_voc 的 25 张 |
| `test/` | `photo_20251123_173328_667579.jpg` + `photo_20251123_173328_667579_mask_vis.png` | — | — | 推理+表型测试样例 |
| `img/` | `street.jpg` | — | — | 上游 FPS 测试图 |

> 源域与目标域有 47 个同名文件（`banli` 与 `VOCdevkit_1-2仁` 交集 47），且这 47 个在源域都有 mask。这是「把部分目标域样本混进源域列表」做法的数据基础（见 §4.2 的 `TARGET_FILENAMES`）。

### 3.5 产物与中间文件

| 路径 | 内容 |
|---|---|
| `output_masks/` | 1059 张 `*_mask_vis.png`（推理可视化：黑底 + 红色目标 `(0,0,255)`），来自历史预测 |
| `板栗特征统计.xlsx` | 1059 行 × 14 列，`椭圆拟合.py` 对 `output_masks` 的输出（列：文件名、像素面积、标定面积、长半轴(a)、短半轴(b)、长轴全长(L)、宽轴全长(W)、椭圆周长、ab算术均值、ab几何均值、体积(vops)、体积(voos)、像素标定系数(面积)、像素标定系数(长度)） |
| `板栗特征汇总.xlsx` | 1059 行 × 14 列，在特征基础上加了人工称重列 `g`（10.0~40.41 g）和 `time`（采集时间）；1058 行对应 banli 图片，1 行 `photo_20251118_154950_045725.jpg` 不在 banli 目录 |
| `核桃特征统计.xlsx` | 1055 行 × 24 列（含形状索引 SI、ET、EV、球形度、圆度比、几何平均直径、表面积等），由**旧版/扩展版特征脚本**产出；当前 `椭圆拟合.py` 只输出 14 列特征，若要复现 24 列需补代码 |
| `batch_processing_report.txt` | 2025-11-19 批量椭圆拟合报告：1055 文件全部成功 |
| `.test/` | 8 个文件：`batch_processing_report.txt` + 7 张 `result_*_mask_vis.png`（2026-06-25 用 `test/` 跑 `椭圆拟合.py` 的产物；因输入目录混入原图 `.jpg` 导致 1 个「无效轮廓」失败） |
| `test.xlsx` | 2026-06-25 那次 `椭圆拟合.py` 的输出（1 行） |
| `ellipse_result.png` | 单张椭圆拟合可视化示例（2025-11-19） |
| `20251015004.docx` | 论文稿（198 段 + 4 表；图表为外部链接图片） |
| `.idea/` | PyCharm 配置（非代码） |
| `.box-agent/`、`.box-agent-scratch/` | Agent 运行时目录，**不要提交、不要当项目内容** |

---

## 4. 技术方案

### 4.1 分割模型 CheapLab（`nets/deeplabv3_plus.py` → `DeepLab(backbone="ghostnet")`）

```
输入 3×H×W (已 /255 归一化，ImageNet mean/std 未启用)
└─ backbone: GhostNet  → 返回 (low_level_features, x)
   features = [Conv3x3(3→16,s2), GhostModule(16→24,s2), GhostModule(24→32),   ← low_level 取前 3 段输出(32ch)
               GhostModule(32→64,s2), GhostModule(64→96), GhostModule(96→160,s2), GhostModule(160→320)]
   adjust_low: 1x1 Conv(32→12)+BN+ReLU   → 12ch 低层特征
   adjust_x  : 1x1 Conv(320→96)+BN+ReLU  → 96ch 高层特征（DANN 的 backbone 域分类器接这里）
└─ aspp: ASPP_wt(dim_in=96, dim_out=128)
   5 个并行分支：1×1 Conv；WTConv2d(k=3/5/7/9)+1×1 Conv，每支输出 128ch → cat(640) → 1×1 Conv(640→128)
└─ shortcut_conv: 1×1 Conv(12→24)+BN+ReLU
└─ 上采样 aspp 输出到低层尺寸 → cat(128+24=152)
└─ cat_conv: WTConv2d(152→152)+BN+ReLU → 1×1(152→256)+BN+ReLU → WTConv2d(256→256)+BN+ReLU → 1×1(256→128)+BN+ReLU+Dropout(0.1)
└─ cls_conv: 1×1 Conv(128→num_classes)
└─ 双线性上采样回原图尺寸（align_corners=True）
```

要点：
- `GhostModule`：主路径 1×1 Conv 生成 `ceil(oup/2)` 通道，再 3×3 depthwise 生成另一半，拼接后裁到 `oup`。
- `WTConv2d` 在 `nets/WTConv_module.py`（Haar 小波分解 + 多尺度 depthwise 卷积 + 逆变换），依赖 `pywt`。
- `LRSA`：`nets/LRSAmodule.py` 有实现，`nets/deeplabv3_plus.py` 里也有一份本地 `LRSA` 定义；但 **`DeepLab.__init__` 中 `self.aspp_lrsa` 被注释掉了**（`forward` 却还在调用它 → 见 §6.1）。`nets/deeplabv3_plus_clear.py` 是启用 `aspp_lrsa` 的版本。
- 训练/推理预处理均为 `x/255.0`（`utils.utils.preprocess_input` 最终生效版本），无 mean/std。

### 4.2 DANN 域自适应（两个版本对比）

| | `train_dann_vis_target_cheap.py`（旧） | `train_dann_vis_target_cheap_two_domain.py`（**现用**） |
|---|---|---|
| 域分类器 | 1 个：`DomainClassifier(96)`（GAP → Linear(96→2)）接在 **backbone 输出**（经 GRL） | 2 个：`domain_classifier_backbone`(96ch) 接 backbone 输出；`domain_classifier_aspp`(128ch) 接 **ASPP 输出（上采样到低层尺寸后）**；均经 GRL |
| 域分类器结构 | `AdaptiveAvgPool2d(1)` → `Linear(in,2)` | GAP → `Linear(in,512)` → 拼 `[CLS]` token + 正弦位置编码 → `TransformerEncoder(d_model=512, nhead=8, 6 层, ff=1024, dropout=0.2, batch_first=True)` → 取 CLS → `Linear(512→1024)→ReLU→Dropout→Linear(1024→2)` |
| 前向返回 | `mode='train'` → `(seg, domain)`；否则 `seg` | `mode='train'` → `(seg, domain_backbone, domain_aspp)`；否则 `seg` |
| 总损失 | `seg_loss + λ·(CE_dom_src + CE_dom_tgt)` | `seg_loss + λ·[(CE_bk_src+CE_bk_tgt) + (CE_aspp_src+CE_aspp_tgt)] / 2` |
| GRL α | `α = 2/(1+exp(-10·epoch/UnFreeze_Epoch)) - 1`（0→2） | 同左 |
| `λ`（`lambda_domain`） | 0.5 | 0.5 |
| 输入尺寸 | 640×640 | 320×320 |
| Epoch / batch / workers | 500 / 4 / 4 | 300 / 4 / 2 |
| 数据路径 | `F:\BaiduNetdiskDownload\VOCdevkit_1-2仁`、`H:\板栗\VOCdevkit`（写死） | `VOCdevkit_1-2仁`、`banli`（相对） |
| `TARGET_FILENAMES` | 25 个（= `target_voc/train_labeled.txt` 全部） | **仅 3 个**：`photo_20251115_114427_492863`、`photo_20251118_155112_981592`、`photo_20251118_155326_670478`（均在源域 `train.txt` 中） |

核心逻辑：
- **分割损失只算源域**：`compute_segmentation_loss(seg_output_source, pngs_source, weights=ones, num_classes=2, dice_loss=False, focal_loss=False)` = 带权 CE（`weights` 恒为 `[1,1]`，可忽略；dice/focal 开关默认关）。
- **目标域只参与域对抗**：`DeeplabDataset(..., is_target=True)` 不读 mask，生成全 0 虚拟标签（不参与分割损失）。
- **`TARGET_FILENAMES` 的作用**：源域 batch 中若出现这些文件名，把其域标签从 0 改成 1（即「混进源域列表的目标域样本」按目标域算）。硬编码在文件顶部，**换数据/换混合名单时必须同步改**（否则域标签错）。
- **DataParallel**：单卡也用 `torch.nn.DataParallel` 包装 `model_train`；`torch.save(model.state_dict())` 保存的是**未包装的 `model`**（键无 `module.` 前缀，但有 `deeplab.` 前缀）。
- **推理侧加载**：`predict_dann.py` 的 `DeepLabDANN` 内部 `self.deeplab = DeepLab(...)`，`forward` 直接调用 `deeplab.backbone/aspp/shortcut_conv/cat_conv/cls_conv` 并返回分割结果（**不经过 `DeepLab.forward`，所以不受 §6.1 影响**）；加载时兼容「直接匹配 / 去 `deeplab.` 前缀 / 加 `deeplab.` 前缀」，`strict=False`。
- **注意**：`predict_dann.py` 里 `domain_classifier_aspp = DomainClassifier(12)`（应为 128），但因推理不调用域分类器且 `strict=False`，仅会打印未加载键，不影响分割。

### 4.2.1 目标域伪标签自训练 + 目标域评估（v2，2026-12-29）

原版只在源域算分割损失，目标域仅参与域对抗；验证也只算源域 mIoU，**无法量化板栗（目标域）效果**。v2 在 `train_dann_vis_target_cheap_two_domain.py` 里新增：

| 配置项（`__main__` 内，Notebook 可覆盖） | 默认 | 作用 |
|---|---|---|
| `use_target_pl` | `True` | 是否启用目标域伪标签自训练 |
| `pl_start_epoch` | `2`（本轮云端设 3） | 从第几个 epoch（0 起）开始启用，之前是纯 DANN 基线 |
| `pl_weight` | `1.0` | 伪标签损失权重 |
| `pl_thresh_bg` / `pl_thresh_fg` | `0.95` / `0.80` | 背景 / 前景（板栗）类像素的置信度阈值 |
| `pl_fg_weight` | `3.0` | 前景伪标签像素权重（板栗像素只占 ~14%，防止被背景主导） |
| `target_val_dir` | `''` | 目标域带标注验证集（VOC 格式目录），空 = 不评估；云端挂载 `labkust/banli-val25` |
| `target_val_tta` | `True` | 目标域评估启用多尺度(0.75/1.0/1.25) × 水平翻转 TTA |
| `bn_recal_steps` | `50` | 每轮评估前用多少个源域训练 batch 重校准 BN running stats（0=关闭） |

实现要点：
- **伪标签**：复用目标域已有的前向输出 `seg_output_target`（不增加一次前向），`softmax → max` 得置信度与伪标签；按类别取阈值（前景阈值更低，鼓励召回板栗）；`valid = conf ≥ thr`；损失为仅在置信像素上的加权 CE（`pl_fg_weight` 加权前景），`pl_loss = Σ(ce·w)/Σw`，加到总损失 `loss += pl_weight·pl_loss`。
- **退化批次过滤**：`valid_ratio < 0.05` 或 `fg_ratio < 0.002` 或 `fg_ratio > 0.85` 的 batch 不参与自训练，避免确认偏差把模型带成"全背景"。
- **目标域评估**：`evaluate_target(model, target_val_dir, ...)` 读 `VOC2007/ImageSets/Segmentation/train_labeled.txt`（25 张板栗图），TTA 推理后按原图尺寸算每类 IoU，日志打印 `Target mIoU: xx | class IoU: bg, fg | fg IoU: xx`，并写 `loss_*/epoch_target_miou.txt`。
- **数据集**：25 张带标注板栗图（`target_voc/VOC2007` 的 JPEGImages+SegmentationClass+train_labeled.txt）打成 `banli-val25` 上传为 Kaggle 数据集 `labkust/banli-val25`，提交时作为第 3 个 `datasetDataSources` 挂载（`target_val_dataset` 配置项）。
- **Notebook/控制台**：`kaggle-studio/train_notebook.py` 新增 8 个 patch 与 `_resolve_mount` 顶层化；`train_bridge.py` 的 `DEFAULTS` / `set_config` / `submit` / `_run_job`（`nb_cfg` + `dataset_sources`）已打通。

**踩坑：BN running stats 被目标域前向带偏**。训练时每个 step 源域、目标域各前向一次，两路都更新同一套 BN running stats；跑 `tr_20261229-181308`（30 epoch、batch 8）到第 4-5 epoch 时出现「train 态像素准确率 0.99 / eval 态 0.60」的失配（在会话里用同一份 ep005 权重实测：eval 0.6028 vs train 0.9931），验证 loss 飙到 0.95、目标域 mIoU 掉到 21.99%——是评估假象不是模型崩。修复：每轮训练结束后、验证前调用 `recalibrate_bn(model_train, gen_source, steps=bn_recal_steps)`（no_grad 跑源域训练 batch 刷新 BN 统计，不改权重）。该轮已取消（epoch 5 停止，会话已关闭）。

**目标域 mIoU 实测轨迹（labkust/banli-val25，25 张带标注板栗图，TTA）**

| 任务 | 配置 | 目标域 mIoU（前景 IoU） |
|---|---|---|
| `tr_20261229-192242` | λ=0.5，伪标签 w=1.0、阈值 bg .95/fg .80、从 epoch 4 起；BN 已校准 | ep1 **90.53%(83.99)** → ep2 77.54%(63.81) → ep3 70.27%(53.33) → ep4 43.97%(15.27) → ep5 67.88%(50.20) |
| 同上，源域 mIoU | 同上 | ep5 94.64%（BN 修复后正常） |

结论：**图像级域对抗（GRL+两个域分类器）在 30 epoch 尺度下 alpha 升得太快（ep4 α=0.46、ep5 α=0.58），源域越训越好但目标域持续掉点**；激进伪标签（w=1.0、阈值 0.80）会把已退化的目标域预测当伪标签，导致前景 IoU 从 53% 崩到 15%（背景主导的确认偏差）。后续又跑了两次温和配置（λ=0.2、伪标签 w=0.3、阈值 bg 0.98/fg 0.90），第 2 epoch 板栗 mIoU 分别为 61.08%（`tr_20261229-202707`，8 epoch 压缩了 alpha 斜坡）和 67.38%（`tr_20261229-205430`，alpha_ramp_epochs=300）；再跑对照（`tr_20261229-212431`：**λ_domain=0、关伪标签**、3 epoch）得到 **91.28% → 95.77% → 80.50%**。

**结论（截至 2026-12-29）**
- 图像级域对抗（GRL + 两个域分类器）在本任务短训尺度下**伤目标域**：开对抗时目标域 mIoU 从 90.5 一路掉到 70.3（ep3）；关掉对抗（λ=0）后 3 个 epoch 为 91.28 → 95.77 → 80.50。
- 伪标签自训练（当前实现，即使 w=0.3、阈值 0.90/0.98）也会掉点（88.85 → 61.08）；需要改成 teacher（EMA/最佳权重）或类别平衡设计再试。
- 25 张验证图指标有噪声：同一份 ep003 权重在不同 BN 校准随机子集下 mIoU 为 80.50 / 81.03 / 84.59 / 83.16（±2~4 分），且 3 epoch 内 ep2→ep3 的 15 分波动需更大验证集确认。
- 建议后续：`lambda_domain=0`（或极小的 0.02~0.05）+ `use_target_pl=False`，先跑 10~20 epoch 确认趋势；再考虑换 pixel-level 对抗或 EMA teacher 伪标签。

另修复：`detect_image` 可视化用 `/255` 而训练/验证用 `preprocess_input`（ImageNet 标准化），导致可视化预测整体错位（提交 `e62c98d`）。

实测基线（`tr_20261229-181308`，labkust，30 epoch，batch 8，会话模式）：第 1 epoch 源域 Val Loss 0.172、源域 Class1 IoU 70.72%、**目标域 mIoU 81.42%（前景 IoU 68.53%）**；第 2、3 epoch 目标域 mIoU 69.20% / 75.47%（此时 BN 尚未失配）。

### 4.3 数据管线

- 数据集格式：VOC（`JPEGImages/*.jpg` + `SegmentationClass/*.png` + `ImageSets/Segmentation/*.txt`，txt 每行一个不带后缀的文件名）。
- 源域 Dataset：读图 + 读 mask → `get_random_data`（train 时随机缩放 0.25~2 / 长宽抖动 0.3 / 50% 水平翻转 / 灰条(128) 随机粘贴 / 25% 高斯模糊 5×5 / 25% ±10° 旋转 / HSV 抖动 hue .1 sat .7 val .3）→ 预处理 `/255` → mask `png[png>=num_classes]=num_classes` → one-hot（`num_classes+1` 通道）。val 走 `random=False`：等比缩放 + 灰条居中（BICUBIC / NEAREST，填充 128/0）。
- 目标域 Dataset（`is_target=True`）：同图增强，`png = Image.new('L', jpg.size, 0)`，`seg_labels = zeros(H,W,num_classes+1)`。
- 数据加载：`DataLoader(shuffle=True, batch_size=4, num_workers=2/4, pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate)`；`collate` 返回 `(images, pngs, seg_labels, names)`。
- 训练循环：`epoch_step = num_train // batch_size`（3246//4=811），`epoch_step_val = num_val // batch_size`（811//4=202）；源域迭代器按 epoch_step 取，目标域迭代器独立取（耗尽自动重建），**每 epoch 的迭代次数由源域决定**。
- 可视化（每 epoch，`local_rank==0`）：`logs/train_visual/epoch_N/{source,target}/<name>_comparison.jpg`（源域 40 张：原图/GT/预测三栏；目标域 40 张：原图/预测两栏）。⚠️ 每 epoch 要处理 80 张 2048×1536 图，**是训练耗时大头**，不想要可调小 `num_visual`。
- 评估：`EvalCallback(model, input_shape, num_classes, source_val_lines, source_VOCdevkit_path, log_dir, Cuda, eval_flag=True, period=10)` → 每 10 epoch 在源域 val 上算 mIoU，输出 `logs/loss_*/epoch_miou.txt`，临时预测写 `.temp_miou_out/`。

### 4.4 训练配置速查（现用 `two_domain` 脚本）

```python
Cuda=True; seed=11; distributed=False; sync_bn=False; fp16=False
num_classes=2; backbone="ghostnet"; pretrained=False; model_path=""
downsample_factor=16; input_shape=[320,320]
use_dann=True; lambda_domain=0.5
source_VOCdevkit_path='VOCdevkit_1-2仁'; target_VOCdevkit_path='banli'
Init_Epoch=0; Freeze_Epoch=50; UnFreeze_Epoch=300; Freeze_Train=False
Freeze_batch_size=4; Unfreeze_batch_size=4
Init_lr=5e-4; Min_lr=5e-6; optimizer_type="adam"; momentum=0.9; weight_decay=1e-4; lr_decay_type='cos'
save_period=1; save_dir='logs'; eval_flag=True; eval_period=10
dice_loss=False; focal_loss=False; num_workers=2
```

- 优化器实际用 **AdamW**（`optim.AdamW(..., betas=(0.9,0.9), weight_decay=1e-4)`），`params_to_optimize = model_train.parameters()`（含域分类器）。
- 学习率自适应裁剪：`Init_lr_fit = min(max(batch_size/16*Init_lr, 3e-4), 5e-4)`；batch_size=4 时实际 **lr=3e-4**；`Min_lr_fit = min(max(4/16*5e-6, 3e-6), 5e-6)=3e-6`；余弦退火按 `UnFreeze_Epoch=300`。
- 权重初始化：`pretrained=False` → `weights_init(model)`；`model_path` 非空时按 key 形状匹配加载（兼容 `deeplab.` 前缀）。
- 每 epoch 结束保存 `logs/pth/ep%03d-loss%.3f-val_loss%.3f.pth`；日志在 `logs/loss_%Y_%m_%d_%H_%M_%S/`（tensorboard、`epoch_loss.txt`、`epoch_val_loss.txt`、`loss.png`、`epoch_miou.txt`、`acc_epoch.txt`、`epoch_acc.png`、`epoch_domain_acc.png`）。
- 与论文的差异：论文写 320×320、batch 16、workers 4、Adam、lr 1e-5、120 epoch；当前脚本是 batch 4、AdamW、lr 3e-4、300 epoch、+DANN。论文指标（MIoU 98.04% 等）**不是**当前 DANN 脚本的结果，引用时勿混。

### 4.5 推理 → 表型提取链路

```
predict_dann.py (Config: model_path / num_classes=2 / backbone="ghostnet" / downsample_factor=16 / input_shape)
  └─ 等比缩放 + 居中黑边(0,0,0)填充 → /255 → softmax → argmax → 去 padding → cv2.resize(NEAREST) 回原尺寸
  └─ batch_predict(image_dir, save_dir) → 对每个非背景像素涂红 (0,0,255) → 保存 <name>_mask_vis.png
椭圆拟合.py
  └─ 读 mask（灰度）→ 7×7 椭圆核闭运算 ×2 → 非0像素数=实际面积 → 最大外轮廓 → cv2.fitEllipseDirect
  └─ 标定：面积×PX_AREA、长度×PX_LONG（mm 单位）→ 特征字典（14 列）→ Excel + result_*.png + batch_processing_report.txt
```

- `predict_dann.py` 的 `Config` 默认值（**必须按权重改**）：`model_path="logs/半监督_512_468_32张/pth/ep140-loss0.704-val_loss0.008.pth"`（不存在）、`input_shape=[512,468]`（非方；与训练脚本的 320/640 都不一致）、`num_classes=2`、`backbone="ghostnet"`、`downsample_factor=16`。
- `椭圆拟合.py` 的 `__main__` 当前：`input_folder="test"`、`output_dir=".test"`、`excel_output="test.xlsx"`、`PX_AREA=69.27/2048/1536≈2.202e-5 mm²/px`、`PX_LONG≈0.004693 mm/px`、`H_THICKNESS=5.0`。**标定系数只对 2048×1536 原始分辨率有效**（裁剪/缩放后的图必须重标）。
- 特征列（`extract_walnut_features`）：文件名、像素面积、标定面积、长半轴(a)、短半轴(b)、长轴全长(L)=2a、宽轴全长(W)=2b、椭圆周长（Ramanujan 近似）、ab算术均值、ab几何均值、体积(vops)=4/6·π·L·W²、体积(voos)=4/6·π·L²·W、像素标定系数(面积)、像素标定系数(长度)。（`h` 参数当前未参与计算。）

---

## 5. 如何运行（复现 / 继续开发）

### 5.1 环境

原 `requirements.txt`（已删，可从 `git show HEAD:requirements.txt` 取）：`torch, torchvision, tensorboard, scipy, numpy, matplotlib, opencv-python, tqdm, Pillow, h5py`。
当前代码实际 import 的第三方包：`torch`、`torchvision`、`numpy`、`Pillow`、`matplotlib`、`cv2`(opencv-python)、`tqdm`、`scipy`、`pywt`(PyWavelets)、`pandas`、`openpyxl`、`tensorboard`、`thop`+`torchsummary`(仅 summary.py)、`labelme==3.16.7`(仅 json_to_dataset.py)、`einops`/`functorch`。
环境注意：
- `nets/deeplabv3_plus.py` 与 `nets/LRSAmodule.py` 顶部写的是 `from functorch.einops import rearrange`（不是标准的 `from einops import rearrange`）。新环境若报 `ModuleNotFoundError`，请 `pip install einops` 并改为 `from einops import rearrange`。
- 需要 GPU（`Cuda=True`）；Windows 下脚本已设 `KMP_DUPLICATE_LIB_OK=TRUE`。
- `cv2.fitEllipseDirect` 需要 OpenCV 4.x。

### 5.2 训练（以现用 `two_domain` 为例）

```bash
cd <repo_root>
mkdir -p logs/pth          # ⚠️ 脚本不会自动创建 logs/pth，否则第 1 个 epoch 保存时 FileNotFoundError（见 §6.2）
# 1) 按需修改脚本 __main__ 顶部配置（路径已是相对路径，直接可跑）
python train_dann_vis_target_cheap_two_domain.py
# 2) 产出：logs/pth/epXXX-loss*.pth、logs/loss_<时间>/、logs/train_visual/epoch_N/{source,target}/
```
- 若用旧版 `train_dann_vis_target_cheap.py`：先把 `source_VOCdevkit_path` / `target_VOCdevkit_path` 改成当前机器路径（例如 `VOCdevkit_1-2仁` / `banli`）。
- 继续训练：把 `model_path` 指向已有 `.pth`，`Init_Epoch` 设为上次结束 epoch。
- 若要用 `deeplab.py` / `train.py` / `get_miou.py`：先修 §6.1。

### 5.3 推理

```python
# predict_dann.py → Config
model_path   = "logs/pth/epXXX-lossX.XXX-val_lossX.XXX.pth"   # 必填真实路径
input_shape  = [320, 320]     # 必须与训练一致（two_domain=320×320，cheap=640×640）
# __main__: batch_image_dir / save_mask_dir 改成目标目录
python predict_dann.py
```
输出 `<name>_mask_vis.png`（黑底红目标）。注意：`_preprocess_image` 用黑色填充 (0,0,0)+BILINEAR，而训练增强用灰条 (128,128,128)+BICUBIC；`VisualizationTool` 同样用黑填充+BILINEAR——与训练预处理不完全一致（见 §6.6）。

### 5.4 表型提取

```python
# 椭圆拟合.py → __main__
input_folder = "output_masks"   # 只放 mask 图（不要混入原图 jpg，否则报“无效轮廓”）
output_dir   = "batch_result_visual"
excel_output = "板栗特征统计.xlsx"
PX_AREA / PX_LONG / H_THICKNESS 按标定修改
python 椭圆拟合.py
```

### 5.5 数据维护

- 新增 labelme 标注：json + 原图放 `datasets/before/` → 改 `json_to_dataset.py` 的 `classes` → `python json_to_dataset.py` 生成 `datasets/JPEGImages` + `datasets/SegmentationClass` → 再按需整理成 `target_voc` / `VOCdevkit_*` 的 VOC 结构。
- 重新划分 train/val：用 `voc_annotation.py`（**先改其中的 `VOCdevkit_path` 和 `ftrain` 的路径**，见 §6.4）或直接手写 txt。
- 推理产物 → 特征表：`predict_dann.py` 输出到 `output_masks` → `椭圆拟合.py` 输入 `output_masks`。

### 5.6 新 Agent 上手自检（只读，不写文件）

```bash
ls                          # 应看到 nets/ utils/ train_dann_*.py predict_dann.py 椭圆拟合.py 等
find . -name "*.pth"        # 应无结果 → 权重需向项目负责人索取
python -c "import torch"    # 本机无 torch，需先装环境
# 数据核对（期望值）：
# VOCdevkit_1-2仁: 4102 jpg / 4101 png / train 3246 / val 811
# banli: 1058 jpg / 0 png；target_voc: 735 jpg / 25 png / labeled 25 / unlabeled 710
```

---

## 6. 已知坑与注意事项（按优先级）

### 6.1 【阻断】`DeepLab.forward` 引用了未初始化的 `self.aspp_lrsa`
`nets/deeplabv3_plus.py` 的 `DeepLab.__init__` 中 `self.aspp_lrsa = nn.Sequential(LRSA(...))` 被注释（约 668 行），但 `forward` 仍执行 `x = self.aspp_lrsa(x_aspp_before)`（约 722 行）→ 任何调用 `DeepLab.forward` 的代码都会 `AttributeError: 'DeepLab' object has no attribute 'aspp_lrsa'`。
- 受影响：`deeplab.py`（`DeeplabV3`）、`predict.py`、`get_miou.py`、`train.py`/`utils/utils_fit.py`、`summary.py`。
- 不受影响：两个 `train_dann_*.py` 与 `predict_dann.py` 的 `DeepLabDANN` 都直接调用子模块（`backbone/aspp/shortcut_conv/cat_conv/cls_conv`），**绕过了 `DeepLab.forward`**。
- 修法二选一：① 把 `forward` 里那行改成 `x = self.aspp(x_aspp_before)`（与 `train_dann_vis_target_cheap.py` 注释掉的写法一致）；② 取消 `__init__` 中 `aspp_lrsa` 的注释（与 `nets/deeplabv3_plus_clear.py` 一致，但会改变权重 key，加载旧权重需注意）。

### 6.2 【阻断】训练脚本不会创建 `logs/pth` 目录
`fit_one_epoch_dann` 里 `torch.save(..., os.path.join(save_dir, 'pth/ep%03d-...pth'))`，但全脚本只有 `logs/train_visual` 的 `makedirs`，没有 `logs/pth`。`logs/` 被 gitignore，新克隆仓库必然没有该目录 → 第 1 个 epoch 结束保存时 `FileNotFoundError`。**训练前先 `mkdir -p logs/pth`**（或补一行 `os.makedirs(os.path.join(save_dir,'pth'), exist_ok=True)`）。

### 6.3 权重与配置
- 仓库**没有** `.pth`；`predict_dann.py` 默认 `model_path` 指向 `logs/半监督_512_468_32张/pth/ep140-loss0.704-val_loss0.008.pth`，**该路径不存在**，直接运行会在 `torch.load` 报错。
- `predict_dann.py` 的 `input_shape=[512,468]`、`num_classes=2` 必须与权重训练时一致（two_domain=320×320，cheap=640×640）。
- 保存的是未包装 `model.state_dict()`（无 `module.` 前缀，有 `deeplab.` 前缀）；`predict_dann.py` 已做前缀兼容，但若换成别的加载代码需注意。

### 6.4 写死的绝对路径（换机器必改）
| 文件 | 写死路径 |
|---|---|
| `train_dann_vis_target_cheap.py` | `F:\BaiduNetdiskDownload\VOCdevkit_1-2仁`、`H:\板栗\VOCdevkit` |
| `voc_annotation.py` | `VOCdevkit_path='F:\BaiduNetdiskDownload\VOCdevkit_1-2仁'`；且 `ftrain` 输出写成 `'banli/VOC2007/ImageSets/Segmentation/train.txt'`（会写到不存在的子目录，应改回 `os.path.join(saveBasePath,'train.txt')`） |
| `图片裁剪.py` | `H:\板栗\VOCdevkit\VOC2007\JPEGImages`、输出 `H:\板栗\VOCdevkit\1600_1024` |
| `train_dann_predict.py` | `dir_origin_path='F:\BaiduNetdiskDownload\胡桃仁-3-23\二路'`、`num_classes=3`、`model_path="logs/ep005-..."` |
| `predict.py` / `deeplab.py` | `model_path='logs/ep010-loss0.733-val_loss0.019.pth'`（不存在）、`num_classes=3` |

### 6.5 数据与标签细节
- 源域 `VOCdevkit_1-2仁` 有 1 张图无 mask（`img-mask=1`）；`train/val` 列表中的名字都有效（无缺图/缺 mask）。
- `banli` 没有 `SegmentationClass`，不要用非 `is_target=True` 的 Dataset 读它（会 FileNotFoundError）。
- 源域 mask 只有 0/1；若出现 255，`DeeplabDataset` 会把它改成 `num_classes`(2)，而 `compute_segmentation_loss` 的 CE **没有 ignore_index**，目标值 2 会越界报错——新增数据前先确认像素值只有 0/1。
- `TARGET_FILENAMES` 是硬编码名单：two_domain 只有 3 个（都在源域 train.txt），cheap 是 25 个（其中仅 1 个在源域 train.txt）。换数据/换混合名单时必须同步；否则域标签与样本不符。
- `banli` 与 `VOCdevkit_1-2仁` 有 47 个同名文件，`target_voc` 的 25 张有标注 mask 与源域同名 mask 逐像素一致（说明目标域标注来自/复用了源域掩码）。
- `datasets/before` 有 47 个 json，`datasets/SegmentationClass` 有 47 张 mask，`datasets/JPEGImages` 有 32 个 json（历史遗留，不影响训练）。
- `target_voc/VOC2007/JPEGImages` 里混有 40 个 `.json`（不影响按 `.jpg` 读取）。
- `板栗特征汇总.xlsx` 的 `g` 列（克重）是人工称重，`time` 是采集时间；1059 行里 1 行（`photo_20251118_154950_045725.jpg`）不在 `banli` 目录。
- `核桃特征统计.xlsx`（24 列）由旧版/扩展脚本产出，当前 `椭圆拟合.py` 只能产出 14 列；复现 24 列需补 SI/ET/EV/球形度/圆度比/B/Sa 等计算。

### 6.6 预处理/推理不一致（影响精度，改前先想清楚）
- 训练增强：缩放后灰条 (128,128,128) 填充、BICUBIC 插值；`predict_dann.py` / `VisualizationTool`：黑填充 (0,0,0)、BILINEAR。
- `utils/utils.py` 里 `preprocess_input` 定义两次，实际生效的是 `/255`（简单版），与推理脚本一致；不要误以为用了 ImageNet 标准化（前面那个定义已被覆盖）。
- `VisualizationTool` 每 epoch 可视化 40 源 + 40 目标（cheap 是 20 + 50），是训练慢的主因；`VisualizationTool.detect_image` 调 `model(images, mode='val')`，DataParallel 下可用，但 `model_train` 在验证结束时处于 `eval()` 模式。
- `EvalCallback` 调 `self.net(images)`（`DeepLabDANN` 默认 `mode='train'` 返回三元组），靠 `outputs[0]` 取分割输出，能跑但依赖实现细节。

### 6.7 Git 状态
- HEAD=`03dd91c`，工作区有大量**未提交**变更（staged 删除旧脚本/日志/README/requirements、新增数据集；unstaged 改 3 个脚本；untracked 各数据集与 docx）。这是有意的「当前现场」，**不要 `git reset --hard` / `git checkout .` / `git clean -fd`**。
- `logs/`、`model_data/`、`datasets/`、`VOCdevkit/` 在 `.gitignore`；`VOCdevkit_1-2仁/`、`banli/`、`target_voc/`、`1-2仁/` 未被忽略。
- 旧实验脚本（`train_dann.py`、`train_dann_half*.py`、`train_dann_vis_target_cheap_kaggel.py`、`*_two_domain_local*.py` 等）只在 git 历史里（`git show HEAD:<path>` 可取），当前工作区没有，不要以为丢文件。

### 6.8 Windows / 中文路径
- 目录与文件名含中文（`VOCdevkit_1-2仁`、`板栗`、`椭圆拟合.py`），脚本里用 `open(..., "r")` 未指定 encoding 的地方在 GBK 控制台可能报错；尽量 UTF-8 保存/读取。
- `train_dann_vis_target_cheap.py` 中 `TARGET_FILENAMES` 定义了两次（文件顶部 25 个 + 注释块后又定义 25 个，内容相同），无实际影响。

---

## 7. 未决问题 / 待确认（接手后优先问负责人或自查）

1. **训练权重在哪？** 仓库无 `.pth`；`predict_dann.py` 默认权重名 `半监督_512_468_32张` 暗示曾有一批 512×468 的半监督实验权重，需向负责人要路径/网盘。
2. `target_voc` 的 25 张标注与 `datasets/` 47 张标注的来源（人工标注 or 模型伪标签 or 源域掩码复用）——目前证据是「与源域同名 mask 完全一致」。
3. 当前主线到底用 `two_domain`（320×320、300 epoch、双域分类器）还是 `cheap`（640×640、500 epoch、单域分类器）？目录中没有任何 README/日志能证明哪一版权重是最终版。
4. `LRSA` 到底要不要启用？（论文称启用；当前 `nets/deeplabv3_plus.py` 里被注释掉，且 `forward` 留了引用）
5. 论文指标（MIoU 98.04% 等）对应的训练配置（batch 16 / lr 1e-5 / 120 epoch）与当前脚本不一致，若要复现论文结果需对齐。
6. 目标域无 GT，如何评估目标域分割质量？（目前只有源域 val mIoU + 可视化人工看）
7. 是否需要把 24 列版表型特征（`核桃特征统计.xlsx`）的代码补回 `椭圆拟合.py`？

---

## 8. 变更日志（追加式，新在上）

| 日期 | 变更 | 说明 |
|---|---|---|
| 2026-12-28 | （工程）全面纳入 Git 管理 | 提交 `6279cee`（99 项变更，新增约 5MB）：纳入 `kaggle-studio/`、`AGENTS.md`、论文稿/xlsx/测试样例等；更新 `.gitignore`（排除大型数据集、`output_masks/`、`.test/`、`*.pth`、`kaggle-studio/state/`、IDE/工具缓存）并新增 `.gitattributes`；同步清理旧实验脚本与 `logs/` 快照索引；工作区干净，未推送（本机无 GitHub 凭据） |
| 2026-12-28 | （代码）`kaggle-studio/` 改造为 DANN 云端训练控制台 | 新增 `train_notebook.py`（生成云端训练 Notebook：打包源码、解压数据 tar、按配置改写训练脚本、写进度 JSON 与云端日志）、`train_engine.py`（Kaggle 数据集上传/Notebook 推送/产物列表）、`train_bridge.py`（任务调度 + Jupyter 直连实时拉取 logs/进度/权重/可视化到 `logs/cloud/<job_id>/` + kernel 结束后 output 接口补齐）、`train_routes.py` + `train.html`（`/train` 页面与 `/api/train/*`）；`studio_routes.py` / `server.py` 接入路由与启动续接；启动脚本改为打开 `/train` 且不再自动拉起 `drama_runner.py`；未改动 DANN 训练/推理算法代码与数据 |
| 2026-12-28 | 新增 `kaggle-studio/`（独立隔离版） | 从 `D:\video-studio-shortdrama\kaggle-studio` 复制 53 个文件；启动脚本/默认端口改 8801，state/cred/skill/邮件配置改到 `%USERPROFILE%\.workbuddy\skills\dann-kaggle\`，kernel 名改 `dann-cheaplab-gen`，server 日志落 `kaggle-studio/state/server_<port>.log`；未改动 DANN 训练/推理代码与数据 |
| 2026-12-28 | 新建 `AGENTS.md` | 首版交接文档：通读全部脚本/模型/数据/产物/论文稿，逐项核对数据规模与文件状态；未改动任何代码或数据 |
| 2026-01-17 | （代码）`train_dann_vis_target_cheap_two_domain.py` | 改为双域分类器（Transformer 域判别器，backbone+ASPP）、320×320、相对路径、`TARGET_FILENAMES` 3 个 |
| 2025-11-22 | （代码）表型提取 / 椭圆拟合 | `椭圆拟合.py`、xlsx、报告、`output_masks` 等产物 |
| 2025-11-17 | （代码）dann_半监督成功 | 半监督/混合目标域样本逻辑（`TARGET_FILENAMES`） |

---

## 9. 给下一位 Agent 的 5 条硬规则

1. **先读本文档再动手**；改完代码/数据/配置后，回来更新 §2 与 §8。
2. **不要动 Git 历史与工作区未提交内容**（禁止 reset/checkout/clean/rm 数据集）。
3. **没有权重不要声称能复现结果**；没有 torch 不要声称跑过训练/推理。
4. **改 `TARGET_FILENAMES`、路径、`input_shape`、`num_classes` 时四处对齐**：训练脚本 ↔ `predict_dann.py` Config ↔ 权重 ↔ 数据。
5. **表型数值必须由脚本产出并回读核对**（Excel 行数、标定系数、单位 mm/mm²、像素分辨率 2048×1536），不要手算或编造。
