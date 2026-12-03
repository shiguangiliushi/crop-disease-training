# 植物叶片病害 —— 训练代码（Ultralytics）

> 这是**训练侧**代码，与线上系统 [shiguangiliushi/crop-disease-system](https://github.com/shiguangiliushi/crop-disease-system)（Django + YOLO 推理）分离：
> 那边只负责推理（Django + YOLO 权重），这边只负责"数据 → 模型"。
> 数据集与权重都不入库（体积 + 许可原因），按本文件说明自行准备。

## ⚠️ 先说清：线上那份权重不是这个仓库的 `train.py` 训出来的

这两件事经常被混成一件事，混了就会得出"CPU 上 20 个 epoch 就能到 0.91"这种错误印象：

| | 线上权重（`best.pt`） | 本仓库 `src/train.py` |
|---|---|---|
| 底座 | **YOLOv8n**（`train_args.model = yolov8n.pt`，3.02 M 参数，23 层） | `configs/yolov11.yaml` 自建结构 |
| 设备 | **Colab GPU**（`device=0`，AMP） | Windows **CPU**（`device='cpu'`） |
| 参数 | imgsz **640** / batch **16** / 50 轮（patience 20） | imgsz **128** / batch **4**（为省内存调低） |
| 结果 | P 0.8777 / R 0.8959 / **mAP50 0.9149** | 三次都**没收敛**，mAP50 0.075 / 0.053 / 0.013 |
| 时间 | 2025-07，Ultralytics **8.3.168** | 2026-11 整理进本仓库（Ultralytics 8.3.143） |

**结论**：本仓库的脚本是"流水线能跑通"的证明，不是线上权重的生产代码 ——
那次 GPU 训练早于本仓库建立，配置与日志没有保留。要复现线上效果，请直接从
[Release v1.0](https://github.com/shiguangiliushi/crop-disease-training/releases/download/v1.0/best.pt) 取权重，
用 `docs/评估方法.md` 里的命令复测。

## 一、这套代码做了什么

```
原始数据（按病害分文件夹的图片 + YOLO 标签）
   │
   ├─ src/clean_labels.py        清洗标签（含 GBK/UTF-8 混杂编码修复）
   ├─ src/split_dataset.py       按比例切分 train/val，生成 datasets/
   ├─ src/build_data_config.py   根据切分结果生成 __data.yaml
   └─ src/train.py               训练（默认 CPU 优化参数，见上面那行警告）
          │
          └─ runs/detect/.../weights/best.pt  → 交给线上系统的 ai_service
```

## 二、38/39 类与 24 类：这里有两次实验，别搞混

| 实验 | 类别数 | 配置 | 权重 | 状态 |
|---|---|---|---|---|
| **A（线上采用）** | **39** | `configs/plant_disease_39.yaml` | `best.pt` 5.97 MB | 后端 `ai_service.class_names` 就是这 39 条 |
| B（早期对照） | 24 | `configs/data.generated.yaml` | 1.39 MB | 只跑过一次对照，未上线 |

`configs/plant_disease_39.yaml` 来自数据集发布包，**与线上模型一致**；`data.generated.yaml` 是训练脚本自动生成的 24 类配置。
默认用 39 类那个。39 类里有 1 类是 `Background_without_leaves`（背景 / 无叶片），
所以百科只有 38 条词条 —— 数字对不上不是错。

## 三、快速开始

### 1）准备环境

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows
pip install -r requirements.txt                   # ultralytics==8.3.143
```

### 2）准备数据

数据**不入库**。目录结构需为（Ultralytics 检测任务标准布局）：

```
data/
├── image/数据集1/植物叶片病害原始数据集/<病害名>/*.jpg   # 原始图片（按病害分文件夹）
└── labels/*.txt                                          # 对应的 YOLO 标签
datasets/                                                 # 切分后自动生成
├── images/train/*.jpg   images/val/*.jpg
└── labels/train/*.txt   labels/val/*.txt
```

路径可用环境变量覆盖（见 `src/*.py` 顶部 `DATA_DIR` 区）：

```bash
set PLANT_DATA_DIR=D:\my-data          # 原始数据根目录
set PLANT_OUTPUT_DIR=D:\my-datasets    # 切分输出目录
```

### 3）切分 → 生成配置 → 训练

```bash
python src/clean_labels.py       # 可选：先清洗标签
python src/split_dataset.py      # 生成 datasets/{train,val}
python src/build_data_config.py  # 生成 __data.yaml
python src/train.py              # 训练（默认读 configs/yolov11.yaml，CPU 参数）
```

> ⚠️ **`path:` 一定要填绝对路径**。Ultralytics 会把相对的 `path` 按它自己的
> `datasets_dir` 设置解析（不是按 yaml 所在目录），相对路径是这里最常见的坑。

### 4）在 Colab 上跑（有 GPU 才有意义）

`docs/Google_Colab_训练指南.md` 是当时在 Colab 上跑通的步骤记录。
**39 类 + CPU 是训不出来的**（见上面第一张表最后一列），本地 CPU 只适合验证流程。

## 四、产物

```
runs/detect/train/weights/best.pt     # 最优权重
runs/detect/train/results.png         # 训练曲线
runs/detect/train/confusion_matrix.png
```

权重不进 git（`.gitignore` 已排除 `*.pt`）。线上 39 类权重直接下载：

| 版本 | 文件 | 大小 | SHA256 | 下载 |
|---|---|---|---|---|
| v1.0 | `best.pt` | 5.97 MB（6,264,483 字节） | `F86C031B…95584A` | [Release v1.0](https://github.com/shiguangiliushi/crop-disease-training/releases/download/v1.0/best.pt) |

放回线上系统时替换 `backend/api/newmodels/best.pt`，然后跑
`python manage.py check_model_labels` 校验类名与词条映射。

## 五、数据来源与许可

- 数据集：Kaggle *Plant Leaves Diseases Dataset with Augmentation*（PlantVillage 派生）；
- **不要再分发数据本身**（许可不明），只写"从哪下载、如何摆放"；
- 本项目只保留**类别映射**（`configs/classes.json`、`configs/class_mapping.txt`）与代码。

## 六、实测环境

**线上权重**（与上面第一张表同一份事实，单独列一遍便于核对）：

| 项 | 值 |
|---|---|
| 权重 | `best.pt`，5.97 MB，SHA256 `F86C031BA322…95584A` |
| 底座 / 框架 | YOLOv8n · Ultralytics 8.3.168 · 39 类 |
| 训练 | Colab GPU，imgsz 640 / batch 16 / 50 轮（patience 20）/ AMP |
| 指标 | P 0.8777 · R 0.8959 · mAP50 0.9149（val 全量 4528 张，CPU 复测） |
| 推理 | 131 ms/张（CPU，imgsz=640） |

**本仓库 CPU 流水线验证**（只说明流程能跑通，指标不具参考价值）：

| run | 设备 / 参数 | 停在 | mAP50 |
|---|---|---|---|
| `plant_disease_yolov11_cpu` | CPU，默认 | 6 epoch | 0.075 |
| `plant_disease_yolov11_cpu_optimized` | CPU，imgsz=160 | 44 epoch | 0.053 |
| `plant_disease_yolov11_win_cpu_optimized` | CPU，imgsz=128 / batch=4 | 中断 | 0.013 |

数据规模：原始 8.7 万文件；切分后 train 8.2 万 / val 3.9 万（含增强）。

## 七、目录结构

```
crop-disease-training/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── plant_disease_39.yaml     # 39 类（与线上一致，默认数据集配置）
│   ├── data.generated.yaml       # 24 类（早期对照）
│   ├── yolov11.yaml              # 本仓库 CPU 脚本用的模型结构（≠ 线上权重底座）
│   ├── minimal_yolov8.yaml       # 最小化结构（内存不足时的退路）
│   ├── classes.json              # 中英别名映射（120 条）
│   └── class_mapping.txt
├── docs/
│   ├── 评估方法.md               # ⭐ 真实指标 + 复现命令 + 这些数字该怎么看
│   ├── pr_curve.png
│   └── Google_Colab_训练指南.md
└── src/
    ├── clean_labels.py
    ├── split_dataset.py
    ├── build_data_config.py
    └── train.py
```
