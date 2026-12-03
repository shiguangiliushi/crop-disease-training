# 补标计划（5 个弱类，第 541 批）

> **收口状态（第 551 批，C 方案）**：本轮不补标、不重训 v3；早疫数据边界与不重训理由见
> `docs/已知限制.md`。本计划保留为历史参考，若日后重启补标再按此处流程执行。

> 依据：v2 在 `test 155`（未参与训练/早停）上的逐类召回。数据见
> `models/v2_eval_report.md`、`configs/resplit_report.json`。

## 为什么只补这 5 类

| 类别 | v2 召回 | train 图数 | 判断 |
|---|---|---|---|
| 番茄早疫 Tomato Early Blight | **0.263** | 54 | 最弱，且是演示图那类 |
| 马铃薯早疫 Potato Early Blight | **0.353** | 84 | 弱，样本不算太少 → 更可能是标注质量/难例 |
| 马铃薯晚疫 Potato Late Blight | **0.400** | 71 | 弱 |
| 番茄叶霉 Tomato Leaf Mold | 0.500 | 62 | 中等偏弱 |
| 番茄花叶病毒 Tomato Mosaic Virus | **0.333** | 23 | 样本最少 |

其余 12 类召回 0.5~1.0，先不动 —— 补标是体力活，优先补"能带动指标"的。

## 补多少

经验值：每类目标 **train ≥ 100 张**，且新样本要覆盖不同光照/角度/背景（同源重复图对
指标没有帮助，还会引入泄漏）。

| 类别 | 现 train | 建议补 | 目标 |
|---|---|---|---|
| 番茄早疫 | 54 | **+43** | 97 |
| 马铃薯晚疫 | 71 | **+56** | 127 |
| 番茄叶霉 | 62 | **+49** | 111 |
| 马铃薯早疫 | 84 | **+67** | 151 |
| 番茄花叶病毒 | 23 | **+40** | 63 |
| 合计 | — | **约 255 张** | — |

255 张是"能看出趋势"的下限，不是"一定达标"。若时间只够一半，**优先番茄早疫和番茄花叶
病毒**（前者最弱且是演示类，后者样本最少）。

## 标注规范（不遵守会在训练时静默失效）

1. **框是叶片级**，不是病灶级：每片叶子一个框，覆盖整片叶。
2. 标签格式 YOLO：`class_id cx cy w h`，后四个都是 **0~1 归一化**（不是像素）。
3. `class_id` 必须用下面的顺序（与 `configs/plantdoc17_v2.yaml` 一致）：

```
0  Apple___Apple_scab                 9  Squash___Powdery_mildew
1  Apple___Cedar_apple_rust          10  Tomato___Bacterial_spot
2  Grape___Black_rot                 11  Tomato___Early_blight      ← 补
3  Corn___Cercospora_leaf_spot       12  Tomato___Late_blight
4  Corn___Common_rust                13  Tomato___Leaf_Mold         ← 补
5  Corn___Northern_Leaf_Blight       14  Tomato___Septoria_leaf_spot
6  Pepper,_bell___Bacterial_spot     15  Tomato___Tomato_mosaic_virus ← 补
7  Potato___Early_blight             16  Tomato___Tomato_Yellow_Leaf_Curl_Virus
8  Potato___Late_blight               ← 补（另：7 号 Potato___Early_blight 也补）
```

4. 一张图里有多片叶就标多个框；一片叶子跨类的情况**不要**标两个框（选主导病害）。
5. 宁可少标一张，也不要标错 —— 错标会让模型学到错误的边界。

## 标注样例（3 张，直接对着抄格式）

样例都取自 `datasets_plantdoc_v2/images/train/`（class_id 11 = 番茄早疫）。
每张的原图与 `.txt` 都在，可以自己打开对照。

### 约定：YOLO 标签是**归一化**坐标

```
class_id  cx  cy  w  h
```

后四个都是**相对图片宽高的比例（0~1）**，不是像素。换算：

```
像素框 x1 = (cx - w/2) * 图宽      y1 = (cy - h/2) * 图高
       x2 = (cx + w/2) * 图宽      y2 = (cy + h/2) * 图高
```

### 样例 1：单框（最常见）

`100_46341.jpg`，640×427

```
11 0.601852 0.495139 0.387037 0.688889
```

| 换算结果 | 值 |
|---|---|
| 像素框 | (261, 64) → (509, 359) |
| 宽×高 | 248 × 295 |

即：一片叶子占画面中间偏右，框住整片叶，不含背景。

### 样例 2：双框（一张图两片叶）

`1058_0.jpeg_itok=OQkdtxgv.jpg`，640×480

```
11 0.356875 0.106667 0.193750 0.126667
11 0.500625 0.648333 0.998750 0.686667
```

| # | 像素框 | 宽×高 | 说明 |
|---|---|---|---|
| 1 | (166, 21) → (290, 82) | 124 × 61 | 顶部一小片叶（远处/局部） |
| 2 | (1, 146) → (640, 476) | 639 × 330 | 几乎横跨整幅，一片大叶 |

要点：**两行标签、同一个 class_id、互不重叠**。叶片大小差异很大是正常的，别为了"整齐"把框缩小。

### 样例 3：近全叶单框

`126689-004-D622CD2F.jpg`，550×384

```
11 0.494545 0.510417 0.981818 0.979167
```

| 换算结果 | 值 |
|---|---|
| 像素框 | (2, 8) → (542, 384) |
| 宽×高 | 540 × 376 |

即：叶子几乎占满画面，框贴到四边。这种图**不要**改成"叶片级小框"——
训练时模型学的是"这一整片叶"，框缩小反而丢失上下文。

### 三条容易标错的

| 错误 | 后果 |
|---|---|
| 坐标写成像素（如 `11 385 211 248 295`） | 自检会报"未归一化或越界"；不查就上传，模型学不到东西 |
| 一个框标两片叶 | 检测框尺寸分布失真，召回和定位都变差 |
| 一片叶标两个框（同类） | 同位置重复目标，训练时被判为两个正样本，精度下降 |

标完跑 `src/check_annotations.py`，上面三类都能被拦下来。

## PlantVillage 作为补充：限量、且只当填料

PlantVillage（PV）是**纯色背景、离体单叶**；本项目 test 是 PlantDoc 的田间/杂乱背景照片。
两者分布差得远，所以：

| 用途 | 结论 |
|---|---|
| 训**检测器** | 只能当填料，**不超过田间照数量（1:1）**；整图框会教出"叶片占满画面"的先验 |
| 训**分类器** | 这才是主用途 —— PV 图就是"叶片特写"，正对两段式裁图后的形态 |

### 用 PV 补检测数据的硬规则

1. **PV 不超过田间照的数量**（1:1），且不单独成批 —— 即"有 8 张田间照才放 8 张 PV"。

   > 早期写的是"PV ≤ 新图总量 30%"，但目标下调成 20~25 张后就自相矛盾：
   > 13 张 PV + 8~12 张田间 = 52%~62%，永远满足不了 30%。
   > 30% 这条是"43 张全量计划"时代的数（13/43 ≈ 30%），目标缩水后必须换规则。
   > 1:1 更好执行、也保留了原意：**PV 只能与田间照等量出现，不能单独充数**。
2. 生成整图框后**必须逐张过目**：多叶、带茎、叶片偏边的图会圈进大片背景，直接删。
3. 只在本地用，图片与标签落在 `new_annotations/`（已被 .gitignore 忽略）。
   用前看一眼 Kaggle 数据集页的许可条款；本仓库只保留脚本与类别映射，不留原始数据。

```bash
python src/plantvillage_to_leaf_boxes.py \
    --src D:/datasets/PlantVillage/Tomato___Early_blight \
    --class-id 11 --limit 13
```

脚本会：确定性抽样、与 `datasets_plantdoc_v2` 全部 split 按 SHA256 去重、
PV 内部去重、生成 `11 0.5 0.5 0.96 0.96`、写出 `plantvillage_manifest.csv` 供人工过框。

## 外部图片来源与许可（补标必读）

### 先说一个查证结果：PlantDoc 已无剩余

原始 PlantDoc 里 `Tomato Early blight leaf` 共 **89 张图**，我们的数据集里已有 **88 张**
（54 train + 24 val + 9 test + 1 张因 train 内部重复被去重）。**没有藏着的样本可捞**。

### 因此外部图源只有三类，可用性差别很大

| 来源 | 许可 | 可用性 |
|---|---|---|
| Wikimedia Commons | CC BY / CC BY-SA / 公有领域 | ✅ 可用，但**数量少**（番茄早疫田间照约 5~10 张） |
| PlantVillage | CC BY-SA | ✅ 可用，但纯色背景，只当填料（≤30%） |
| 大学推广站（extension）PDF 里的照片 | 通常版权保留 | ❌ 不要用，即使"看起来公开" |

### 用到 CC 图必须做一件事：留 attribution

CC BY / CC BY-SA 要求署名。训练用途虽不传播原图，但**记录来源是底线**，也让以后能复现。
每加一张外部图，在 `new_annotations/image_credits.csv` 记一行：

```csv
filename,source_url,author,license,note
tomato-early-blight-01.jpg,https://commons.wikimedia.org/...,Dwight Sipler,CC BY 2.0,田间叶片
```

`build_v3_dataset.py` 不会校验这个文件，但它必须存在——答辩/审计时"图从哪来"要能回答。

### 现实目标下调

原计划 30 张田间照，按上面的可用性很难凑齐，建议调整为：

| 来源 | 原计划 | 现实目标 |
|---|---|---|
| 田间/网络照 | 30 | **8~12** |
| PlantVillage | ≤13 | ≤13 |
| 合计 | 43 | **20~25** |

预期效果也随之调整为：番茄早疫 test 召回 **0.26 → 0.35~0.45**（而不是 0.7+）。
这是数据量决定的，不是训练技巧能补的。

## 文件放法

```
new_annotations/
├── images/      # 新图（jpg/png 均可）
└── labels/      # 同名 .txt
```

## 上传前的强制步骤

```bash
cd D:\新建文件夹\crop-disease-training
python src\check_annotations.py --images new_annotations\images --labels new_annotations\labels
python src\build_v3_dataset.py --new-annotations new_annotations --dry-run
```

第一条查"标签本身对不对"，第二条查"并进 v2 会不会冲突（重名/重复图）"。
两条都通过才上传，见 `docs/AutoDL_训练流程.md`。

## 重要：只加 train，不动 val/test

`build_v3_dataset.py` 只把新图追加进 `train`，`val`（400 均衡）和 `test`（155）保持 v2
原样。这样 v3 的 test 指标可以和 v2 **直接相减**——否则"数据变多"和"评测集变了"
混在一起，又变成没法比较的数字。
