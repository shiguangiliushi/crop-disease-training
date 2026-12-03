# 补标计划（5 个弱类，第 541 批）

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
