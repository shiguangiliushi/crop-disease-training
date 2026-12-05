# 裁图分类器云端训练验收报告（2026-12-05）

## 一、训练配置

| 项 | 值 |
|---|---|
| 底座 | YOLOv8n-cls（1,460,065 参数，3.4 GFLOPs） |
| 数据集 | `datasets_crop_cls`，train 2388 / val 793，17 类 |
| 尺寸 / batch | 224 / 64 |
| epochs / patience | 30 / 10，AMP 开启，关闭上下翻转（flipud=0.0） |
| 设备 | RTX 5090（32111 MiB），CUDA 0 |
| 早停 | epoch 20 达到最优，30 epochs 共 0.011 小时 |
| 产物目录 | `/root/autodl-tmp/runs/classify/runs/crop_cls/weights/` |

## 二、离线指标（val）

- 最优权重 best.pt 复核：**top1 0.578 / top5 0.953**
- 本地逐类重跑：**overval top1 0.583**（与云端口径基本一致）
- 训练曲线见 `crop_cls_results.csv`：val top1 峰值在 epoch 20（0.5826），之后 val loss 平台，未见大幅过拟合。

### 逐类召回（val，本地重跑）

| 类别 | 命中/总数 | recall | 最易混淆 |
|---|---|---|---|
| Apple___Apple_scab | 25/35 | 0.71 | Cedar_rust 3, Potato_Late_blight 2 |
| Apple___Cedar_apple_rust | 26/35 | 0.74 | Apple_scab 5, Pepper_Bacterial_spot 2 |
| Corn___Cercospora_leaf_spot_Gray_leaf_spot | 9/28 | 0.32 | Corn_Northern_Leaf_Blight 17 |
| Corn___Common_rust | 21/23 | 0.91 | Corn_Northern_Leaf_Blight 2 |
| Corn___Northern_Leaf_Blight | 40/43 | 0.93 | Cercospora 3 |
| Grape___Black_rot | 29/39 | 0.74 | Tomato_Bacterial_spot 2, Squash_Powdery_mildew 2 |
| Pepper_bell___Bacterial_spot | 30/59 | 0.51 | Tomato_Bacterial_spot 5, Tomato_Leaf_Mold 5 |
| Potato___Early_blight | 20/56 | 0.36 | Potato_Late_blight 14, Tomato_Septoria 9 |
| Potato___Late_blight | 25/49 | 0.51 | Tomato_Late_blight 11, Potato_Early_blight 7 |
| Squash___Powdery_mildew | 43/46 | 0.93 | Tomato_Bacterial_spot 1, Apple_scab 1 |
| Tomato___Bacterial_spot | 23/39 | 0.59 | Tomato_Septoria 8, Potato_Early_blight 3 |
| **Tomato___Early_blight** | **7/44** | **0.16** | **Tomato_Septoria 14, Potato_Early_blight 7** |
| Tomato___Late_blight | 26/39 | 0.67 | Tomato_Bacterial_spot 4, Tomato_Leaf_Mold 3 |
| Tomato___Leaf_Mold | 25/50 | 0.50 | Tomato_mosaic 6, Tomato_YLCV 4 |
| Tomato___Septoria_leaf_spot | 26/44 | 0.59 | Tomato_Bacterial_spot 8, Potato_Early_blight 3 |
| Tomato___Tomato_mosaic_virus | 15/76 | 0.20 | Tomato_YLCV 42 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 72/88 | 0.82 | Tomato_mosaic 9, Tomato_Leaf_Mold 3 |

## 三、线上验收门槛（逐叶 top-1 ≥ 6/8）

- 验收图：`datasets_plantdoc_v2/images/val/Tomato-Early-Blight-Leaf-Examples-Cornell-University.jpg`
- 真值：`Tomato___Early_blight`
- 结果：**命中 0/8，退出码 1，未达标**。8 片叶全部被判成 `Tomato___Septoria_leaf_spot`（置信度 0.40–0.99）。

```
#1 检测 0.93 → Tomato___Septoria_leaf_spot (0.86) ✗
#2 检测 0.91 → Tomato___Septoria_leaf_spot (0.52) ✗
#3 检测 0.87 → Tomato___Septoria_leaf_spot (0.90) ✗
#4 检测 0.80 → Tomato___Septoria_leaf_spot (0.99) ✗
#5 检测 0.80 → Tomato___Septoria_leaf_spot (0.56) ✗
#6 检测 0.79 → Tomato___Septoria_leaf_spot (0.89) ✗
#7 检测 0.76 → Tomato___Septoria_leaf_spot (0.82) ✗
#8 检测 0.75 → Tomato___Septoria_leaf_spot (0.40) ✗
```

## 四、结论与处置

- **未达标，逐叶分类器保持关闭**：后端 `DJANGO_LEAF_CLASSIFIER` 维持 `0`，不接回线上。
- 失败集中在细粒度弱类：Tomato 早疫 recall 0.16，被 Septoria / Potato 早疫吸收；Tomato 花叶病毒 0.20、Corn Cercospora 0.32、Potato 早疫 0.36 同样偏弱。强类（锈病、灰霉病、叶霉病、YLCV 等）recall 0.71–0.93。
- 根因偏数据与类别不平衡：早疫 train 105 张、Septoria 280 张，斑点状病斑外观相近；PlantDoc 已无剩余早疫样本可补（见 `docs/已知限制.md`）。
- 本地产物：
  - 权重 `models/crop_cls_best.pt`，3,004,040 字节
  - SHA256 `92e87e463889b761220c7900f875d9ba46cac7896458f5a12c559699b5d61aa8`
  - 训练曲线 `models/crop_cls_results.csv`
  - 逐类分析脚本 `src/_val_perclass.py`
