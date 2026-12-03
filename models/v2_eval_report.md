# v2 检测模型评估报告（PlantDoc 17 类，YOLOv8n）

- 数据集：datasets_plantdoc_v2（去重后 1792 张；train 1237 / val 400 / test 155）
- test 155 张未参与训练与早停，只用于最终报数
- 训练：60 轮，batch 16，imgsz 640，best epoch 42；权重 `best_plantdoc17_v2.pt`（6.2 MB，6,498,602 字节）

## 总体指标

| 划分 | 口径 | Precision | Recall | mAP50 | mAP50-95 |
|------|------|-----------|--------|-------|----------|
| val（均衡 400） | 早停选轮次 | 0.469 | 0.490 | 0.449 | 0.305 |
| test（155，未参与训练） | 最终报数 | 0.463 | 0.540 | **0.517** | **0.388** |

> val 为类别均衡抽样（每类 22~24 张），整体 mAP 不能与含泄漏的旧 v1 0.558 直接对照；旧 0.558 已作废。
>
> 表中 test 行为云端 GPU（batch 16）评估；本地 CPU（batch 8）同集复跑为 P 0.421 / R 0.621 / mAP50 0.523 / mAP50-95 0.399，与 v1 的同尺子对照见 `model_comparison_v1_v2.md`。

## test 集逐类表现（Recall / mAP50）

| 类别 | Recall | mAP50 |
|------|--------|-------|
| Grape___Black_rot | 1.000 | 0.915 |
| Corn___Common_rust | 0.948 | 1.000 |
| Squash___Powdery_mildew | 0.833 | 0.846 |
| Tomato___Late_blight | 0.714 | 0.648 |
| Apple___Apple_scab | 0.692 | 0.599 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 0.667 | 0.686 |
| Corn___Northern_Leaf_Blight | 0.583 | 0.631 |
| Tomato___Septoria_leaf_spot | 0.583 | 0.502 |
| Apple___Cedar_apple_rust | 0.455 | 0.690 |
| Corn___Cercospora_leaf_spot Gray_leaf_spot | 0.500 | 0.208 |
| Tomato___Bacterial_spot | 0.500 | 0.366 |
| Pepper,_bell___Bacterial_spot | 0.333 | 0.441 |
| Potato___Early_blight | 0.353 | 0.297 |
| Tomato___Tomato_mosaic_virus | 0.271 | 0.406 |
| Potato___Late_blight | 0.300 | 0.173 |
| Tomato___Leaf_Mold | 0.320 | 0.205 |
| Tomato___Early_blight | 0.132 | 0.170 |

## 拖后腿的弱类（test Recall < 0.35）

1. Tomato Early Blight 0.132（train 54 / val 24 / test 9）
2. Potato Late Blight 0.300（train 71 / val 24 / test 8）
3. Tomato Leaf Mold 0.320（train 62 / val 22 / test 6）
4. Potato Early Blight 0.353
5. Tomato Mosaic Virus 0.271

## 结论与边界

- 当前诚实基线：test mAP50 0.517 / mAP50-95 0.388，叶斑、锈病、白粉等特征明显的类已可用；早疫病、晚疫病、叶霉三类召回偏低。
- 弱类提升只能靠外部补图标注，本地重切/调参变不出新样本。
- 后端两段式开关：环境变量 `DJANGO_DETECT_MODEL_PATH` 指向检测权重即启用，空=关闭。当前 `.env` 未配置该变量（检测分支关闭，生产走旧分类路径）；`newmodels/best_plantdoc17.pt` 为 v1 检测权重备用，v2 暂不切换，待弱类补标重训后再用 `compare_models_on_test.py` 三方对比决定。
