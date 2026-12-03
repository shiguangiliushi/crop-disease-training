# AutoDL 云端训练流程（第 541 批）

> 实例：西北B区 / RTX 5090 32GB / 25 vCPU / 90GB 内存 / PyTorch 2.8.0 + CUDA 12.8
> 数据盘：`/root/autodl-tmp`（关机保留，**连续关机 15 天后整机释放、数据清空**）

## 0. 先记住这条硬期限

控制台那行 `14天23小时47分后释放` 是**倒计时**，不是提醒。到点后：

- `/root/autodl-tmp` 里的数据集、配置、`runs/` **全部删除且不可恢复**；
- 权重如果在实例上没下载回本地，也一起没了。

所以规则是：**每次训练结束前，先把权重和日志 `scp` 回本地**，再关机。

```powershell
# Windows 侧（训练完立刻执行）；用户是 root，端口用控制台 SSH 登录里给的端口
scp -P <端口> root@<实例地址>:/root/autodl-tmp/runs/train_v3/weights/best.pt `
    "D:\新建文件夹\crop-disease-training\models\best_plantdoc17_v3.pt"
scp -P <端口> root@<实例地址>:/root/autodl-tmp/runs/train_v3/results.csv `
    "D:\新建文件夹\crop-disease-training\models\results_plantdoc17_v3.csv"
```

> AutoDL 实例的 SSH 端口不是 22，用控制台「SSH 登录」里给的那条命令（含 `-p 端口`）。

## 1. 本地准备（不花 GPU 时间）

补标完成后，按这个结构放文件：

```
new_annotations/
├── images/        # 新图
└── labels/        # 同名 .txt：class_id cx cy w h（归一化 0~1）
```

上传前**必须**先跑自检（几秒，CPU）：

```bash
cd D:\新建文件夹\crop-disease-training
python src\check_annotations.py --images new_annotations\images --labels new_annotations\labels
```

它检查：图片与标签是否成对、类别 id 是否在 0~16、坐标是否归一化、框是否 0 面积、
图片是否过小、是否重复。**任何一条不过就别上传**——坏标签在 GPU 上跑起来不报错，
只是悄悄学不到东西。

自检通过后生成 v3 数据集（只往 train 加，val/test 保持 v2 原样）：

```bash
python src\build_v3_dataset.py --new-annotations new_annotations --dry-run   # 先看
python src\build_v3_dataset.py --new-annotations new_annotations             # 再生成
```

## 2. 上传（数据盘 /root/autodl-tmp）

```bash
# 本地；yaml 里的 path 已是云端绝对路径，直接放到 /root/autodl-tmp/
scp -P <端口> -r datasets_plantdoc_v3 root@<实例地址>:/root/autodl-tmp/
scp -P <端口> configs/plantdoc17_v3.yaml root@<实例地址>:/root/autodl-tmp/
```

127 MB 左右，正常几十秒。**已上传过的旧数据集不用重传**（同目录还在）。

## 3. 训练（v3）

```bash
cd /root/autodl-tmp
yolo detect train data=plantdoc17_v3.yaml model=yolov8n.pt \
    epochs=60 imgsz=640 batch=16 patience=20 device=0 \
    project=/root/autodl-tmp/runs name=train_v3
```

参考：v2（1237 张训练图、60 轮）在 5090 上不到半小时。v3 图更多，按比例估。

## 4. 训练完立刻做的事（在实例里）

```bash
# ① 在实例上按 v2 的 test 报一次数（与 v2 可比的同一把尺子）
cd /root/autodl-tmp
yolo detect val model=runs/train_v3/weights/best.pt \
    data=plantdoc17_v3.yaml split=test

# ② 把权重与日志下载回本地（见第 0 节的 scp）
```

## 5. 本地复核（不花钱）

```bash
python src/compare_models_on_test.py    # 把 V3 路径加进脚本的三方对比
```

对比口径：`test 155`（与 v1/v2 相同）+ `clean test 144`。**只有 mAP50 提升超出
噪声（±0.08）且演示图不退化，才换权重。**

## 6. 省钱要点

| 做法 | 效果 |
|---|---|
| 训练前本地跑 `check_annotations.py` | 避免"跑到一半才发现标签坏" |
| 每轮结束 `scp` 权重回本地再关机 | 关机不烧 GPU 费，且不违约 15 天期限 |
| 用 `patience=20` 早停 | v2 在第 42 轮才最优，60 轮上限已够 |
| 别在实例上做评估对比 | 本地 CPU 跑 `compare_models_on_test.py`，几毛钱电费 |
| 数据盘只放 `/root/autodl-tmp` | 系统盘 30GB 很小，塞数据集容易写满 |
