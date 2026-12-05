"""训练"叶片特写"分类器（第 564 批，训练仓）

数据来自 `build_crop_classifier_dataset.py` 的产物（PlantDoc 按推理同一裁法切的叶片），
底座用 YOLOv8-cls。目标不是刷 SOTA，而是**让分类器在裁图上可用**。

```bash
# 云端（5090 最快；CPU 也能跑，就是慢）
yolo classify train data=datasets_crop_cls model=yolov8n-cls.pt \
    epochs=30 imgsz=224 batch=64 device=0 project=runs name=crop_cls

# 或者用本脚本（多一步：训练后打印权重 sha256 与验收提示）
python src/train_crop_classifier.py --device 0
```
"""

from __future__ import annotations

import argparse
import pathlib

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='训练叶片特写分类器（YOLOv8-cls）')
    parser.add_argument('--data', default='datasets_crop_cls')
    parser.add_argument('--model', default='yolov8n-cls.pt')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--imgsz', type=int, default=224)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--device', default='0', help="GPU 用 0；本机排查用 cpu")
    parser.add_argument('--project', default='runs')
    parser.add_argument('--name', default='crop_cls')
    args = parser.parse_args()

    data_dir = pathlib.Path(args.data)
    if not (data_dir / 'train').is_dir():
        raise SystemExit(
            f'{data_dir}/train 不存在 —— 先跑 src/build_crop_classifier_dataset.py')

    counts = {p.name: len(list(p.iterdir())) for p in (data_dir / 'train').iterdir() if p.is_dir()}
    print(f'训练类别 {len(counts)} 个，样本 {sum(counts.values())} 张')

    model = YOLO(args.model)
    model.train(
        data=str(data_dir.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=10,
        # 分类任务不做几何大改：叶片特写的判别依据主要在颜色/纹理
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
    )

    best = pathlib.Path(args.project) / args.name / 'weights' / 'best.pt'
    if not best.exists():
        raise SystemExit(f'训练结束但没有 {best}')

    import hashlib

    digest = hashlib.sha256(best.read_bytes()).hexdigest()
    print(f'\n权重：{best}')
    print(f'sha256：{digest}')
    print(f'大小：{best.stat().st_size / 1024 / 1024:.2f} MB')
    print('\n下一步：用验收脚本确认"同一批裁图 top-1 ≥ 6/8"再考虑接回线上')
    print(f'  python src/eval_crop_classifier.py --classifier {best}')


if __name__ == '__main__':
    main()
