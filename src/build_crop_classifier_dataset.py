"""从 PlantDoc 检测标注裁出"叶片特写"分类数据集（第 564 批，训练仓）

## 为什么需要它

线上两段式的逐叶分类器在裁图上 **top-3 命中 0/8**（见
`models/classifier_diagnosis.md`）：它训练于 PlantVillage **整图**（叶片占满画面），
而推理时收到的是从大图裁出的 60~230 像素小叶片 —— 分布不匹配。

这个脚本按**推理时的同一裁法**（检测框 + 6% padding，与
`AIService.predict_leaves` 一致）从 PlantDoc 图里切出叶片，做成分类数据集。
训练出来的模型看到的输入就是推理时会看到的输入。

## 关键约束：划分必须与 v2 一致

`train` 的裁片只来自 `datasets_plantdoc_v2/images/train`，`val` 只来自 `images/val`。
**绝不跨划分裁片**，否则分类器会间接见过验证图。

## 为什么还要加 PlantVillage（第 565 批）

只用 PlantDoc 裁片时，早疫 train 只有 105 张、而斑枯 280 张，分类器把早疫认成斑枯
（val 早疫 recall 0.16）。PlantVillage 里早疫有 1000 张可用，是唯一能补上数据量的来源。

PV 是纯色背景整图，直接塞会有两个偏差，所以这里做两件事：
1. **随机降采样再放大**（96~160 → 224）模拟田间裁片的模糊与小尺寸；
2. **只进 train，不进 val** —— val 永远是 PlantDoc 裁片，验收口径不变。

```bash
# 只 PlantDoc 裁片（老行为）
python src/build_crop_classifier_dataset.py
# 加 PlantVillage，每类 400 张，并把每类总样本平衡到 700
python src/build_crop_classifier_dataset.py --pv ../Plant_leave_diseases_dataset_with_augmentation --pv-per-class 400 --balance 700
```
"""

from __future__ import annotations

import argparse
import collections
import pathlib

from PIL import Image

CLASSES = [
    'Apple___Apple_scab', 'Apple___Cedar_apple_rust', 'Grape___Black_rot',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight', 'Pepper,_bell___Bacterial_spot',
    'Potato___Early_blight', 'Potato___Late_blight', 'Squash___Powdery_mildew',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Tomato_mosaic_virus',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
]
#: 与推理端一致的裁剪边距（AIService.predict_leaves 用 6%）
PAD_RATIO = 0.06
#: 分类器输入尺寸（YOLOv8-cls 默认 224）
IMG_SIZE = 224


def short_name(class_name: str) -> str:
    """YOLO 分类数据集用目录名当类别名，这里用短名（去掉作物前缀的冗余）。"""
    return class_name.replace(',', '').replace(' ', '_')


def crop_box(image: Image.Image, xyxy, pad_ratio: float = PAD_RATIO):
    """按推理端的方式裁剪：加边距并夹到图内。"""
    width, height = image.size
    x1, y1, x2, y2 = xyxy
    pad_x, pad_y = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(width, int(x2 + pad_x))
    bottom = min(height, int(y2 + pad_y))
    if right - left < 16 or bottom - top < 16:
        return None
    return image.crop((left, top, right, bottom))


def build(src_root: pathlib.Path, out_root: pathlib.Path, limit: int, per_image: int):
    counts = collections.Counter()
    for split in ('train', 'val'):
        images_dir = src_root / 'images' / split
        labels_dir = src_root / 'labels' / split
        for index, image_path in enumerate(sorted(images_dir.iterdir())):
            if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            label_path = labels_dir / (image_path.stem + '.txt')
            if not label_path.exists():
                continue
            try:
                image = Image.open(image_path).convert('RGB')
            except OSError:
                continue

            taken = 0
            for lineno, line in enumerate(label_path.read_text(encoding='utf-8').splitlines()):
                parts = line.split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                if class_id >= len(CLASSES):
                    continue
                if limit and counts[(split, class_id)] >= limit:
                    continue
                if taken >= per_image:
                    break

                # YOLO 归一化坐标 → 像素
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                width, height = image.size
                x1 = (cx - bw / 2) * width
                y1 = (cy - bh / 2) * height
                x2 = (cx + bw / 2) * width
                y2 = (cy + bh / 2) * height
                patch = crop_box(image, (x1, y1, x2, y2))
                if patch is None:
                    continue
                patch = patch.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

                target_dir = out_root / split / short_name(CLASSES[class_id])
                target_dir.mkdir(parents=True, exist_ok=True)
                name = f'{image_path.stem}_{lineno}{image_path.suffix.lower()}'
                patch.save(target_dir / name, quality=92)
                counts[(split, class_id)] += 1
                taken += 1

    return counts


def add_plantvillage(pv_root: pathlib.Path, out_root: pathlib.Path, per_class: int, seed: int):
    """把 PV 整图降采样成"像裁片"的样子，补进 train（不进 val）。

    降采样再放大是为了让模型依赖病斑纹理，而不是"纯色背景 + 叶片占满画面"这个线索。
    """
    import random

    rng = random.Random(seed)
    added = collections.Counter()
    for class_id, name in enumerate(CLASSES):
        source = pv_root / name
        if not source.is_dir():
            print(f'  ! PV 缺少类别目录：{name}')
            continue
        files = [p for p in source.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        rng.shuffle(files)
        for image_path in files[:per_class]:
            try:
                image = Image.open(image_path).convert('RGB')
            except OSError:
                continue
            # 模拟裁片：先缩到 96~160，再放大到 224
            small = rng.randint(96, 160)
            image = image.resize((small, small), Image.BILINEAR).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            target_dir = out_root / 'train' / short_name(name)
            target_dir.mkdir(parents=True, exist_ok=True)
            image.save(target_dir / f'pv_{image_path.stem[:40]}.jpg', quality=92)
            added[class_id] += 1
    return added


def main():
    parser = argparse.ArgumentParser(description='从 PlantDoc 裁出叶片特写分类数据集')
    parser.add_argument('--src', default='datasets_plantdoc_v2')
    parser.add_argument('--out', default='datasets_crop_cls')
    parser.add_argument('--limit', type=int, default=0, help='每类每划分上限（0 = 不限）')
    parser.add_argument('--per-image', type=int, default=4, help='一张图最多取几个框')
    parser.add_argument('--pv', default='', help='PlantVillage 根目录（类别目录名与本脚本一致）')
    parser.add_argument('--pv-per-class', type=int, default=0, help='每类取多少张 PV（0 = 不加）')
    parser.add_argument('--balance', type=int, default=0, help='每类最终上限（0 = 不限制）')
    parser.add_argument('--seed', type=int, default=20261205)
    args = parser.parse_args()

    src_root = pathlib.Path(args.src)
    if not (src_root / 'images' / 'train').is_dir():
        raise SystemExit(f'找不到数据集：{src_root}')

    out_root = pathlib.Path(args.out)
    counts = build(src_root, out_root, args.limit, args.per_image)

    if args.pv and args.pv_per_class:
        pv_root = pathlib.Path(args.pv)
        if not pv_root.is_dir():
            raise SystemExit(f'PlantVillage 目录不存在：{pv_root}')
        print(f'\n从 PlantVillage 补数据（每类 {args.pv_per_class} 张，只进 train）…')
        added = add_plantvillage(pv_root, out_root, args.pv_per_class, args.seed)
        for class_id, count in added.items():
            counts[('train', class_id)] += count
        print(f'  补入 {sum(added.values())} 张')

    if args.balance:
        import random
        rng = random.Random(args.seed)
        removed = 0
        for class_id in range(len(CLASSES)):
            key = ('train', class_id)
            if counts[key] <= args.balance:
                continue
            folder = out_root / 'train' / short_name(CLASSES[class_id])
            files = sorted(folder.iterdir())
            rng.shuffle(files)
            keep, drop = files[:args.balance], files[args.balance:]
            for path in drop:
                path.unlink(missing_ok=True)
            counts[key] = len(keep)
            removed += len(drop)
        if removed:
            print(f'  平衡到每类 {args.balance}：丢弃 {removed} 张')

    print(f'{"类别":44s} {"train":>6s} {"val":>6s}')
    for class_id, name in enumerate(CLASSES):
        print(f'{name:44s} {counts[("train", class_id)]:6d} {counts[("val", class_id)]:6d}')
    total_train = sum(v for (split, _), v in counts.items() if split == 'train')
    total_val = sum(v for (split, _), v in counts.items() if split == 'val')
    print(f'\n合计：train {total_train} / val {total_val} → {args.out}')


if __name__ == '__main__':
    main()
