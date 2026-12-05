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

```bash
python src/build_crop_classifier_dataset.py            # 全量裁片
python src/build_crop_classifier_dataset.py --limit 60 # 每类最多 60 张（本地冒烟用）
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


def main():
    parser = argparse.ArgumentParser(description='从 PlantDoc 裁出叶片特写分类数据集')
    parser.add_argument('--src', default='datasets_plantdoc_v2')
    parser.add_argument('--out', default='datasets_crop_cls')
    parser.add_argument('--limit', type=int, default=0, help='每类每划分上限（0 = 不限）')
    parser.add_argument('--per-image', type=int, default=4, help='一张图最多取几个框')
    args = parser.parse_args()

    src_root = pathlib.Path(args.src)
    if not (src_root / 'images' / 'train').is_dir():
        raise SystemExit(f'找不到数据集：{src_root}')

    counts = build(src_root, pathlib.Path(args.out), args.limit, args.per_image)

    print(f'{"类别":44s} {"train":>6s} {"val":>6s}')
    for class_id, name in enumerate(CLASSES):
        print(f'{name:44s} {counts[("train", class_id)]:6d} {counts[("val", class_id)]:6d}')
    total_train = sum(v for (split, _), v in counts.items() if split == 'train')
    total_val = sum(v for (split, _), v in counts.items() if split == 'val')
    print(f'\n合计：train {total_train} / val {total_val} → {args.out}')


if __name__ == '__main__':
    main()
