"""裁图分类器验收：同一张多叶图上，逐叶 top-1 命中率（第 564 批，训练仓）

## 为什么验收要单独写

旧的 39 类分类器在裁图上 **0/8**，而在整图上指标接近 0.91 —— 说明"离线指标好看"
不能证明"两段式里能用"。所以验收只认一件事：

**取一张真实多叶图 → 用检测器框出叶片（6% padding，与线上一致）→ 逐片分类 →
top-1 命中率 ≥ 阈值（默认 6/8）**。

```bash
python src/eval_crop_classifier.py --classifier runs/crop_cls/weights/best.pt
python src/eval_crop_classifier.py --classifier ... --image <自定义图> --truth Tomato___Late_blight
```

退出码：0 达标；1 未达标（此时**不要**把 DJANGO_LEAF_CLASSIFIER 设为 1）。
"""

from __future__ import annotations

import argparse
import pathlib

from PIL import Image
from ultralytics import YOLO

DEFAULT_IMAGE = (
    'datasets_plantdoc_v2/images/val/'
    'Tomato-Early-Blight-Leaf-Examples-Cornell-University.jpg'
)
DEFAULT_TRUTH = 'Tomato___Early_blight'
PAD_RATIO = 0.06


def crop(image: Image.Image, xyxy, pad_ratio: float = PAD_RATIO):
    width, height = image.size
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    pad_x, pad_y = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
    if right - left < 16 or bottom - top < 16:
        return None
    return image.crop((left, top, right, bottom))


def main():
    parser = argparse.ArgumentParser(description='裁图分类器验收（逐叶 top-1 命中率）')
    parser.add_argument('--detector', default='models/best_plantdoc17.pt')
    parser.add_argument('--classifier', required=True)
    parser.add_argument('--image', default=DEFAULT_IMAGE)
    parser.add_argument('--truth', default=DEFAULT_TRUTH, help='该图所有叶片的真实类名')
    parser.add_argument('--conf', type=float, default=0.35)
    parser.add_argument('--max-leaves', type=int, default=8)
    parser.add_argument('--min-hits', type=int, default=6)
    args = parser.parse_args()

    for path in (args.detector, args.classifier, args.image):
        if not pathlib.Path(path).exists():
            raise SystemExit(f'缺少文件：{path}')

    detector = YOLO(args.detector)
    classifier = YOLO(args.classifier)
    image = Image.open(args.image).convert('RGB')

    det = detector(image, conf=args.conf, verbose=False)[0]
    boxes = sorted(
        zip(det.boxes.xyxy.tolist(), det.boxes.conf.tolist()),
        key=lambda row: float(row[1]), reverse=True,
    )[: args.max_leaves]
    if not boxes:
        raise SystemExit('检测器没框出叶片，换一张图或降低 --conf')

    print(f'图片：{args.image}')
    print(f'真实类别：{args.truth}　分类器：{args.classifier}\n')

    hits = 0
    for index, (xyxy, det_conf) in enumerate(boxes, 1):
        patch = crop(image, xyxy)
        if patch is None:
            continue
        result = classifier(patch, verbose=False)[0]
        top1 = int(result.probs.top1)
        label = result.names[top1]
        score = float(result.probs.top1conf)
        ok = label == args.truth
        hits += int(ok)
        print(f'  #{index} 检测 {det_conf:.2f} → {label} ({score:.2f}) {"✓" if ok else "✗"}')

    total = len(boxes)
    print(f'\n命中：{hits}/{total}（阈值 {args.min_hits}/{total}）')
    if hits < args.min_hits:
        print('✗ 未达标：不要接回线上（DJANGO_LEAF_CLASSIFIER 保持 0）')
        raise SystemExit(1)
    print('✓ 达标：可以接回两段式（设 DJANGO_LEAF_CLASSIFIER=1）')


if __name__ == '__main__':
    main()
