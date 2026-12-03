"""上传云端之前的标注自检（第 541 批，训练仓）

## 为什么要在**本地**跑一遍

按量计费的 GPU 实例，最容易浪费钱的不是训练本身，而是"跑起来才发现标签坏了"：

- 标签文件缺失 / 多出（图片与 txt 不成对）；
- 类别 id 越界（比如从别的数据集拷来的 20 类标签，喂进 17 类模型）；
- 坐标没归一化（写成像素值，YOLO 会把它裁到边界、静默学不到东西）；
- 框是 0 面积 / 负宽高（数据增强时炸，或者干脆被跳过）；
- 同一张图重复出现（又会引入泄漏）。

这些检查在 CPU 上几秒钟就能做完，没必要占着 5090。

```bash
python src/check_annotations.py \
    --images datasets_plantdoc_v3/images/train \
    --labels datasets_plantdoc_v3/labels/train \
    --nc 17
```

退出码：0 全通过；1 有错误（错误会逐条列出，最多 20 条）。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import pathlib
import sys

from PIL import Image

#: 17 类名（与 configs/plantdoc17*.yaml 的顺序一致，索引即 class id）
CLASSES = [
    'Apple___Apple_scab', 'Apple___Cedar_apple_rust', 'Grape___Black_rot',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight', 'Pepper,_bell___Bacterial_spot',
    'Potato___Early_blight', 'Potato___Late_blight', 'Squash___Powdery_mildew',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Tomato_mosaic_virus',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
]
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check(images_dir: pathlib.Path, labels_dir: pathlib.Path, nc: int,
          min_side: int, min_box: float) -> int:
    errors: list[str] = []
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        print(f'✗ 没找到图片：{images_dir}')
        return 1

    label_stems = {p.stem for p in labels_dir.glob('*.txt')}
    image_stems = {p.stem for p in images}

    for stem in sorted(image_stems - label_stems)[:20]:
        errors.append(f'缺少标签：{stem}.txt')
    for stem in sorted(label_stems - image_stems)[:20]:
        errors.append(f'多余标签（没有对应图片）：{stem}.txt')

    class_boxes = collections.Counter()
    seen_hash: dict[str, str] = {}
    blank = 0

    for image_path in images:
        label_path = labels_dir / (image_path.stem + '.txt')
        if not label_path.exists():
            continue

        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception as exc:  # noqa: BLE001
            errors.append(f'图片打不开：{image_path.name}（{type(exc).__name__}: {exc}）')
            continue
        if min(width, height) < min_side:
            errors.append(f'图片过小：{image_path.name} {width}x{height}')
        if width <= 0 or height <= 0:
            errors.append(f'图片尺寸异常：{image_path.name} {width}x{height}')

        digest = sha256_of(image_path)
        if digest in seen_hash:
            errors.append(f'重复图片：{image_path.name} 与 {seen_hash[digest]} 内容相同')
        else:
            seen_hash[digest] = image_path.name

        lines = [line for line in label_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not lines:
            blank += 1

        for lineno, line in enumerate(lines, 1):
            parts = line.split()
            where = f'{label_path.name}:{lineno}'
            if len(parts) != 5:
                errors.append(f'{where} 字段数应为 5，实际 {len(parts)}：{line!r}')
                continue
            try:
                class_id = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
            except ValueError:
                errors.append(f'{where} 有非数字字段：{line!r}')
                continue

            if not 0 <= class_id < nc:
                errors.append(f'{where} 类别 id {class_id} 越界（应为 0~{nc - 1}）')
            for name, value in (('x', cx), ('y', cy), ('w', bw), ('h', bh)):
                if not 0.0 <= value <= 1.0:
                    errors.append(f'{where} {name} 未归一化或越界：{value}')
            if bw <= 0 or bh <= 0:
                errors.append(f'{where} 框宽高必须为正：w={bw} h={bh}')
            elif bw * bh < min_box:
                errors.append(f'{where} 框过小（面积 {bw * bh:.5f} < {min_box}）：可能标错了')
            class_boxes[class_id] += 1

    print(f'图片 {len(images)} 张，标签 {len(label_stems)} 个，空标签 {blank} 张')
    print('每类框数：')
    for class_id, name in enumerate(CLASSES[:nc]):
        count = class_boxes.get(class_id, 0)
        flag = '← 本轮新增/关注' if count and count < 50 else ''
        print(f'  {class_id:2d} {name:46s} {count:5d} {flag}')

    if errors:
        print(f'\n✗ 发现 {len(errors)} 个问题（最多显示 20 条）：')
        for message in errors[:20]:
            print(f'  - {message}')
        print('\n修好再上传 —— 云端 GPU 按量计费，别在坏标签上烧钱。')
        return 1

    print('\n✅ 全部通过：图片与标签成对、类别 id 合法、坐标已归一化、无重复图。')
    return 0


def main():
    parser = argparse.ArgumentParser(description='上传前检查 YOLO 标注是否可用')
    parser.add_argument('--images', required=True, help='图片目录')
    parser.add_argument('--labels', required=True, help='标签目录（与图片同名 .txt）')
    parser.add_argument('--nc', type=int, default=17, help='类别数（默认 17）')
    parser.add_argument('--min-side', type=int, default=64, help='图片最短边下限（像素）')
    parser.add_argument('--min-box', type=float, default=0.0005,
                        help='框面积下限（归一化，默认 0.0005 ≈ 22×22 于 1000px 图）')
    args = parser.parse_args()

    sys.exit(check(pathlib.Path(args.images), pathlib.Path(args.labels),
                   args.nc, args.min_side, args.min_box))


if __name__ == '__main__':
    main()
