"""把新补标的图片并进训练集，生成 v3 数据集（第 541 批，训练仓）

## 核心原则：**只动 train，val/test 一个字都不改**

新的标注只进 `train`。`val`（400，均衡）和 `test`（155）保持 v2 原样，
这样 v3 的 test 指标可以和 v2 直接相减——否则"数据变多"和"数据变了"混在一起，
又变成没法比较的数字。

## 目录约定（补标时按这个放）

```
new_annotations/
├── images/            # 新图，任意文件名
└── labels/            # 同名 .txt，YOLO 格式：class_id cx cy w h（归一化）
```

## 用法

```bash
# 先校验（不复制，几秒钟）
python src/build_v3_dataset.py --new-annotations new_annotations --dry-run

# 校验通过后生成 v3（v2 原样保留）
python src/build_v3_dataset.py --new-annotations new_annotations
```

生成：`datasets_plantdoc_v3/` + `configs/plantdoc17_v3.yaml`
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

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
    import hashlib

    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def existing_index(base: pathlib.Path) -> tuple[set[str], dict[str, str]]:
    """返回 (全 split 的文件名集合, {内容哈希: 位置})，用于拦截重复。"""
    names: set[str] = set()
    hashes: dict[str, str] = {}
    for split in ('train', 'val', 'test'):
        for image in (base / 'images' / split).iterdir():
            if image.suffix.lower() in IMAGE_SUFFIXES:
                names.add(image.name)
                hashes.setdefault(sha256_of(image), f'{split}/{image.name}')
    return names, hashes


def check_new_against_base(new_images: pathlib.Path, base: pathlib.Path) -> list[str]:
    """新图不能与**任何** split 重名、也不能与已有图片内容相同。

    为什么也要比 val/test：补标时很可能"从网上重新下一张已经有了的图"，
    文件名不同但内容一样 —— 直接并进 train 就是新的人为泄漏，
    前面花力气去重就白做了。
    """
    names, hashes = existing_index(base)
    problems = []
    for image in sorted(new_images.iterdir()):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if image.name in names:
            problems.append(f'文件名与已有图片冲突：{image.name}')
        digest = sha256_of(image)
        if digest in hashes:
            problems.append(f'内容与已有图片重复：{image.name} == {hashes[digest]}')
    return problems


def validate(images_dir: pathlib.Path, labels_dir: pathlib.Path) -> int:
    """先跑一遍 check_annotations，坏标签不进 v3。"""
    script = pathlib.Path(__file__).with_name('check_annotations.py')
    result = subprocess.run(
        [sys.executable, str(script), '--images', str(images_dir),
         '--labels', str(labels_dir), '--nc', str(len(CLASSES))],
        check=False,
    )
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description='把新补标并进 train，生成 v3')
    parser.add_argument('--base', default='datasets_plantdoc_v2', help='基线数据集')
    parser.add_argument('--new-annotations', default='new_annotations', help='新补标目录')
    parser.add_argument('--out', default='datasets_plantdoc_v3', help='输出目录')
    parser.add_argument('--dry-run', action='store_true', help='只校验，不复制')
    args = parser.parse_args()

    base = pathlib.Path(args.base)
    new_root = pathlib.Path(args.new_annotations)
    out = pathlib.Path(args.out)

    if not base.exists():
        raise SystemExit(f'基线不存在：{base}')
    new_images = new_root / 'images'
    new_labels = new_root / 'labels'
    if not new_images.exists():
        raise SystemExit(f'没找到 {new_images}（补标图片放这里）')

    # ① 新标注自检（图片过小、id 越界、坐标未归一化、重复图……）
    if validate(new_images, new_labels) != 0:
        raise SystemExit('新标注未通过自检，已中止（v3 未生成）')

    problems = check_new_against_base(new_images, base)
    if problems:
        print(f'\n✗ 新图与基线数据集冲突（{len(problems)} 条）：')
        for message in problems[:20]:
            print(f'  - {message}')
        raise SystemExit('已中止：这些图并进 train 会造成新的 train/val/test 泄漏')

    new_count = len([p for p in new_images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES])
    print(f'\n新增 {new_count} 张，将并入 train（val/test 保持不变）')
    if args.dry_run:
        print('--dry-run：未复制任何文件')
        return

    if out.exists():
        shutil.rmtree(out)
    for split in ('train', 'val', 'test'):
        for kind in ('images', 'labels'):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
            for src in (base / kind / split).iterdir():
                if src.is_file():
                    shutil.copy2(src, out / kind / split / src.name)
        print(f'  复制 {split}: {len(list((out / "images" / split).iterdir()))} 张')

    # ② 新图追加进 train（同名则报错，避免静默覆盖）
    added = 0
    for image in sorted(new_images.iterdir()):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        target_image = out / 'images' / 'train' / image.name
        if target_image.exists():
            raise SystemExit(f'文件名与现有 train 冲突：{image.name}，请改名后重试')
        shutil.copy2(image, target_image)
        label = new_labels / (image.stem + '.txt')
        shutil.copy2(label, out / 'labels' / 'train' / label.name)
        added += 1

    # ③ 计数
    for split in ('train', 'val', 'test'):
        print(f'{split}: {len(list((out / "images" / split).iterdir()))} 张')

    yaml_path = pathlib.Path('configs/plantdoc17_v3.yaml')
    yaml_path.write_text(
        '# v2 + 补标样本（只加了 train；val/test 与 v2 完全一致，指标可直接比较）\n'
        f'path: {out.resolve()}\n'
        'train: images/train\nval: images/val\ntest: images/test\n\n'
        f'nc: {len(CLASSES)}\nnames: [\n' + ',\n'.join(f"  '{c}'" for c in CLASSES) + '\n]\n',
        encoding='utf-8',
    )
    print(f'\n已生成 {out}（新增 {added} 张）与 {yaml_path}')
    print('训练命令：')
    print('  yolo detect train data=configs/plantdoc17_v3.yaml model=yolov8n.pt \\')
    print('      epochs=60 imgsz=640 batch=16 patience=20 device=0')


if __name__ == '__main__':
    main()
