"""PlantVillage 单叶图 → 叶片级检测标签（第 544 批，训练仓）

## 这个脚本**不是**补检测数据的主力，务必先读这一段

PlantVillage 是**纯色背景、离体单叶**；本项目的 test 是 PlantDoc 的真实田间/杂乱
背景照片。两者分布差得远：

- 拿 PV 训**检测器**：整图框会教出"叶片占满画面、框贴边"的先验，
  在多叶田间图上定位反而可能变差 —— 所以这里强制限量（默认不超过新图总量的 30%）。
- 拿 PV 训**分类器**：PV 图本身就是"叶片特写"，正好是两段式裁图后的形态，
  这才是它的最佳用途（另见 docs 里关于逐叶分类器退化的记录）。

## 用法

```bash
# 从 PlantVillage 目录里限量抽 13 张番茄早疫，生成整图框标签
python src/plantvillage_to_leaf_boxes.py \
    --src D:/datasets/PlantVillage/Tomato___Early_blight \
    --class-id 11 --limit 13 --out new_annotations

# 先干跑看看会选哪些、跳过哪些
python src/plantvillage_to_leaf_boxes.py --src ... --class-id 11 --limit 13 --dry-run
```

## 会自动做的事

1. **确定性抽样**（固定种子，可复现）；
2. 与 `datasets_plantdoc_v2` 的 train/val/test **按 SHA256 去重**（防止把已有的图再加一遍）；
3. PV 目录**内部**去重（PV 自身有重复图）；
4. 生成整图框标签（留 `--inset` 边距，默认 2%，避免贴边被裁）；
5. 写 `new_annotations/plantvillage_manifest.csv`：每张的来源路径 → 目标文件名 → 框，
   供人工逐个过目（**整图框不总是对的**：多叶/带茎/叶片偏边的图必须剔除）。

图片与标签只落在 `new_annotations/`（已被 .gitignore 忽略），不会进入仓库。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import pathlib
import random
import shutil
import sys

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
BASE = pathlib.Path('datasets_plantdoc_v2')


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def base_hashes(base: pathlib.Path) -> dict[str, str]:
    """基线数据集所有 split 的内容哈希 → 位置。"""
    index: dict[str, str] = {}
    for split in ('train', 'val', 'test'):
        for image in (base / 'images' / split).iterdir():
            if image.suffix.lower() in IMAGE_SUFFIXES:
                index.setdefault(sha256_of(image), f'{split}/{image.name}')
    return index


def collect(src: pathlib.Path) -> list[pathlib.Path]:
    if not src.exists():
        raise SystemExit(
            f'找不到 {src}\n'
            'PlantVillage 需要自行下载（Kaggle: spMohanty/PlantVillage-Dataset），'
            '解压后把类别目录传进来，例如 .../Tomato___Early_blight'
        )
    if src.is_file():
        return [src]
    return sorted(p for p in src.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES)


def main():
    parser = argparse.ArgumentParser(description='PlantVillage 单叶图 → 整图框 YOLO 标签')
    parser.add_argument('--src', required=True, help='PV 类别目录（或单张图）')
    parser.add_argument('--class-id', type=int, required=True, help='类别 id，如番茄早疫=11')
    parser.add_argument('--limit', type=int, default=13, help='最多取几张（默认 13）')
    parser.add_argument('--inset', type=float, default=0.02,
                        help='框相对整图的边距（默认 0.02，即 2%%）')
    parser.add_argument('--out', default='new_annotations', help='输出目录')
    parser.add_argument('--base', default=str(BASE), help='基线数据集（用于内容去重）')
    parser.add_argument('--seed', type=int, default=20261204, help='抽样种子')
    parser.add_argument('--dry-run', action='store_true', help='只报告，不复制')
    args = parser.parse_args()

    if not 0 <= args.class_id <= 16:
        raise SystemExit(f'--class-id {args.class_id} 越界：本数据集是 17 类，应为 0~16')

    src = pathlib.Path(args.src)
    candidates = collect(src)
    print(f'发现候选 {len(candidates)} 张')

    known = base_hashes(pathlib.Path(args.base))
    # 已经落地到 new_annotations/ 的图同样要跳过，否则重跑会拷第二遍
    out_dir = pathlib.Path(args.out)
    for image in (out_dir / 'images').glob('*'):
        if image.suffix.lower() in IMAGE_SUFFIXES:
            known.setdefault(sha256_of(image), f'new_annotations/{image.name}')
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    picked: list[tuple[pathlib.Path, str]] = []
    seen: set[str] = set()
    skipped_dup_base = skipped_dup_self = 0
    for image in candidates:
        digest = sha256_of(image)
        if digest in known:
            skipped_dup_base += 1
            continue
        if digest in seen:
            skipped_dup_self += 1
            continue
        seen.add(digest)
        picked.append((image, digest))
        if len(picked) >= args.limit:
            break

    print(f'选中 {len(picked)} 张；跳过：与基线重复 {skipped_dup_base}、'
          f'PV 内部重复 {skipped_dup_self}')

    width = round(1 - args.inset * 2, 4)
    label_line = f'{args.class_id} 0.5 0.5 {width} {width}'

    if args.dry_run:
        for image, _digest in picked:
            print(f'  将复制：{image.name}')
        print(f'\n标签内容统一为：{label_line}')
        return

    out = pathlib.Path(args.out)
    image_dir = out / 'images'
    label_dir = out / 'labels'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, (image, _digest) in enumerate(picked, 1):
        target_name = f'pv{index:03d}-{image.stem[:40]}{image.suffix.lower()}'
        shutil.copy2(image, image_dir / target_name)
        (label_dir / (pathlib.Path(target_name).stem + '.txt')).write_text(
            label_line + '\n', encoding='utf-8')
        rows.append({
            'source': str(image),
            'target': target_name,
            'class_id': args.class_id,
            'label': label_line,
            'needs_review': 'yes',
        })

    manifest = out / 'plantvillage_manifest.csv'
    with manifest.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['source', 'target', 'class_id', 'label', 'needs_review'])
        writer.writeheader()
        writer.writerows(rows)

    print(f'\n已复制 {len(rows)} 张到 {image_dir}')
    print(f'标签写入 {label_dir}（内容：{label_line}）')
    print(f'抽检清单：{manifest}')
    print('\n⚠️ 必须逐张过目：多叶 / 带茎 / 叶片偏边的图，整图框会圈进大片背景，')
    print('   这些请直接删掉（清单里 needs_review 全为 yes）。')
    print(f'⚠️ PV 占比不要超过新图总量的 30%。')


if __name__ == '__main__':
    main()
