"""导出弱召回类的样本清单 + 去重剔除清单（第 536 批，训练仓）

## 为什么需要这份清单

上一轮三类召回偏低（番茄叶霉 0.25、马铃薯晚疫 0.30、番茄早疫 0.20），但它们的
**验证集原本只有 6 / 8 / 9 张图** —— 那个"低"里混着大量抽样噪声。

这份清单不是为了"再算一次指标"，而是为以后补标留一条**对照基线**：

- 每一类现有的**全部**样本（train/val/test 各多少张、每张几个框）；
- 哪几张是从 train 里被剔掉的重复图（避免以后补标时又把重复样本加回来）。

## 用法

```bash
python src/export_weak_class_samples.py
# 输出：
#   configs/weak_class_samples.csv    每张图一行（类别/划分/路径/框数）
#   configs/weak_class_summary.md     分类别汇总，可直接贴进文档
#   configs/dedup_removed.csv         因内容重复被剔除的图
```
"""

from __future__ import annotations

import collections
import csv
import hashlib
import pathlib

DATASET = pathlib.Path('datasets_plantdoc_v2')
ORIGINAL = pathlib.Path('datasets_plantdoc640')

CLASSES = [
    'Apple___Apple_scab', 'Apple___Cedar_apple_rust', 'Grape___Black_rot',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight', 'Pepper,_bell___Bacterial_spot',
    'Potato___Early_blight', 'Potato___Late_blight', 'Squash___Powdery_mildew',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Tomato_mosaic_virus',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
]

#: 上一轮实测召回最低的三类
WEAK = {
    'Tomato___Leaf_Mold': 0.25,
    'Potato___Late_blight': 0.30,
    'Tomato___Early_blight': 0.20,
}


def box_count(label_path: pathlib.Path) -> int:
    if not label_path.exists():
        return 0
    return sum(1 for line in label_path.read_text(encoding='utf-8').splitlines() if line.strip())


def boxes_of_class(label_path: pathlib.Path, class_id: int) -> int:
    if not label_path.exists():
        return 0
    return sum(
        1 for line in label_path.read_text(encoding='utf-8').splitlines()
        if line.strip() and int(line.split()[0]) == class_id
    )


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def export_samples():
    rows = []
    summary = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for split in ('train', 'val', 'test'):
        for image in sorted((DATASET / 'images' / split).iterdir()):
            if not image.is_file():
                continue
            label = DATASET / 'labels' / split / (image.stem + '.txt')
            for class_id, name in enumerate(CLASSES):
                if name not in WEAK:
                    continue
                count = boxes_of_class(label, class_id)
                if count == 0:
                    continue
                rows.append({
                    'class_id': class_id,
                    'class_name': name,
                    'split': split,
                    'image': str(image.relative_to(DATASET)),
                    'boxes_of_class': count,
                    'boxes_total': box_count(label),
                })
                summary[name][split][0] += 1
                summary[name][split][1] += count

    out = pathlib.Path('configs/weak_class_samples.csv')
    with out.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            'class_id', 'class_name', 'split', 'image', 'boxes_of_class', 'boxes_total'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'已写入 {out}（{len(rows)} 行）')

    lines = ['# 弱召回类样本清单', '',
             '> 生成自 `datasets_plantdoc_v2`（分层重切 + 内容去重后）。',
             '> 用途：以后补标的对照基线 —— 先看这三类现在有多少、分布在哪。', '',
             '| 类别 | 上一轮召回 | train 图/框 | val 图/框 | test 图/框 | 合计图 |',
             '|---|---|---|---|---|---|']
    for name, recall in WEAK.items():
        cells = []
        total = 0
        for split in ('train', 'val', 'test'):
            images, boxes = summary[name][split]
            total += images
            cells.append(f'{images} / {boxes}')
        lines.append(f'| {name} | {recall:.2f} | {cells[0]} | {cells[1]} | {cells[2]} | {total} |')
    lines += ['',
              '**怎么读**：test 那一列就是"上一轮验证集"的构成 —— 6~9 张图，',
              '召回率的 95% 置信区间宽到 ±0.2 以上。重切后 val 每类 20+ 张，',
              '区间能压到 ±0.1 内外；要真正提高召回，仍然只能**外部补图 + 标注**，',
              '同分布内重切变不出新样本。', '']
    path = pathlib.Path('configs/weak_class_summary.md')
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'已写入 {path}')


def export_dedup_removed():
    """列出原始数据集里"内容完全相同"的跨 split 重复图。"""
    seen = {}
    for split in ('val', 'train'):  # 先登记 test 侧（原 val），保证判定方向一致
        for image in sorted((ORIGINAL / 'images' / split).iterdir()):
            if image.is_file():
                seen.setdefault(sha256_of(image), []).append(f'{split}/{image.name}')

    rows = [{'duplicates': ' | '.join(paths)} for paths in seen.values() if len(paths) > 1]
    out = pathlib.Path('configs/dedup_removed.csv')
    with out.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['duplicates'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'已写入 {out}（{len(rows)} 组重复）')


if __name__ == '__main__':
    export_samples()
    export_dedup_removed()
