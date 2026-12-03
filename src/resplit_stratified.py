"""分层重切：把原始 val 留作干净 test，从 train 里再抽一批做 val（第 536 批，训练仓）

## 为什么需要它

上一轮 155 张验证集里，弱召回的三类只有 6 / 8 / 9 张图 —— 召回率 0.2 上下浮动
一两张就变一个档位，"低召回"里有很大一块是**估计噪声**，不是模型真的差。
把 val 扩到几百张，才能把"模型行不行"和"这次抽到哪几张"分开。

## 三个划分，各司其职

| split | 来源 | 用途 |
|---|---|---|
| `train` | 原 train 减去抽走的 | 训练 |
| `val` | **从原 train 分层抽取** | 训练期监控 / 早停 / 选轮次 |
| `test` | **原 val 原封不动**（155 张） | 只在最后评估一次，选轮次时绝不看它 |

为什么 test 要独立：如果用同一批图既选轮次又报指标，"最优轮"会因为看见过而虚高。
原 val 这批图**在上一轮训练里没参与过梯度更新**，是现成最干净的 holdout。

## 分层方式

按"图片包含的类别集合"分层，而不是按主类：
一张图可能有多片叶子、属于不同类（本数据集里只有 4 张多类别图，但规则要写对）。
抽取时**从最稀有的类别开始轮转**，保证每类都能分到 val，而不是被常见类挤占。

```bash
python src/resplit_stratified.py --val-size 400 --seed 20261204
```

输出到**新目录** `datasets_plantdoc_v2/`，不动原来的 `datasets_plantdoc640/`。
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
from pathlib import Path

CLASSES = [
    'Apple___Apple_scab', 'Apple___Cedar_apple_rust', 'Grape___Black_rot',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight', 'Pepper,_bell___Bacterial_spot',
    'Potato___Early_blight', 'Potato___Late_blight', 'Squash___Powdery_mildew',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Tomato_mosaic_virus',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
]


def read_image_classes(label_path: Path) -> frozenset[int]:
    """一张图里出现过的类别集合（空文件 = 视为背景图，单独处理）。"""
    classes = set()
    if not label_path.exists():
        return frozenset()
    for line in label_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            classes.add(int(line.split()[0]))
    return frozenset(classes)


def sha256_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dedupe_by_content(test_pool, train_pool):
    """按**内容哈希**去重：同一张图只允许出现在一个 split 里。

    为什么必须做：原始数据里 11 张图在 train 与 val 中**字节完全相同**
    （PlantDoc 的 TRAIN/TEST 目录本身有重复），这会让验证指标虚高。
    优先级：test > train —— 保住 test 的独立性（它是最后评估用的尺子），
    从 train 里剔除重复样本，代价只是少 11 张训练图。
    """
    seen = {}
    for image, _label, _classes in test_pool:
        seen.setdefault(sha256_of(image), 'test')

    kept_train, dropped = [], []
    for item in train_pool:
        digest = sha256_of(item[0])
        if digest in seen:
            dropped.append((item[0].name, seen[digest]))
            continue
        seen[digest] = 'train'
        kept_train.append(item)
    return kept_train, dropped


def build_pools(root: Path):
    """返回 (train_pool, test_pool)：每项是 (image_path, label_path, classes)。"""
    def collect(split: str):
        images = root / 'images' / split
        labels = root / 'labels' / split
        items = []
        for image in sorted(images.iterdir()):
            if image.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                continue
            label = labels / (image.stem + '.txt')
            items.append((image, label, read_image_classes(label)))
        return items

    return collect('train'), collect('val')


def stratified_sample(pool, target: int, seed: int):
    """从 pool 分层抽 target 张，返回 (chosen, remaining)。

    · 分组键 = 类别集合（多类别图自成一组）；
    · 轮转从**样本最少的组**开始，保证弱类也能进 val；
    · 同一组内用固定种子打乱，结果可复现。
    """
    rng = random.Random(seed)
    groups: dict[frozenset[int], list] = collections.defaultdict(list)
    for item in pool:
        groups[item[2]].append(item)

    for key in groups:
        rng.shuffle(groups[key])

    # 从稀有组开始轮转：组越小越先取，避免被大组占满配额
    order = sorted(groups.keys(), key=lambda k: (len(groups[k]), sorted(k)))
    chosen, remaining = [], []
    cursor = {key: 0 for key in order}
    total_taken = 0
    while total_taken < target:
        progressed = False
        for key in order:
            if total_taken >= target:
                break
            items = groups[key]
            index = cursor[key]
            if index < len(items):
                chosen.append(items[index])
                cursor[key] = index + 1
                total_taken += 1
                progressed = True
        if not progressed:
            break  # 池子不够，按实际数量返回

    chosen_ids = {id(item) for item in chosen}
    for items in groups.values():
        for item in items:
            if id(item) not in chosen_ids:
                remaining.append(item)
    return chosen, remaining


def copy_split(items, out_root: Path, split: str):
    image_dir = out_root / 'images' / split
    label_dir = out_root / 'labels' / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image, label, _classes in items:
        shutil.copy2(image, image_dir / image.name)
        if label.exists():
            shutil.copy2(label, label_dir / label.name)


def main():
    parser = argparse.ArgumentParser(description='分层重切 train/val/test（保留原始 val 作 test）')
    parser.add_argument('--src', default='datasets_plantdoc640', help='现有数据集根目录')
    parser.add_argument('--out', default='datasets_plantdoc_v2', help='输出目录（不能与 src 相同）')
    parser.add_argument('--val-size', type=int, default=400, help='从 train 抽多少张做 val')
    parser.add_argument('--seed', type=int, default=20261204, help='随机种子（可复现）')
    parser.add_argument('--report', default='configs/resplit_report.json', help='报告输出路径')
    parser.add_argument('--no-dedupe', action='store_true',
                        help='跳过内容去重（默认会剔除与 test 完全相同的训练图）')
    args = parser.parse_args()

    root = Path(args.src)
    out_root = Path(args.out)
    if not root.exists():
        raise SystemExit(f'源目录不存在：{root}')
    if out_root.resolve() == root.resolve():
        raise SystemExit('--out 不能与 --src 相同（会覆盖原数据）')

    train_pool, test_pool = build_pools(root)
    print(f'源数据：train {len(train_pool)} 张，val(=未来 test) {len(test_pool)} 张')

    if not args.no_dedupe:
        train_pool, dropped = dedupe_by_content(test_pool, train_pool)
        if dropped:
            print(f'内容去重：从 train 剔除 {len(dropped)} 张与 test 重复的图片')
            for name, where in dropped[:12]:
                print(f'  - {name}（已在 {where}）')
        else:
            print('内容去重：未发现跨 split 的重复图片')

    chosen, remaining = stratified_sample(train_pool, args.val_size, args.seed)
    print(f'抽取：val {len(chosen)} 张（从 train），train 剩余 {len(remaining)} 张')

    for split, items in (('train', remaining), ('val', chosen), ('test', test_pool)):
        copy_split(items, out_root, split)
        print(f'  写入 {split}: {len(items)} 张')

    # 分类别统计（图片数 / 框数）
    def count(items):
        img = collections.Counter()
        box = collections.Counter()
        for _image, label, classes in items:
            for cid in classes:
                img[cid] += 1
            if label.exists():
                for line in label.read_text(encoding='utf-8').splitlines():
                    if line.strip():
                        box[int(line.split()[0])] += 1
        return img, box

    report = {'seed': args.seed, 'val_size': len(chosen), 'splits': {}}
    for split, items in (('train', remaining), ('val', chosen), ('test', test_pool)):
        img, box = count(items)
        report['splits'][split] = {
            'images': len(items),
            'per_class_images': {CLASSES[c]: img[c] for c in range(len(CLASSES))},
            'per_class_boxes': {CLASSES[c]: box[c] for c in range(len(CLASSES))},
        }

    report_dir = Path(args.report).parent
    report_dir.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n报告已写入 {args.report}')

    print(f'\n{"类别":46s} train  val  test')
    for cid, name in enumerate(CLASSES):
        print(f'{name:46s} {report["splits"]["train"]["per_class_images"][name]:5d}'
              f' {report["splits"]["val"]["per_class_images"][name]:4d}'
              f' {report["splits"]["test"]["per_class_images"][name]:5d}')

    # YOLO 配置（三划分：train/val/test）
    yaml_path = Path('configs/plantdoc17_v2.yaml')
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        '# 分层重切后的配置（第 536 批）：test 是原始 val，未参与训练/早停\n'
        f'path: {out_root.resolve()}\n'
        'train: images/train\nval: images/val\ntest: images/test\n\n'
        f'nc: {len(CLASSES)}\n'
        'names: [\n' + ',\n'.join(f"  '{c}'" for c in CLASSES) + '\n]\n',
        encoding='utf-8',
    )
    print(f'\nYOLO 配置已写入 {yaml_path}')


if __name__ == '__main__':
    main()
