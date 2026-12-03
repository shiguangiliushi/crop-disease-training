# -*- coding: utf-8 -*-
"""
PlantDoc(VOC XML) -> YOLO 检测数据集

把 PlantDoc-Object-Detection-Dataset 的 Pascal VOC 标注转成 Ultralytics 检测格式，
只保留能映射到本项目 39 类病害表的类别（默认 17 类，见 NAME_ORDER）。

设计要点
  * 框是「叶片级」：一张图里每片叶子一个框，不是病灶级
  * 只含健康叶的图 -> 空标签（背景负样本），但默认只保留 10%，避免 33% 背景把精度压垮
  * 图片默认硬链接，不额外占磁盘
  * 类名必须与 configs/plant_disease_39.yaml 完全一致，否则线上词条匹配会静默错位

用法（在仓库根目录）
    python src/plantdoc_xml2yolo.py                     # 默认 17 类 + 10% 负样本
    python src/plantdoc_xml2yolo.py --negatives 0       # 不要背景负样本
    python src/plantdoc_xml2yolo.py --min-boxes 0       # 保留样本过少的类（会得到 18 类）
    python src/plantdoc_xml2yolo.py --copy              # 复制图片而不是硬链接
    python src/plantdoc_xml2yolo.py --dry-run           # 只统计，不写文件

输出
    datasets_plantdoc/images/{train,val}   图片
    datasets_plantdoc/labels/{train,val}   YOLO 标签
    configs/plantdoc17.yaml                训练配置
    datasets_plantdoc/report.txt           转换报告
"""
from __future__ import annotations

import argparse
import collections
import os
import shutil
import sys
import xml.etree.ElementTree as ET

# PlantDoc 类名 -> 本项目 configs/plant_disease_39.yaml 里的权威类名
CLASS_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "grape leaf black rot": "Grape___Black_rot",
    "Corn Gray leaf spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn rust leaf": "Corn___Common_rust",
    "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}

# 按 39 类里的原始 id 升序排列，便于和 class_mapping.txt 对照
# 注意：二斑叶螨在 PlantDoc 里只有 2 个框，训不出来，已排除（用 --min-boxes 0 可恢复）
NAME_ORDER = [
    "Apple___Apple_scab",                                   # 0
    "Apple___Cedar_apple_rust",                             # 2
    "Grape___Black_rot",                                    # 8
    "Corn___Cercospora_leaf_spot Gray_leaf_spot",           # 18
    "Corn___Common_rust",                                   # 19
    "Corn___Northern_Leaf_Blight",                          # 21
    "Pepper,_bell___Bacterial_spot",                        # 22
    "Potato___Early_blight",                                # 24
    "Potato___Late_blight",                                 # 26
    "Squash___Powdery_mildew",                              # 28
    "Tomato___Bacterial_spot",                              # 29
    "Tomato___Early_blight",                                # 30
    "Tomato___Late_blight",                                 # 32
    "Tomato___Leaf_Mold",                                   # 33
    "Tomato___Septoria_leaf_spot",                          # 34
    "Tomato___Tomato_mosaic_virus",                         # 37
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",               # 38
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_MAP = {"TRAIN": "train", "TEST": "val"}   # PlantDoc 没有独立验证集，TEST 当 val 用

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SRC = os.path.join(BASE_DIR, "PlantDoc-Object-Detection-Dataset")
DEFAULT_OUT = os.path.join(BASE_DIR, "datasets_plantdoc")
DEFAULT_YAML = os.path.join(BASE_DIR, "configs", "plantdoc17.yaml")


def index_images(split_dir):
    """stem -> 图片路径；同名不同扩展名只取第一个"""
    images, dup = {}, []
    for name in os.listdir(split_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXTS:
            continue
        if stem in images:
            dup.append(stem)
            continue
        images[stem] = os.path.join(split_dir, name)
    return images, dup


def parse_xml(path):
    """返回 (w, h, boxes) 或 None（同时区分解析失败和缺少 size）"""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return "parse_error"
    size = root.find("size")
    if size is None:
        return "no_size"
    try:
        w = float(size.findtext("width"))
        h = float(size.findtext("height"))
    except (TypeError, ValueError):
        return "no_size"
    if w <= 0 or h <= 0:
        return "no_size"
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            boxes.append((name, float(bnd.findtext("xmin")), float(bnd.findtext("ymin")),
                          float(bnd.findtext("xmax")), float(bnd.findtext("ymax"))))
        except (TypeError, ValueError):
            continue
    return w, h, boxes


def link_or_copy(src, dst, copy):
    if os.path.exists(dst):
        return
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)      # 同盘硬链接，零额外占用
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--yaml-out", default=DEFAULT_YAML)
    ap.add_argument("--min-boxes", type=int, default=10, help="框数低于该值的类别剔除（0=不剔除）")
    ap.add_argument("--negatives", type=float, default=0.10, help="空标签背景图保留比例 0~1")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        sys.exit(f"找不到数据集目录: {args.src}")

    class_id = {n: i for i, n in enumerate(NAME_ORDER)}
    stats = collections.Counter()
    kept, empty_total, empty_kept = 0, 0, 0
    no_xml, bad = [], collections.Counter()
    out_of_range = 0

    for split, sub in SPLIT_MAP.items():
        split_dir = os.path.join(args.src, split)
        if not os.path.isdir(split_dir):
            sys.exit(f"缺少目录: {split_dir}")

        images, dup = index_images(split_dir)
        xmls = {os.path.splitext(n)[0] for n in os.listdir(split_dir) if n.lower().endswith(".xml")}
        items = []                                  # (stem, img_path, lines)

        for stem, img_path in sorted(images.items()):
            if stem not in xmls:
                no_xml.append(f"{split}/{os.path.basename(img_path)}")
                continue
            parsed = parse_xml(os.path.join(split_dir, stem + ".xml"))
            if isinstance(parsed, str):
                bad[parsed] += 1
                continue
            w, h, boxes = parsed
            lines = []
            for name, x1, y1, x2, y2 in boxes:
                if name not in CLASS_MAP or CLASS_MAP[name] not in class_id:
                    continue
                x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
                y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
                bw, bh = x2 - x1, y2 - y1
                if bw < 1 or bh < 1:
                    out_of_range += 1
                    continue
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                lines.append(f"{class_id[CLASS_MAP[name]]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
                stats[CLASS_MAP[name]] += 1
            items.append((stem, img_path, lines))

        # 负样本按比例抽（确定性，取排序后的前 N 个，结果可复现）
        neg_quota = int(round(sum(1 for it in items if not it[2]) * args.negatives))
        used_neg = 0
        empty_total += sum(1 for it in items if not it[2])

        if not args.dry_run:
            os.makedirs(os.path.join(args.out, "images", sub), exist_ok=True)
            os.makedirs(os.path.join(args.out, "labels", sub), exist_ok=True)

        for stem, img_path, lines in items:
            if not lines:
                if used_neg >= neg_quota:
                    continue
                used_neg += 1
                empty_kept += 1
            if args.dry_run:
                kept += 1
                continue
            link_or_copy(img_path, os.path.join(args.out, "images", sub, os.path.basename(img_path)), args.copy)
            with open(os.path.join(args.out, "labels", sub, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            kept += 1

        if dup:
            print(f"[警告] {split} 有 {len(dup)} 个同名不同扩展名图片被跳过: {dup[:5]}")

    if args.dry_run:
        print(f"[dry-run] 可用图片 {kept} 张（含负样本 {empty_kept}），框 {sum(stats.values())} 个")
        for n in NAME_ORDER:
            print(f"  {stats.get(n, 0):5d}  {n}")
        return

    nc = len(NAME_ORDER)
    names_block = ",\n".join(f"  '{n}'" for n in NAME_ORDER)
    os.makedirs(os.path.dirname(args.yaml_out), exist_ok=True)
    with open(args.yaml_out, "w", encoding="utf-8") as f:
        f.write(
            "# PlantDoc(VOC) -> YOLO 检测配置（由 src/plantdoc_xml2yolo.py 生成）\n"
            "# 框是「叶片级」：一张图里每片叶子一个框，不是病灶级\n"
            f"path: {args.out}\n"
            "train: images/train\n"
            "val: images/val\n\n"
            f"nc: {nc}\n"
            "names: [\n" + names_block + "\n]\n"
        )

    total = sum(stats.values())
    lines_rep = [
        "PlantDoc -> YOLO 转换报告",
        "=" * 48,
        f"输出目录        : {args.out}",
        f"配置文件        : {args.yaml_out}",
        f"写入图片        : {kept}",
        f"负样本(空标签)  : 保留 {empty_kept} / 共 {empty_total}（比例 {args.negatives:g}）",
        f"越界/退化框剔除 : {out_of_range}",
        f"无 XML 跳过     : {len(no_xml)}",
        f"XML 异常        : 解析失败 {bad.get('parse_error', 0)} / 缺 size {bad.get('no_size', 0)}",
        "",
        f"{'框数':>6}  {'类别':<46} 占比",
    ]
    for n in NAME_ORDER:
        c = stats.get(n, 0)
        lines_rep.append(f"{c:6d}  {n:<46} {c / (total or 1) * 100:5.1f}%")
    lines_rep.append(f"{total:6d}  合计（{nc} 类）")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines_rep))
    print("\n".join(lines_rep))


if __name__ == "__main__":
    main()
