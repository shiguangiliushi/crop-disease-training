"""临时分析：val 集逐类召回与最易混类（验收后可删）。"""
from __future__ import annotations

import collections
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

root = Path("datasets_crop_cls/val")
clf = YOLO("models/crop_cls_best.pt")

total: collections.Counter = collections.Counter()
correct: collections.Counter = collections.Counter()
confusion: dict[str, collections.Counter] = {}

for d in sorted(p for p in root.iterdir() if p.is_dir()):
    truth = d.name
    confusion[truth] = collections.Counter()
    for f in sorted(d.iterdir()):
        im = Image.open(f).convert("RGB")
        r = clf(im, verbose=False)[0]
        pred = r.names[int(r.probs.top1)]
        total[truth] += 1
        correct[truth] += int(pred == truth)
        confusion[truth][pred] += 1

print(f"{'class':55} hit/total  recall  top-confused")
for truth in sorted(total):
    top = ", ".join(f"{k}:{v}" for k, v in confusion[truth].most_common(3))
    print(f"{truth:55} {correct[truth]:2d}/{total[truth]:2d}  {correct[truth]/total[truth]:.2f}  {top}")

acc = sum(correct.values()) / sum(total.values())
print(f"\noverval top1: {acc:.3f}")
