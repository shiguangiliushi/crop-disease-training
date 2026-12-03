"""旧 39 类分类器为什么把叶片特写判错 —— 只读诊断（第 545 批，训练仓）

## 要回答的问题

两段式里，逐叶分类在演示图上 **8/8 全错**（真实番茄早疫 → 判成桃斑点/健康/草莓叶焦）。
在决定"要不要用 PlantVillage 重训一个裁图分类器"之前，必须先排除三种更便宜的病因：

1. **类别映射错位**：模型里的 `names` 顺序与代码里手写的 `class_names` 不一致
   （第 219 批就踩过：漏一条 `Background_without_leaves` → 从 index 4 起全错位）。
2. **阈值/取框问题**：分类器给的是"整图单框"，裁图喂进去时框选得不对。
3. **分布问题**：PV 整图训练 vs 裁图推理，分布外退化。

诊断只用现有权重，不训练、不写模型，几秒钟出结果。

```bash
python src/diagnose_classifier.py
```
"""

from __future__ import annotations

import pathlib

from PIL import Image
from ultralytics import YOLO

CLASSIFIER = pathlib.Path('..') / 'crop-disease-system' / 'backend' / 'api' / 'newmodels' / 'best.pt'
DETECTOR = pathlib.Path('models') / 'best_plantdoc17.pt'
DEMO = pathlib.Path('datasets_plantdoc_v2/images/val/Tomato-Early-Blight-Leaf-Examples-Cornell-University.jpg')

#: 代码里手写的那份兜底列表（api/ai_service.py 的 AIService.class_names）
HANDWRITTEN = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Background_without_leaves', 'Blueberry___healthy', 'Cherry___healthy', 'Cherry___Powdery_mildew',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 'Corn___healthy',
    'Corn___Northern_Leaf_Blight', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
    'Grape___healthy', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___healthy', 'Potato___Late_blight', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___healthy', 'Strawberry___Leaf_scorch',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
]


def top_k(model, image, k=3):
    """返回 [(类别名, 置信度)]，按置信度降序。"""
    result = model(image, verbose=False)[0]
    names = result.names
    boxes = result.boxes
    rows = [(float(conf), names[int(cls)]) for conf, cls in zip(boxes.conf.tolist(), boxes.cls.tolist())]
    rows.sort(key=lambda row: row[0], reverse=True)
    # 统一返回 (类别名, 置信度)，调用方不必再记住顺序
    return [(name, conf) for conf, name in rows[:k]]


def check_mapping(model) -> bool:
    """模型的 names 与手写列表是否逐项一致。"""
    names = {int(k): v for k, v in (model.names or {}).items()}
    if len(names) != len(HANDWRITTEN):
        print(f'✗ 类别数不一致：模型 {len(names)} vs 手写 {len(HANDWRITTEN)}')
        return False
    mismatches = [(i, names[i], HANDWRITTEN[i]) for i in names if names[i] != HANDWRITTEN[i]]
    if mismatches:
        print(f'✗ 发现 {len(mismatches)} 处错位：')
        for index, model_name, written in mismatches[:5]:
            print(f'  index {index}: 模型 {model_name!r} vs 手写 {written!r}')
        return False
    print(f'✓ 类别映射一致（{len(names)} 类逐项相同），排除错位')
    return True


def main():
    for path in (CLASSIFIER, DETECTOR, DEMO):
        if not path.exists():
            raise SystemExit(f'缺少文件：{path}')

    classifier = YOLO(str(CLASSIFIER))
    detector = YOLO(str(DETECTOR))

    print('=== ① 类别映射检查 ===')
    check_mapping(classifier)

    print('\n=== ② 整图喂分类器（真实标签 Tomato___Early_blight）===')
    for name, conf in top_k(classifier, str(DEMO)):
        mark = '✓' if name == 'Tomato___Early_blight' else '✗'
        print(f'  {conf:.3f}  {name:46s} {mark}')

    print('\n=== ③ 检测框裁图后喂分类器 ===')
    image = Image.open(DEMO).convert('RGB')
    width, height = image.size
    det = detector(image, conf=0.35, verbose=False)[0]
    rows = sorted(
        zip(det.boxes.xyxy.tolist(), det.boxes.conf.tolist()),
        key=lambda row: float(row[1]), reverse=True,
    )[:8]

    hit = 0
    for index, (xyxy, det_conf) in enumerate(rows, 1):
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        pad_x, pad_y = (x2 - x1) * 0.06, (y2 - y1) * 0.06
        left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
        crop = image.crop((left, top, right, bottom))
        predictions = top_k(classifier, crop)
        ok = any(name == 'Tomato___Early_blight' for name, _ in predictions)
        hit += int(ok)
        summary = ' | '.join(f'{name.split("___")[-1]} {conf:.2f}' for name, conf in predictions)
        print(f'  #{index} 框 {right - left}×{bottom - top}  检测conf {det_conf:.2f} → {summary}'
              f'  {"✓在top3" if ok else "✗不在top3"}')

    print(f'\n=== 结论 ===')
    print(f'裁图后 top-3 命中真实类别的叶片：{hit}/{len(rows)}')
    if hit == 0:
        print('→ 分类器在裁图上系统性失效：先看第 ① 步有没有错位；没错位就是分布问题。')
    elif hit < len(rows) / 2:
        print('→ 部分可用：可能是裁图质量（叶片太小/背景占比高）拖累。')
    else:
        print('→ 裁图后基本可用：之前 8/8 全错更可能是取框/阈值问题，不是分布。')


if __name__ == '__main__':
    main()
