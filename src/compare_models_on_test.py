"""同一 test 集上对比两版检测权重（第 540 批，训练仓）

## 为什么必须做

v1 的 0.558 是在**含 11 张泄漏图**的验证集上算的，已作废。
v2 在去重后的 test（155 张，未参与训练/早停）上是 0.517。

但「0.517 < 0.558」**不能**说明 v2 更差 —— 两个数字出自不同的尺子。
唯一能回答"v2 该不该替换 v1"的做法：**把 v1 放到同一把尺子上**。

```bash
python src/compare_models_on_test.py
```
"""

from __future__ import annotations

import pathlib

from ultralytics import YOLO

DATA = 'configs/plantdoc17_v2.yaml'
V1 = pathlib.Path('models/best_plantdoc17.pt')          # 旧版权重（含泄漏数据训练）
V2 = pathlib.Path('models/best_plantdoc17_v2.pt')       # 去重数据 + 60 轮
CLASSES = [
    'Apple___Apple_scab', 'Apple___Cedar_apple_rust', 'Grape___Black_rot',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight', 'Pepper,_bell___Bacterial_spot',
    'Potato___Early_blight', 'Potato___Late_blight', 'Squash___Powdery_mildew',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Tomato_mosaic_virus',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
]


def evaluate(path: pathlib.Path) -> dict:
    model = YOLO(str(path))
    metrics = model.val(
        data=DATA, split='test', imgsz=640, batch=8, device='cpu', verbose=False,
        plots=False, save_json=False, project='runs_eval', name=f'cmp_{path.stem}',
    )
    box = metrics.box
    per_class = {}
    for index, class_id in enumerate(box.ap_class_index):
        per_class[CLASSES[int(class_id)]] = {
            'recall': float(box.r[index]),
            'map50': float(box.ap50[index]),
            'map': float(box.ap[index]),
        }
    return {
        'precision': float(box.mp), 'recall': float(box.mr),
        'map50': float(box.map50), 'map': float(box.map),
        'per_class': per_class,
    }


def main():
    results = {}
    for label, path in (('v1', V1), ('v2', V2)):
        if not path.exists():
            raise SystemExit(f'缺少权重：{path}')
        print(f'评估 {label}: {path}')
        results[label] = evaluate(path)
        r = results[label]
        print(f'  P={r["precision"]:.3f} R={r["recall"]:.3f} '
              f'mAP50={r["map50"]:.3f} mAP50-95={r["map"]:.3f}\n')

    print(f'{"类别":46s} {"v1 R":>6s} {"v2 R":>6s} {"ΔR":>6s} {"v1 mAP50":>9s} {"v2 mAP50":>9s}')
    for name in CLASSES:
        a = results['v1']['per_class'].get(name)
        b = results['v2']['per_class'].get(name)
        if not a and not b:
            continue
        ar = a['recall'] if a else 0.0
        br = b['recall'] if b else 0.0
        am = a['map50'] if a else 0.0
        bm = b['map50'] if b else 0.0
        print(f'{name:46s} {ar:6.3f} {br:6.3f} {br - ar:+6.3f} {am:9.3f} {bm:9.3f}')

    v1, v2 = results['v1'], results['v2']
    print(f'\n总计  mAP50: v1 {v1["map50"]:.3f} → v2 {v2["map50"]:.3f} '
          f'({v2["map50"] - v1["map50"]:+.3f})')
    print(f'      mAP50-95: v1 {v1["map"]:.3f} → v2 {v2["map"]:.3f} '
          f'({v2["map"] - v1["map"]:+.3f})')


if __name__ == '__main__':
    main()
