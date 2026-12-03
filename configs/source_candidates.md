# 外部图片候选清单（第一批：番茄早疫）

> 用法：按优先级下载 → **在文件页确认许可** → 写进 `new_annotations/image_credits.csv` → 过框 → 进 `new_annotations/`。
>
> ⚠️ 我**没有**替你确认每张图的最终许可状态与内容是否确为番茄早疫。
> 两条铁律：**许可说不清就跳过**（一分钟内确认不了就算说不清）；**看不清病征就别用**。

## 优先级 1：Wikimedia Commons（CC BY / CC BY-SA，署名即可用）

Commons 上番茄早疫（*Alternaria solani*）的图不多，但质量适合"真实田间/自然光"分布。

| # | 文件页 | 看点 | 需确认 |
|---|---|---|---|
| 1 | https://commons.wikimedia.org/w/index.php?curid=25221133 | Dwight Sipler 摄，番茄叶片早疫症状 | 页面底部 License 是否为 CC BY 2.0；记录作者 |
| 2 | https://commons.wikimedia.org/w/index.php?curid=121150630 | *Alternaria solani* on *Solanum lycopersicum*，4608×3456 | 许可（多半 CC BY-SA 4.0，需确认） |
| 3 | https://commons.wikimedia.org/wiki/Special:Search?search=Alternaria%20solani&ns6=1 | 该类全部文件列表（自行翻） | 逐张看 License 段 |

**验收标准**：同一张叶子上有多个同心轮纹病斑 → 值得标；只有一片模糊远景 → 跳过。

## 优先级 2：PlantVillage（只当填料，≤13 张）

- Kaggle: `spMohanty/PlantVillage-Dataset` → `Tomato___Early_blight`
- 纯色背景、单叶占满画面 → 用整图框，脚本一键生成：

```bash
python src/plantvillage_to_leaf_boxes.py \
    --src <解压目录>/Tomato___Early_blight --class-id 11 --limit 13
```

- 许可：CC BY-SA（Kaggle 页面有说明），署名要求同 CC。

## ❌ 不要用的来源（即使看起来诱人）

| 来源 | 为什么不用 |
|---|---|
| 大学推广站 PDF 里的照片（如 TAMU / Cornell extension） | 版权保留，标注通常只有 "Photo: 某人"，无条件使用授权 |
| Ultralytics 平台上他人上传的数据集（如 "Nouveau dossier (71)"，96 图 291 框） | 短时间无法确认上传者是否有权再分发；用了说不清 |
| Pinterest / 各类农业博客转载图 | 来源与许可都追不到 |
| GitHub 上无 LICENSE 的数据集仓库 | 默认"保留所有权利"，不能用 |

> ⚠️ 规则更新：PV 上限从"≤30%"改为"**不超过田间照数量（1:1）**"。
> 原因见 `annotation_plan.md`：目标缩水后 30% 在算术上无法满足。
> 实操：**先攒田间照，再按 1:1 放 PV**；不要先放满 13 张 PV 再去凑田间照。

## 现实预期（避免白费力气）

| 来源 | 可得到 | 说明 |
|---|---|---|
| Commons 可用图 | **5~10 张** | 翻完该类目大概就这些 |
| PlantVillage | 13 张 | 纯色背景填料 |
| 合计 | **18~23 张** | 比原计划 43 少，但都是许可可交代的 |

配合 v2 已有的 54 张 train，番茄早疫 train 将从 **54 → 72~77 张**，
预期 test 召回 **0.26 → 0.35~0.45**。

## 每张图必须记录（CC BY 的硬要求）

`new_annotations/image_credits.csv`：

```csv
filename,source_url,author,license,note
```

- `filename` 必须是放进 `new_annotations/images/` 后的实际文件名
- 缺任何一列 → 这张图不进 v3（宁可少一张，不要来源不明）
- 这个文件不参与 git（`new_annotations/` 已忽略），请在本地备份一份
