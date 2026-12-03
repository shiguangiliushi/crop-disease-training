#!/usr/bin/env bash
# ============================================================================
# v3 检测模型训练：一个脚本跑完，不需要任何"判断"
# ============================================================================
#
# 谁跑都行（你、豆包、自动化）。脚本只做三件事：校验数据 → 训练 → 在 test 上报数。
# **不做**的（这些是决策，见 docs 与 configs/annotation_plan.md）：
#   · 不重新划分数据集（val/test 必须与 v2 一致，指标才可比）
#   · 不改阈值/增强/epoCH 之外的参数
#   · 不替换线上权重（训练完只报告，换不换人工决定）
#
# 用法（在 AutoDL 实例的 /root/autodl-tmp 下）：
#
#   bash train_v3.sh --dry-run        # 只校验数据，不训练（30 秒）
#   bash train_v3.sh                  # 正式训练
#
# 训练完**立刻**把权重下载回本地再关机（实例连续关机 15 天会释放）：
#   scp -P <端口> root@<地址>:/root/autodl-tmp/runs/train_v3/weights/best.pt \
#       "D:\新建文件夹\crop-disease-training\models\best_plantdoc17_v3.pt"
# ============================================================================

set -euo pipefail

DATA="${DATA:-configs/plantdoc17_v3.yaml}"
BASE="${BASE:-datasets_plantdoc_v3}"
MODEL="${MODEL:-yolov8n.pt}"
EPOCHS="${EPOCHS:-60}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-16}"
PATIENCE="${PATIENCE:-20}"
DEVICE="${DEVICE:-0}"
PROJECT="${PROJECT:-runs}"
NAME="${NAME:-train_v3}"
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "未知参数：$arg"; exit 2 ;;
  esac
done

say() { printf '\n== %s ==\n' "$*"; }

say '1/4 检查文件'
for f in "$DATA"; do
  if [[ ! -f "$f" ]]; then
    alt="$(basename "$f")"
    if [[ -f "$alt" ]]; then
      echo "  （$f 不存在，改用根目录的 $alt）"
      DATA="$alt"
    else
      echo "缺少配置文件：$f（把 configs/ 传上来，或放根目录并设 DATA=$alt）"
      exit 1
    fi
  fi
done
for split in train val test; do
  d="$BASE/images/$split"
  [[ -d "$d" ]] || { echo "缺少数据目录：$d（先上传 datasets_plantdoc_v3）"; exit 1; }
  n=$(find "$d" -maxdepth 1 -type f | wc -l | tr -d ' ')
  echo "  $split: $n 张"
done

say '2/4 校验划分规模（防止传错数据集）'
train_n=$(find "$BASE/images/train" -maxdepth 1 -type f | wc -l | tr -d ' ')
val_n=$(find "$BASE/images/val" -maxdepth 1 -type f | wc -l | tr -d ' ')
test_n=$(find "$BASE/images/test" -maxdepth 1 -type f | wc -l | tr -d ' ')
if [[ "$val_n" -ne 400 || "$test_n" -ne 155 ]]; then
  echo "✗ val=$val_n test=$test_n，期望 400 / 155"
  echo "  这张尺子和 v2 不同，指标就不能相减。请确认用的是 build_v3_dataset.py 生成的目录。"
  exit 1
fi
if [[ "$train_n" -le 1237 ]]; then
  echo "✗ train=$train_n，没有超过 v2 的 1237 张"
  echo "  说明补标图没并进来（或 build_v3_dataset.py 没跑成功）。先回本地生成 v3 再上传。"
  exit 1
fi
echo "  ✓ val=400 test=155 train=$train_n（v2 基线 1237，新增 $((train_n - 1237)) 张）"

say '2.5/4 生成运行时配置（yaml 里的 path 可能是 Windows 路径，不能直接用）'
RUNTIME_YAML="configs/_runtime_v3.yaml"
mkdir -p configs
ABS_BASE="$(cd "$BASE" && pwd)"
# 只替换 path 这一行，其余（train/val/test/nc/names）原样保留
sed -E "s|^path:.*|path: ${ABS_BASE}|" "$DATA" > "$RUNTIME_YAML"
echo "  path = ${ABS_BASE}"
echo "  运行时配置 = ${RUNTIME_YAML}"
DATA="$RUNTIME_YAML"

say '3/4 训练参数'
cat <<EOF
  data      = $DATA
  model     = $MODEL
  epochs    = $EPOCHS    imgsz = $IMGSZ    batch = $BATCH    patience = $PATIENCE
  输出      = $PROJECT/$NAME/weights/best.pt
EOF

if [[ "$DRY_RUN" -eq 1 ]]; then
  say '--dry-run：校验通过，未开始训练'
  exit 0
fi

say '4/4 开始训练'
yolo detect train data="$DATA" model="$MODEL" epochs="$EPOCHS" imgsz="$IMGSZ" \
  batch="$BATCH" patience="$PATIENCE" device="$DEVICE" project="$PROJECT" name="$NAME"

BEST="$PROJECT/$NAME/weights/best.pt"
[[ -f "$BEST" ]] || { echo "✗ 训练结束但没有 $BEST"; exit 1; }

say '在 test（155 张，未参与训练/早停）上报数'
yolo detect val model="$BEST" data="$DATA" split=test imgsz="$IMGSZ" batch=8 device=cpu \
  || yolo detect val model="$BEST" data="$DATA" split=test imgsz="$IMGSZ" batch=8

say '结果'
echo "  权重：$BEST"
echo "  sha256：$(sha256sum "$BEST" | cut -d' ' -f1)"
echo "  大小：$(du -h "$BEST" | cut -f1)"
echo
echo '⚠️ 现在立刻把权重和 results.csv 下载回本地，再关机（15 天释放期限）：'
echo "  scp -P <端口> root@<地址>:$PWD/$BEST  \"D:\\新建文件夹\\crop-disease-training\\models\\best_plantdoc17_v3.pt\""
echo "  scp -P <端口> root@<地址>:$PWD/$PROJECT/$NAME/results.csv  \"D:\\新建文件夹\\crop-disease-training\\models\\results_plantdoc17_v3.csv\""
echo
echo '回到本地后跑三方对比（v1 / v2 / v3），达标才换线上权重：'
echo '  python src/compare_models_on_test.py'
