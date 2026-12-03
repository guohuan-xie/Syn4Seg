#!/usr/bin/env bash
# 把本机已有的权重就地配好，并生成 experiments/h800_one_split/config.env。
#
# 做的事：
#   1. 去掉权重文件多余的 .1 后缀（只动这三个实验需要的）
#   2. 确保 APE/initmodel/resnet50_v2.pth 存在（代码里路径是写死的 ./initmodel/...）
#   3. 逐个校验能被 torch / zipfile 读出来
#   4. 按实际路径生成 config.env（换机器只需改里面的 ASSET_ROOT 一行）
#   5. 报告还缺什么（PASCAL 数据、SD3.5/CLIP 权重），必要时尝试下载
#
# 用法:
#   ./bootstrap_assets.sh                       # 用默认 ASSET_ROOT=<repo>/..
#   ./bootstrap_assets.sh --asset-root /path    # 指定资产根目录
#   ./bootstrap_assets.sh --download            # 顺手下载缺的数据与模型
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

ASSET_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
WORK_ROOT="$(cd "$REPO_ROOT/.." && pwd)/syn4seg_exp"
SPLIT=3
SHOT=1
DOWNLOAD=0

while [ $# -gt 0 ]; do
    case "$1" in
        --asset-root) ASSET_ROOT="$2"; shift 2 ;;
        --work-root)  WORK_ROOT="$2"; shift 2 ;;
        --split)      SPLIT="$2"; shift 2 ;;
        --shot)       SHOT="$2"; shift 2 ;;
        --download)   DOWNLOAD=1; shift ;;
        -h|--help)    sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "未知参数: $1"; exit 2 ;;
    esac
done

ASSET_ROOT="$(cd "$ASSET_ROOT" && pwd)" || { echo "ASSET_ROOT 不存在: $ASSET_ROOT"; exit 1; }
NATIVE="$ASSET_ROOT/syn4seg"
mkdir -p "$WORK_ROOT"

echo "ASSET_ROOT = $ASSET_ROOT"
echo "REPO_ROOT  = $REPO_ROOT"
echo

find_one() {
    local found
    found=$(find "$1" -maxdepth 8 -name "$2" -o -maxdepth 8 -name "$2.1" 2>/dev/null | head -1)
    printf '%s' "$found"
}

normalize() {
    local f="$1"
    [ -z "$f" ] && return 0
    if [ ! -e "$f" ] && [ -e "$f.1" ]; then
        mv "$f.1" "$f" && echo "  改名 $(basename "$f").1 -> $(basename "$f")"
    fi
}

echo "[1/4] 权重改名"
VP_CKPT_DIR="$NATIVE/APE/exp/pascal/M2Former_os_32_layer_9/split${SPLIT}/resnet50/4/mask_loss_False/class_embed_False/snapshot"
if [ ! -d "$VP_CKPT_DIR" ]; then
    VP_CKPT_DIR="$(find "$NATIVE/APE/exp" -type d -path "*split${SPLIT}*/snapshot" 2>/dev/null | head -1)"
fi
SAM_CKPT="$NATIVE/SABR/model/sam_vit_h_4b8939.pth"
INIT_MODEL="$NATIVE/APE/initmodel/resnet50_v2.pth"

normalize "$VP_CKPT_DIR/best.pth"
normalize "$SAM_CKPT"
normalize "$INIT_MODEL"

echo "[2/4] 校验权重"
check() {
    local label="$1" path="$2"
    if [ ! -f "$path" ]; then
        echo "  缺失  $label -> $path"
        return 1
    fi
    python3 - "$path" <<'PY'
import sys, zipfile, torch
p = sys.argv[1]
try:
    obj = torch.load(p, map_location="cpu", weights_only=False)
    n = len(obj.get("state_dict", obj)) if isinstance(obj, dict) else -1
    print(f"  OK    {p.split('/')[-1]:<28} {n} 个张量")
except Exception as e:
    print(f"  FAIL  {p.split('/')[-1]:<28} {type(e).__name__}: {e}")
    sys.exit(1)
PY
    [ $? -eq 0 ] || return 1
    echo "        $path"
}

ok=0
check "VP checkpoint (split$SPLIT)" "$VP_CKPT_DIR/best.pth" && ok=$((ok+1))
check "SAM ViT-H" "$SAM_CKPT" && ok=$((ok+1))
check "ResNet-50 init" "$INIT_MODEL" && ok=$((ok+1))

echo
echo "[3/4] 让 APE 找得到骨干权重"
mkdir -p "$REPO_ROOT/APE/initmodel"
if [ -f "$INIT_MODEL" ]; then
    if [ -e "$REPO_ROOT/APE/initmodel/resnet50_v2.pth" ]; then
        echo "  已存在 APE/initmodel/resnet50_v2.pth"
    else
        ln -s "$INIT_MODEL" "$REPO_ROOT/APE/initmodel/resnet50_v2.pth" \
            && echo "  软链 APE/initmodel/resnet50_v2.pth -> $INIT_MODEL"
    fi
fi

echo
echo "[4/4] 生成 config.env"
DATA_ROOT="$ASSET_ROOT/data/pascal"
CONFIG="$HERE/config.env"
cat > "$CONFIG" <<EOF
# 由 bootstrap_assets.sh 于 $(date '+%Y-%m-%d %H:%M') 生成。
# 换机器时只改 ASSET_ROOT（以及下面 token），其余路径自动跟着走。
ASSET_ROOT=$ASSET_ROOT
WORK_ROOT=$WORK_ROOT

DATA_ROOT=$DATA_ROOT
VAL_LIST_REL=lists/pascal/val.txt
# 数据没就位时，data 步骤用这三项把 VOC2012 整理进 DATA_ROOT。
# 需要 val 的 1449 张图与标注，只要 VOC2012 本体，不需要 SBD 的 SegmentationClassAug。
# VOC_TAR=/path/VOCtrainval_11-May-2012.tar
# VOC_DIR=/path/VOCdevkit/VOC2012
# VOC_DOWNLOAD=1

VP_CKPT_DIR=$VP_CKPT_DIR
VP_CKPT_NAME=best

SAM_CKPT=$SAM_CKPT

HF_TOKEN=__FILL_ME__
DEEPSEEK_API_KEY=__FILL_ME__
# SD3.5-large 是 gated 仓库，HF_TOKEN 必须能下它。主站连不上时改镜像：
# HF_ENDPOINT=https://hf-mirror.com

DATASET=pascal
SPLIT=$SPLIT
SHOT=$SHOT

LAMBDA_P=0.85
LAMBDA_C=0.6
BETA=0.7
DELTA=5

PROMPTS_PER_CLASS=300
# 复用已有 prompt bank（不重新调 LLM），例如论文当初那份：
# REUSE_PROMPT_BANK=/path/to/generated_prompts.json
IMAGES_PER_CLASS=300
REAL_EVAL_IMAGES=200

SD35_CPU_OFFLOAD=1

CUDA_DEVICE=0

RUN_EXP1=1
RUN_EXP2=1
RUN_EXP3=1
EOF
echo "  写出 $CONFIG"

echo
echo "================ 配置结果 ================"
echo "  VP  : $VP_CKPT_DIR/best.pth"
echo "  SAM : $SAM_CKPT"
echo "  R50 : $INIT_MODEL"
echo "  数据: $DATA_ROOT"
echo "========================================="

missing=0
if [ ! -d "$DATA_ROOT/JPEGImages" ]; then
    echo
    echo "还缺 PASCAL 数据（$DATA_ROOT）。需要 JPEGImages/ 与 SegmentationClassAug/ 两份。"
    echo "  官方 VOC2012: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
    echo "  SegmentationClassAug 来自 SBD: https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/weakly-supervised-learning/semantic-boundaries-dataset"
    missing=1
fi
if [ "$DOWNLOAD" = "1" ] && [ "$missing" = "1" ]; then
    echo
    echo "尝试下载（失败不影响其它步骤）"
    mkdir -p "$ASSET_ROOT/data/download"
    VOC_URL="${VOC_URL:-http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar}"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --connect-timeout 20 -o "$ASSET_ROOT/data/download/VOC2012.tar" "$VOC_URL" \
            && echo "  下载完成，请解包并整理成 $DATA_ROOT/{JPEGImages,SegmentationClassAug}" \
            || echo "  下载失败（本机可能无法访问该站点）"
    fi
fi

echo
if [ "$ok" = "3" ]; then
    echo "三个权重都已就位。下一步："
    echo "  1) 填 config.env 里的 HF_TOKEN 与 DEEPSEEK_API_KEY"
    echo "  2) ./run_all.sh preflight"
else
    echo "有权重没找到，先补齐再继续。"
fi
