#!/usr/bin/env bash
# 单卡 H800 上端到端跑 EXP1（成本）/ EXP2（prompt 示例）/ EXP3（逐阶段掩码质量）。
# 用法:
#   ./run_all.sh              # 一键：缺配置时自动 bootstrap，然后跑到尾
#   ./run_all.sh bootstrap    # 只配权重与环境
#   ./run_all.sh preflight    # 只跑某一步（见下方 STEPS）
#   ./run_all.sh --force      # 忽略已完成标记
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
CONFIG="${CONFIG:-$HERE/config.env}"

FORCE=0
TARGET=""
for a in "$@"; do
    case "$a" in
        --force) FORCE=1 ;;
        *) TARGET="$a" ;;
    esac
done

if [ "$TARGET" = "bootstrap" ]; then
    exec "$HERE/bootstrap_assets.sh"
fi

if [ ! -f "$CONFIG" ]; then
    echo "没有 $CONFIG，先跑一次 bootstrap 把权重配好。"
    "$HERE/bootstrap_assets.sh" || exit 1
    [ -f "$CONFIG" ] || { echo "bootstrap 没能生成 config.env"; exit 1; }
fi
# shellcheck disable=SC1090
source "$CONFIG"

for v in DATA_ROOT VP_CKPT_DIR SAM_CKPT WORK_ROOT; do
    if [ -z "${!v:-}" ] || [[ "${!v}" == *__FILL_ME__* ]]; then
        echo "config.env 里的 $v 还没填"
        exit 1
    fi
done

# source 只是设了 shell 变量，子进程读 os.environ 读不到，凭据必须显式 export
export HF_TOKEN="${HF_TOKEN:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HOME="${HF_HOME:-$WORK_ROOT/hf_cache}"
# 主站不通时用镜像（huggingface_hub / diffusers 认这个变量）
if [ -n "${HF_ENDPOINT:-}" ]; then export HF_ENDPOINT; fi
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}"
export DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-}"
export LLM_MODEL="${LLM_MODEL:-deepseek-chat}"

# 要在 source 之后算：RUN_EXP* 是在 config.env 里定的
STAGES=""
[ "${RUN_EXP1:-1}" = "1" ] && STAGES="$STAGES,exp1"
[ "${RUN_EXP2:-1}" = "1" ] && STAGES="$STAGES,exp2"
[ "${RUN_EXP3:-1}" = "1" ] && STAGES="$STAGES,exp3"
STAGES="${STAGES#,}"

SPLIT="${SPLIT:-3}"
SHOT="${SHOT:-1}"
WORK="$WORK_ROOT"
DONE="$WORK/.done"
LOGS="$WORK/logs"
mkdir -p "$DONE" "$LOGS" "$WORK_ROOT/hf_cache"

if [ "$SPLIT" != "3" ]; then
    echo "注意: APE/enhance_mask.py 里 novel_classes 固定为 16..21，对应 split 3。"
    echo "      换 split 需要先把该行参数化，否则 APF/APR 会作用在错误的类上。"
    exit 1
fi

NOVEL_NAMES="$(python3 - "$REPO_ROOT" "$SPLIT" <<'PY'
import importlib.util, sys
repo, split = sys.argv[1], int(sys.argv[2])
spec = importlib.util.spec_from_file_location("c", f"{repo}/HDIG/classes.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ids = list(range(5 * split + 1, 5 * split + 6))
print(",".join(m.classId2className["pascal"][i] for i in ids))
PY
)"
if [ -z "$NOVEL_NAMES" ]; then echo "无法解析 novel 类名"; exit 1; fi

log() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$LOGS/driver.log" >&2; }

need() {
    local name="$1"
    if [ -n "$TARGET" ] && [ "$TARGET" != "$name" ]; then return 1; fi
    if [ -n "$TARGET" ]; then return 0; fi
    if [ "$FORCE" = "0" ] && [ -f "$DONE/$name" ]; then
        log "跳过 $name（已完成）"
        return 1
    fi
    return 0
}

mark() { touch "$DONE/$1"; }

# 单个实验失败不该把整条流程掐断：EXP1 被 SD3.5 卡住时，EXP3 仍然能跑完。
FAILED=""
fail() {
    log "步骤 $1 失败: $2"
    log "  日志: $LOGS/$1.log（修好后单独跑: ./run_all.sh $1）"
    FAILED="$FAILED $1"
}

step_netcheck() {
    need netcheck || return 0
    log "netcheck: 探一遍数据 / 模型 / 包需要的域名"
    python3 "$HERE/netcheck.py" 2>&1 | tee "$LOGS/netcheck.log"
    mark netcheck
}

step_hfcheck() {
    if [ "${RUN_EXP1:-1}" != "1" ] && [ "${RUN_EXP2:-1}" != "1" ]; then return 0; fi
    need hfcheck || return 0
    log "hfcheck: 探 HF 各下载源能否取到需要的仓库"
    python3 "$HERE/hf_env.py" 2>&1 | tee "$LOGS/hfcheck.log"
    mark hfcheck      # 只是信息，不拦流程
}

step_llmcheck() {
    need llmcheck || return 0
    log "llmcheck: 验 LLM 网关、key 与模型名"
    python3 "$HERE/llm_util.py" \
        --base-url "${DEEPSEEK_BASE_URL:-}" \
        --api-key "${DEEPSEEK_API_KEY:-}" \
        --model "${LLM_MODEL:-deepseek-chat}" 2>&1 | tee "$LOGS/llmcheck.log"
    grep -q "^结果     : OK" "$LOGS/llmcheck.log" && mark llmcheck
}

step_deps() {
    need deps || return 0
    log "deps: 检查 Python 依赖"
    : > "$LOGS/deps.log"
    local miss=""
    python3 -c "import segment_anything" 2>/dev/null || miss="$miss segment_anything"
    python3 -c "import cv2" 2>/dev/null || miss="$miss opencv-python"
    python3 -c "import scipy" 2>/dev/null || miss="$miss scipy"
    python3 -c "import diffusers" 2>/dev/null || miss="$miss diffusers"
    python3 -c "import transformers" 2>/dev/null || miss="$miss transformers"
    if [ -z "$miss" ]; then
        log "deps: 齐全"
        mark deps
        return 0
    fi
    log "deps: 缺 ->$miss"
    if [[ "$miss" == *segment_anything* ]]; then
        local local_src=""
        for d in "${SAM_SRC:-}" "${ASSET_ROOT:-}/vendor/segment-anything" "${ASSET_ROOT:-}/segment-anything"; do
            if [ -n "$d" ] && [ -d "$d" ]; then local_src="$d"; break; fi
        done
        if [ -n "$local_src" ]; then
            log "deps: 用本地源码安装 $local_src"
            timeout 300 python3 -m pip install --no-deps "$local_src" 2>&1 | tee -a "$LOGS/deps.log"
        else
            # 设了代理就认为可能通（pip 会走代理）；否则直接探一次，避免离线机器上干等
            local online=0
            if [ -n "${https_proxy:-}${HTTPS_PROXY:-}${http_proxy:-}${HTTP_PROXY:-}" ]; then
                online=1
            elif python3 - <<'PY'
import socket, sys
for host in ("github.com", "pypi.org"):
    try:
        socket.create_connection((host, 443), timeout=5).close()
        sys.exit(0)
    except Exception:
        pass
sys.exit(1)
PY
            then
                online=1
            fi
            if [ "$online" = "1" ]; then
                log "deps: 尝试安装 segment-anything（--no-deps，避免改动已有的 torch）"
                timeout 300 python3 -m pip install --no-deps --timeout 20 --retries 1 \
                    "git+https://github.com/facebookresearch/segment-anything.git" \
                    2>&1 | tee -a "$LOGS/deps.log"
            else
                log "deps: 到 github.com / pypi.org 都不通，跳过自动安装"
            fi
        fi
    fi

    miss=""
    python3 -c "import segment_anything" 2>/dev/null || miss="$miss segment_anything"
    python3 -c "import cv2" 2>/dev/null || miss="$miss opencv-python"
    python3 -c "import scipy" 2>/dev/null || miss="$miss scipy"
    python3 -c "import diffusers" 2>/dev/null || miss="$miss diffusers"
    python3 -c "import transformers" 2>/dev/null || miss="$miss transformers"
    if [ -z "$miss" ]; then
        log "deps: 齐全（segment-anything 已装好）"
        mark deps
        return 0
    fi
    log "deps: 仍缺 ->$miss"
    for m in $miss; do
        case "$m" in
            segment_anything)
                log "      $m 只被 SABR 用到，会阻塞 EXP1 的 SABR 与 EXP3。离线装法："
                log "        在有网的机器上 git clone 后整目录拷过来，再"
                log "        python3 -m pip install --no-deps /path/to/segment-anything" ;;
            opencv-python)  log "      $m: python3 -m pip install opencv-python-headless" ;;
            *)              log "      $m: python3 -m pip install $m" ;;
        esac
    done
}

step_data() {
    need data || return 0
    if [ -d "$DATA_ROOT/JPEGImages" ] && [ -d "$DATA_ROOT/SegmentationClassAug" ]; then
        log "data: 已存在（$(ls "$DATA_ROOT/JPEGImages" 2>/dev/null | wc -l) 张图），跳过"
        mark data
        return 0
    fi
    log "data: 准备 PASCAL（只需 VOC2012 val 的 1449 张，不需要 SBD）"
    local args=()
    [ -n "${VOC_DIR:-}" ] && args+=(--voc-dir "$VOC_DIR")
    [ -n "${VOC_TAR:-}" ] && args+=(--voc-tar "$VOC_TAR")
    [ "${VOC_DOWNLOAD:-0}" = "1" ] && args+=(--download)
    if python3 "$HERE/prepare_pascal.py" \
            --data-root "$DATA_ROOT" \
            --val-list "$REPO_ROOT/APE/lists/pascal/val.txt" \
            ${args[@]+"${args[@]}"} 2>&1 | tee "$LOGS/data.log"; then
        [ -d "$DATA_ROOT/SegmentationClassAug" ] && mark data
    else
        log "data: 没准备好，详见 $LOGS/data.log"
        log "      可以手动把数据放到 $DATA_ROOT/{JPEGImages,SegmentationClassAug}"
        log "      或在 config.env 里设 VOC_TAR=/path/VOCtrainval_11-May-2012.tar"
    fi
}

step_ops() {
    local arch
    arch="$(python3 -c 'import torch;c=torch.cuda.get_device_capability(0);print(f"{c[0]}.{c[1]}")' 2>/dev/null)"
    [ -z "$arch" ] && arch="9.0"
    if [ -n "$TARGET" ]; then
        [ "$TARGET" = "ops" ] || return 0
    elif [ "$FORCE" = "0" ] && [ -f "$DONE/ops_sm$arch" ]; then
        log "跳过 ops（sm_$arch 已编译）"
        return 0
    fi
    if python3 -c "import torch, MultiScaleDeformableAttention" 2>/dev/null; then
        log "ops: 形变注意力算子已可用（sm_$arch），跳过编译"
        mark "ops_sm$arch"
        return 0
    fi
    python3 - <<'PYEOF' 2>&1 | tee "$LOGS/compile_ops.log"
import platform, subprocess, torch
print("torch      ", torch.__version__)
print("cuda(torch)", torch.version.cuda)
print("python     ", platform.python_version())
print("gcc        ", subprocess.run(["gcc", "-dumpversion"], capture_output=True, text=True).stdout.strip())
PYEOF
    log "ops: 编译 APE 形变注意力算子（sm_$arch, MAX_JOBS=${MAX_JOBS:-4}）"
    ( cd "$REPO_ROOT/APE/model/ops" && rm -rf build dist ./*.egg-info && \
        TORCH_CUDA_ARCH_LIST="$arch" FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-4}" \
        python3 setup.py build install ) 2>&1 | tee -a "$LOGS/compile_ops.log"
    if ! python3 -c "import torch, MultiScaleDeformableAttention" 2>/dev/null; then
        if grep -q "DeprecatedTypeProperties" "$LOGS/compile_ops.log"; then
            log "ops: 源码还在用旧版 PyTorch 的 .type() API，需要 .scalar_type()。"
            log "     本仓库已修好；若仍报此错，说明跑的不是最新代码。"
        fi
        log "ops: 编译或加载失败，完整日志 $LOGS/compile_ops.log"
        exit 1
    fi
    mark "ops_sm$arch"
}

step_preflight() {
    need preflight || return 0
    log "preflight: 环境自检"
    python3 "$HERE/preflight.py" \
        --repo-root "$REPO_ROOT" \
        --data-root "$DATA_ROOT" \
        --vp-ckpt-dir "$VP_CKPT_DIR" \
        --vp-ckpt-name "${VP_CKPT_NAME:-best}" \
        --sam-ckpt "$SAM_CKPT" \
        --work-root "$WORK" \
        --split "$SPLIT" \
        --stages "$STAGES" \
        --log "$LOGS/preflight.log" || exit 1
    mark preflight
}

step_patch() {
    # 故意不缓存：生成的 yaml 里嵌了 DATA_ROOT / WORK_ROOT 等绝对路径，
    # 换了路径却沿用旧 marker 会静默跑到别的目录。重生成不到一秒。
    log "patch: 生成插桩版 APE 与专用 yaml"
    python3 "$HERE/mk_ape_stages.py" \
        --repo-root "$REPO_ROOT" \
        --work-root "$WORK" \
        --data-root "$DATA_ROOT" \
        --vp-ckpt-dir "$VP_CKPT_DIR" \
        --vp-ckpt-name "${VP_CKPT_NAME:-best}" \
        --split "$SPLIT" \
        --shot "$SHOT" \
        --lambda-c "${LAMBDA_C:-0.6}" \
        --beta "${BETA:-0.7}" \
        --synth-infer-dir "$WORK/images/pascal" \
        --real-infer-dir "$WORK/real_images" || exit 1
    mark patch
}

step_exp2_prompts() {
    [ "${RUN_EXP2:-1}" = "1" ] || return 0
    need exp2_prompts || return 0
    local reuse=""
    if [ -n "${REUSE_PROMPT_BANK:-}" ]; then
        log "EXP2: 不重新生成，直接统计已有 bank: $REUSE_PROMPT_BANK"
        reuse="--reuse-bank $REUSE_PROMPT_BANK"
    else
        log "EXP2: 为 $NOVEL_NAMES 生成 prompt 并统计多样性"
    fi
    python3 "$HERE/run_hdig_prompts.py" \
        --repo-root "$REPO_ROOT" \
        --work-root "$WORK" \
        --split "$SPLIT" \
        --per-class "${PROMPTS_PER_CLASS:-300}" \
        --lambda-p "${LAMBDA_P:-0.85}" \
        --base-url "${DEEPSEEK_BASE_URL:-}" \
        --hf-endpoint "${HF_ENDPOINT:-}" \
        --model "${LLM_MODEL:-deepseek-chat}" \
        $reuse \
        --device "cuda:0" 2>&1 | tee "$LOGS/exp2_prompts.log"
    if [ ! -f "$WORK/prompts/generated_prompts.json" ]; then
        fail exp2_prompts "没生成 generated_prompts.json"
        return 1
    fi
    mark exp2_prompts
}

step_exp1_images() {
    [ "${RUN_EXP1:-1}" = "1" ] || return 0
    need exp1_images || return 0
    log "EXP1: SD3.5 合成并计时（${IMAGES_PER_CLASS:-300} 张/类）"
    local off_arg=""
    [ "${SD35_CPU_OFFLOAD:-1}" = "0" ] && off_arg="--no-offload"
    python3 "$HERE/run_hdig_images.py" \
        --repo-root "$REPO_ROOT" \
        --work-root "$WORK" \
        --prompt-json "$WORK/prompts/generated_prompts.json" \
        --classes "$NOVEL_NAMES" \
        --per-class "${IMAGES_PER_CLASS:-300}" \
        $off_arg 2>&1 | tee "$LOGS/exp1_images.log"
    local n
    n=$(ls "$WORK/images/pascal" 2>/dev/null | wc -l)
    if [ "$n" -le 0 ]; then
        fail exp1_images "一张图都没生成（SD3.5 权重/权限问题看 $LOGS/exp1_images.log）"
        return 1
    fi
    mark exp1_images
}

step_exp1_ape_synth() {
    [ "${RUN_EXP1:-1}" = "1" ] || return 0
    need exp1_ape_synth || return 0
    log "EXP1: APE 在合成图上跑一遍（计时 VP 推理与 APF+APR）"
    ( cd "$REPO_ROOT/APE" && python3 _enhance_mask_stages.py \
        --config config/_exp_synth.yaml \
        --opts gpus "[0]" shot "$SHOT" split "$SPLIT" \
               cosine_threshold "${LAMBDA_C:-0.6}" reassign_threshold "${LAMBDA_C:-0.6}" \
               beta "${BETA:-0.7}" ) 2>&1 | tee "$LOGS/exp1_ape_synth.log"
    if [ ! -f "$WORK/timing_synth.json" ]; then
        fail exp1_ape_synth "没有拿到 timing_synth.json"
        return 1
    fi
    mark exp1_ape_synth
}

step_exp1_sabr_synth() {
    [ "${RUN_EXP1:-1}" = "1" ] || return 0
    need exp1_sabr_synth || return 0
    local n_in n_out t0 t1
    n_in=$(ls "$WORK/masks_synth" 2>/dev/null | wc -l)
    if [ "$n_in" -le 0 ]; then
        fail exp1_sabr_synth "前置 masks_synth 为空（先修 exp1_images / exp1_ape_synth）"
        return 1
    fi
    log "EXP1: SABR 在合成图上跑一遍（计时，$n_in 张）"
    t0=$(date +%s.%N)
    ( cd "$REPO_ROOT/SABR" && python3 sabr_refine.py \
        --image-dir "$WORK/images/pascal" \
        --mask-dir "$WORK/masks_synth" \
        --output-dir "$WORK/masks_synth_m3" \
        --sam-checkpoint "$SAM_CKPT" \
        --sam-model-type vit_h \
        --delta "${DELTA:-5}" \
        --gpus 0 ) 2>&1 | tee "$LOGS/exp1_sabr_synth.log"
    t1=$(date +%s.%N)
    n_out=$(ls "$WORK/masks_synth_m3" 2>/dev/null | wc -l)
    if [ "$n_out" -le 0 ]; then
        fail exp1_sabr_synth "masks_synth_m3 为空"
        return 1
    fi
    python3 -c 'import json,sys; json.dump({"wall_s": float(sys.argv[2])-float(sys.argv[1]), "images": int(sys.argv[3])}, open(sys.argv[4],"w"))' \
        "$t0" "$t1" "$n_out" "$WORK/timing_sabr_synth.json"
    mark exp1_sabr_synth
}

step_exp3_real_subset() {
    [ "${RUN_EXP3:-1}" = "1" ] || return 0
    need exp3_real_subset || return 0
    log "EXP3: 从 val.txt 取 ${REAL_EVAL_IMAGES:-200} 张真实图，做软链"
    python3 - "$REPO_ROOT" "$DATA_ROOT" "$WORK" "${REAL_EVAL_IMAGES:-200}" <<'PY'
import os, sys
repo, data, work, limit = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lines = [l.split()[0] for l in open(f"{repo}/APE/lists/pascal/val.txt", encoding="utf-8")
         if l.strip()]
img_dir = os.path.join(work, "real_images")
png_dir = os.path.join(work, "real_sabr_images")
os.makedirs(img_dir, exist_ok=True)
os.makedirs(png_dir, exist_ok=True)
made = 0
for rel in lines:
    src = os.path.join(data, rel)
    if not os.path.isfile(src):
        continue
    stem = os.path.splitext(os.path.basename(src))[0]
    for dst, ext in ((os.path.join(img_dir, stem + os.path.splitext(src)[1]), None),
                     (os.path.join(png_dir, stem + ".png"), None)):
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(src), dst)
    made += 1
    if made >= limit:
        break
print(f"真实图 {made} 张 -> {img_dir} / {png_dir}")
assert made > 0
PY
    mark exp3_real_subset
}

step_exp3_ape_real() {
    [ "${RUN_EXP3:-1}" = "1" ] || return 0
    need exp3_ape_real || return 0
    log "EXP3: APE 在真实图上跑，落盘 M0/M1/M2"
    ( cd "$REPO_ROOT/APE" && python3 _enhance_mask_stages.py \
        --config config/_exp_real.yaml \
        --opts gpus "[0]" shot "$SHOT" split "$SPLIT" \
               cosine_threshold "${LAMBDA_C:-0.6}" reassign_threshold "${LAMBDA_C:-0.6}" \
               beta "${BETA:-0.7}" ) 2>&1 | tee "$LOGS/exp3_ape_real.log"
    if [ ! -d "$WORK/stages/M0" ]; then
        fail exp3_ape_real "没有落盘 M0/M1/M2"
        return 1
    fi
    mark exp3_ape_real
}

step_exp3_sabr_real() {
    [ "${RUN_EXP3:-1}" = "1" ] || return 0
    need exp3_sabr_real || return 0
    local n_in n_out
    n_in=$(ls "$WORK/masks_real" 2>/dev/null | wc -l)
    if [ "$n_in" -le 0 ]; then
        fail exp3_sabr_real "前置 masks_real 为空（先修 exp3_ape_real）"
        return 1
    fi
    log "EXP3: SABR 在真实图的 M2 上跑，得到 M3（$n_in 张）"
    ( cd "$REPO_ROOT/SABR" && python3 sabr_refine.py \
        --image-dir "$WORK/real_sabr_images" \
        --mask-dir "$WORK/masks_real" \
        --output-dir "$WORK/masks_real_m3" \
        --sam-checkpoint "$SAM_CKPT" \
        --sam-model-type vit_h \
        --delta "${DELTA:-5}" \
        --gpus 0 ) 2>&1 | tee "$LOGS/exp3_sabr_real.log"
    n_out=$(ls "$WORK/masks_real_m3" 2>/dev/null | wc -l)
    if [ "$n_out" -le 0 ]; then
        fail exp3_sabr_real "masks_real_m3 为空"
        return 1
    fi
    mark exp3_sabr_real
}

step_exp3_metrics() {
    [ "${RUN_EXP3:-1}" = "1" ] || return 0
    need exp3_metrics || return 0
    log "EXP3: 计算逐阶段 mIoU 与像素改动比例"
    rm -f "$WORK/exp3_stage_quality.json"
    python3 "$HERE/stage_metrics.py" \
        --work-root "$WORK" \
        --data-root "$DATA_ROOT" \
        --split "$SPLIT" 2>&1 | tee "$LOGS/exp3_metrics.log"
    if [ ! -f "$WORK/exp3_stage_quality.json" ]; then
        fail exp3_metrics "没有产出 exp3_stage_quality.json"
        return 1
    fi
    mark exp3_metrics
}

step_tables() {
    if [ -n "$TARGET" ] && [ "$TARGET" != "tables" ]; then return 0; fi
    # 故意不用 marker 短路：前置某一步补跑完后必须重刷三张表，这里不到一秒。
    log "汇总三张表"
    python3 "$HERE/make_tables.py" \
        --work-root "$WORK" \
        --downstream-novel-miou "${DOWNSTREAM_NOVEL_MIOU:-0}" 2>&1 | tee "$LOGS/tables.log"
    mark tables
}

STEPS="bootstrap netcheck hfcheck deps llmcheck data ops preflight patch exp2_prompts exp1_images exp1_ape_synth exp1_sabr_synth
       exp3_real_subset exp3_ape_real exp3_sabr_real exp3_metrics tables"

if [ -n "$TARGET" ] && [[ " $STEPS " != *" $TARGET "* ]]; then
    echo "未知步骤 '$TARGET'。可用: $STEPS"
    exit 2
fi

step_netcheck
step_hfcheck
step_deps
step_llmcheck
step_data
step_ops
step_preflight
step_patch
step_exp2_prompts
step_exp1_images
step_exp1_ape_synth
step_exp1_sabr_synth
step_exp3_real_subset
step_exp3_ape_real
step_exp3_sabr_real
step_exp3_metrics
step_tables

if [ -n "$FAILED" ]; then
    log "以下步骤失败:$FAILED"
    log "其余步骤已经跑完，产物在 $WORK；修好失败的步骤后单独补跑，例如: ./run_all.sh exp1_images"
    exit 1
fi
if [ -n "$TARGET" ]; then
    log "步骤 $TARGET 执行完毕。"
else
    log "全部完成。结果: $WORK/EXPERIMENT_RESULTS.md  表: $WORK/tables/"
fi
