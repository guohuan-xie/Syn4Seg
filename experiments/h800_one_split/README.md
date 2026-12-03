# 单卡 H800 端到端跑 EXP1/EXP2/EXP3

对应审稿意见：

| 实验 | 审稿意见 | 产出 |
|---|---|---|
| EXP1 | R2-2 / R3-3 计算成本表 | `work/tables/exp1_cost.tex` |
| EXP2 | R1-4 每类 prompt 示例 | `work/tables/exp2_prompts.tex` |
| EXP3 | R1 Summary 伪标签逐阶段质量 | `work/tables/exp3_stage_quality.tex` |

## 一键跑

```bash
cd experiments/h800_one_split
./run_all.sh
```

第一条命令会在缺 `config.env` 时自动执行 `bootstrap_assets.sh`：把权重文件多余的 `.1` 后缀去掉、
给 APE 建好 `initmodel/resnet50_v2.pth`、逐个用 torch 校验能否读出、按实际路径生成 `config.env`。
之后的步骤是 `deps → data → ops → preflight → patch → exp2_prompts → exp1_images → exp1_ape_synth →
exp1_sabr_synth → exp3_real_subset → exp3_ape_real → exp3_sabr_real → exp3_metrics → tables`，
每步完成在 `$WORK_ROOT/.done/` 留标记，中断重跑会跳过已完成的。

`deps` 只查 Python 依赖并尝试补装 `segment-anything`，缺什么会把 pip 命令打进 `logs/deps.log`；
`data` 会在 `$DATA_ROOT` 空着时调用 `prepare_pascal.py` 从 VOC2012 整理出 val 的 1449 张
（软链，不复制 2 GB），数据源用 `config.env` 里的 `VOC_TAR` / `VOC_DIR` / `VOC_DOWNLOAD`。

单步运行：`./run_all.sh preflight`、`./run_all.sh netcheck`、`./run_all.sh bootstrap`、`./run_all.sh --force`。

HF 模型下载单独用 `./run_all.sh hfcheck`（或 `python3 hf_env.py`）：它会并发探官方源与镜像能不能取到
CLIP-L、CLIP-G、SD3.5 三个仓库，并给出该在 `config.env` 里写哪个 `HF_ENDPOINT`。
注意 `HDIG/prompts.py` 把 `HF_ENDPOINT` 写死成镜像，`run_hdig_prompts.py` 会在加载时把那行改写成
你配的值（磁盘上的 HDIG 不动），所以在 `config.env` 里设是有效的。

网络先跑 `./run_all.sh netcheck`：它把 PASCAL 数据源、HuggingFace / HF 镜像、PyPI、GitHub、
DeepSeek API 挨个探一遍并给出结论（能不能直接下数据、要不要设 `HF_ENDPOINT`）。
本机什么都连不上时，说明数据与 20 GB 权重都得从别的机器搬过来。

## 已经配好的 / 还要你准备的

已经在项目里配好（`bootstrap_assets.sh` 生成，权重来自仓库同级的 `syn4seg/`）：

| 资产 | 路径 |
|---|---|
| VP checkpoint (pascal split 3) | `syn4seg/APE/exp/pascal/M2Former_os_32_layer_9/split3/resnet50/4/mask_loss_False/class_embed_False/snapshot/best.pth` |
| SAM ViT-H | `syn4seg/SABR/model/sam_vit_h_4b8939.pth` |
| ResNet-50 骨干 | `syn4seg/APE/initmodel/resnet50_v2.pth`，并软链到 `APE/initmodel/resnet50_v2.pth` |

三个都验过：VP 是 16 个 query（15 base + 1 bg）的 base 训练结果，novel query 在微调时按 `num_novel`
拼接，与代码一致；SAM 的 sha256 与官方 `a7bf3b02…` 一致；ResNet-50 有 277 个张量。

还需要你准备，脚本只做力所能及的部分：

1. **PASCAL 数据**：`$DATA_ROOT/JPEGImages` 与 `$DATA_ROOT/SegmentationClassAug`。`data` 步骤用
   `prepare_pascal.py` 处理，三种来源任选：`VOC_DOWNLOAD=1` 自动下载官方 tar（1.9 GB，断点续传）、
   `VOC_TAR` 指本地 tar、`VOC_DIR` 指已解包的 `VOC2012`。
   给 tar 时**只从里面取出 val 需要的 2898 个文件**（1449 张图 + 标注，约 170 MB），
   流式扫一遍约一分钟；不解整包——整包三万多条成员，在共享盘上要跑十几分钟。
2. **`segment-anything`**：只被 SABR 用到。`deps` 步骤会先看本地 `$ASSET_ROOT/vendor/segment-anything`
   （或 `SAM_SRC`）有没有源码，再决定要不要联网 `pip install --no-deps`；两者都不成会把离线装法打出来，
   只是 EXP1 的 SABR 与 EXP3 会跑不了，EXP2 不受影响。
3. **两个 token**：`config.env` 里的 `HF_TOKEN`、`DEEPSEEK_API_KEY`（`config.env` 已被 `.gitignore`）。
   `run_all.sh` 会把它们 `export` 出去——`source` 只设 shell 变量，不 export 的话子进程
   `os.environ` 里读不到，SD3.5 这种 gated 仓库就会 401。单独跑某个脚本时它们由
   `llm_util.load_config_env()` 从同目录 `config.env` 补上。
   LLM 网关用 `DEEPSEEK_BASE_URL` + `LLM_MODEL` 指定，会自动补 `/v1`；模型名对不上时
   自动退到网关上的 deepseek 模型并在日志里写明用了哪个，所以换网关不用改代码。
   缺 `openai` 时 `run_hdig_prompts.py` 会退化成内置的标准库 HTTP 客户端，不需要额外装。
   `./run_all.sh llmcheck` 可以单独验一遍 key / base_url / 模型名；
   `python3 llm_util.py --scan 6` 会按真实任务体检候选（看能解析出几条编号 prompt）。
   注意有些推理型模型只回 `reasoning_content`、`content` 为空，HDIG 解析不到编号列表就生成不出 prompt，
   这种会被自动跳过。本仓库默认用该网关上实测可用的 `DeepSeek-V4-Flash-0731`。
4. **SD3.5-large 与两个 CLIP 文本编码器**：首次运行自动从 HuggingFace 下到 `$WORK_ROOT/hf_cache`，
   约 20 GB。H800 那台机器能连 HF 就行，不用预先下。
5. 形变注意力算子会在 `ops` 步骤自动编译（按当前卡的 compute capability 选 `TORCH_CUDA_ARCH_LIST`，
   H800 是 `9.0`），编译产物已装进 site-packages，不会提交到仓库。

每一步的完整输出都在 `$WORK_ROOT/logs/`（`deps.log`、`data.log`、`compile_ops.log`、`preflight.log`、
`driver.log`），事后排查只看这个目录就够。

`./run_all.sh preflight` 会把上面每一项逐条打勾或标红，红的就是还不能跑的原因。

### 步骤与产物

| 步骤 | 做什么 | 产物 |
|---|---|---|
| `deps` | 查 Python 依赖，能装就装 `segment-anything` | `logs/deps.log` |
| `data` | 从 VOC2012 整理出 val 的 1449 张（软链） | `$DATA_ROOT/{JPEGImages,SegmentationClassAug}` |
| `patch` | 生成 `APE/_enhance_mask_stages.py`（原文件不动）与两个专用 yaml，每次运行都重生成 | — |
| `exp2_prompts` | 为 split 3 的 5 个 novel 类各生成 300 条 prompt；设了 `REUSE_PROMPT_BANK` 时改为直接统计该文件 | `prompts/generated_prompts.json`、`exp2_prompts.json`、`exp2_call_stats.json` |
| `exp1_images` | SD3.5 合成并逐图计时，每 20 张把耗时落盘，中断续跑会合并前次样本 | `images/pascal/*.png`、`timing_images.json` |
| `exp1_ape_synth` | 在合成图上跑 APE，分别累计 VP 推理与 APF+APR 耗时 | `masks_synth/`、`timing_synth.json` |
| `exp1_sabr_synth` | 在合成图上跑 SABR 并计时 | `masks_synth_m3/`、`timing_sabr_synth.json` |
| `exp3_real_subset` | 从 `val.txt` 取真实图做软链 | `real_images/`、`real_sabr_images/` |
| `exp3_ape_real` | 真实图上跑 APE，落盘 M0/M1/M2 | `stages/M{0,1,2}/*.npy`、`masks_real/` |
| `exp3_sabr_real` | 真实图的 M2 → M3 | `masks_real_m3/` |
| `exp3_metrics` | 逐阶段 mIoU / 变化像素比例 | `exp3_stage_quality.json` |
| `tables` | 汇总 | `tables/*.tex`、`EXPERIMENT_RESULTS.md` |

耗时量级（H800，300 张/类 × 5 类 = 1500 张）：合成约 2.5 h，APE 约 10 min，SABR 约 30–60 min，
真实图部分约 10 min。想先跑通可以临时把 `PROMPTS_PER_CLASS` 和 `IMAGES_PER_CLASS` 调成 8，
`REAL_EVAL_IMAGES` 调成 10。

## 新版 PyTorch 的兼容处理

仓库里 vendored 的 Deformable-DETR 算子是很老的代码，在 PyTorch 2.x 上直接编译会失败：

```
ms_deform_attn_cuda.cu(69): error: no suitable conversion function from
"const at::DeprecatedTypeProperties" to "c10::ScalarType" exists
```

原因是 `AT_DISPATCH_FLOATING_TYPES(value.type(), ...)` 用了 `Tensor::type()`，新版只接受
`at::ScalarType`。已把 APE 与 M2F 两份算子的 `value.type()` 改成 `value.scalar_type()`、
`xxx.type().is_cuda()` 改成 `xxx.is_cuda()`，语义完全等价。

另外 `torch>=2.6` 把 `torch.load` 的 `weights_only` 默认值改成了 `True`，会读不出带 optimizer
状态的 checkpoint，因此 `APE/model/resnet.py` 加了显式 `weights_only=False` 的兼容加载，
插桩生成的 `_enhance_mask_stages.py` 里读 checkpoint 的地方也做了同样处理。

如果 `ops` 步骤仍然报上面那条 `DeprecatedTypeProperties`，说明跑的不是最新代码。

## 几个必须先知道的事实

**split 只能取 3。** `APE/enhance_mask.py` 里 `novel_classes = list(range(16, 21))` 是写死的，
它对应 PASCAL 内部标签空间的 16–20，即 split 3。换 split 需要先把那一行参数化，脚本会直接拒绝运行。

**EXP3 用的是真实图，不是合成图。** APF/APR/SABR 在论文流程里作用在没有 GT 的合成图上；
要量化「每个阶段把掩码改好还是改坏」只能换成有 GT 的真实图，让同样的算子跑一遍。写进补充材料时
必须这样讲清楚，否则会被当成在真实图上做训练。

**成本表没有外推。** 计时覆盖该 split 全部 1500 张图，不是抽样 100 张再线性放大。
SD3.5 默认沿用原实现的 `enable_model_cpu_offload()`（`SD35_CPU_OFFLOAD=1`），
H800 有 80 GB，把它设成 0 会明显更快；两个数字都可以报，但要在 caption 里写明用的是哪一种。

**λ 与 β 的取值。** `LAMBDA_P=0.85` 取的是代码默认值（`HDIG/prompts.py:43` 的 `similarity_threshold`）。
一开始按论文写的 0.6 跑过，实测每类只能收到几十条、而且越跑越慢：0.6 要求新 prompt 与已收下的**任何一条**
余弦相似度都低于 0.6，而同一类别的描述一旦超过二三十条，这个条件就几乎不可能满足，于是 5 条一批常常
一条都收不下。降到 0.85 才能收到目标条数。**论文正文里的 `\lambda_p=0.6` 必须同步改成 0.85**，
否则正文、代码、实验三者对不上。

**能用现成的 bank 就别重新生成。** `syn4seg/HDIG/generated_prompts.json` 是论文主结果当初真正用的
那份（pascal 20 类 × 300、coco 80 类 × 1000，全部收满）。设 `REUSE_PROMPT_BANK=<该文件>` 后，EXP2 跳过
LLM，只重算示例与两两余弦，几分钟出表；表注也会自动换成「论文训练图像实际使用的那份 bank」而不是
「按 λ_p 新接受的一批」——后者在 λ_p 到底是多少尚未确认时是没法写的。

`BETA` 仍是 0.5（`APE/enhance_mask.py:352`），论文正文写的是 0.7，这一处还没裁决——
它影响 APF/APR 的融合原型，改它就要重跑 EXP3，所以定稿前必须先定下来。

**成本表里有一行一次性开销。** 除了逐图计时的合成、VP 推理、APF+APR、SABR，表里还单列
1-shot 微调（`timing_synth.json` 的 `adapt_s`），只给 GPU-hours 不给 sec/image——它是整个 split 一次性付的，
摊到每张图上会失真。不漏这一行，审稿人问「总成本」时对不上。

**逐阶段表的「改动像素比例」只统计有标注的像素**（GT != 255），否则 SABR 在边界地带的重采样也会被算成改动。

**EXP2 的 max cosine 可能大于 λ_p。** HDIG 的过滤只把新 prompt 与**已有** bank 比较，
同一批（5 条）之间互不比较，所以全 bank 的最大两两余弦可能略超 λ_p。表注如实这么写了，
审稿人真要抠这一点时也不会抓到与代码不符的表述。

**M0/M1/M2 的落盘是插桩出来的。** `mk_ape_stages.py` 按唯一锚点字符串替换生成副本，锚点匹配数不等于 1
就报错退出，不会静默改错。插桩只加三件事：阶段落盘、计时、阈值从 config 读（缺省值仍是原来的 0.6/0.6/0.5，
所以不传 `--opts` 时行为与原脚本一致）。

## 结果怎么进论文

- `tables/exp1_cost.tex` → 替换 `revision_tracker.md` 附录 B 里那张带 `?` 的骨架表；补出后摘要与
  §V 的 "practical" 可以改回 "scalable"（T20）。
- `tables/exp2_prompts.tex` → 补充材料新增一节，回应 R1-4；表里最后两列的余弦相似度直接回答
  审稿人「HDIG 的收益是来自语义覆盖还是仅仅来自措辞变化」。
- `tables/exp3_stage_quality.tex` → 补充材料新增一节，回应 R1 在 Summary 里提到的
  「三个阶段怎么相互作用」。这张表能显示 APF 降 FP、APR 补 recall、SABR 只动边界。
