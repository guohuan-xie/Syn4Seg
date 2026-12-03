#!/usr/bin/env python3
"""环境自检。

每一项都标注它阻塞哪个实验，只报告你实际要跑的那些。
输出默认同时写一份到 <work>/logs/preflight.log，方便事后排查。
"""
import argparse
import importlib.util
import os
import shutil
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_util  # noqa: E402

STAGE_NAMES = {"exp1": "EXP1 成本", "exp2": "EXP2 prompt", "exp3": "EXP3 掩码质量"}


def _load_classes(path):
    spec = importlib.util.spec_from_file_location("c", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.classId2className


class Report:
    def __init__(self, stages):
        self.stages = stages
        self.rows = []
        self.blocking = 0

    def add(self, ok, name, detail, blocks=()):
        hit = [s for s in blocks if s in self.stages]
        self.rows.append((ok, name, detail, tuple(hit)))
        if not ok and hit:
            self.blocking += 1

    def dump(self, stream=sys.stdout):
        width = max(len(r[1]) for r in self.rows) + 2
        out = []
        out.append("")
        out.append("=" * 96)
        out.append(f"{'':2}{'检查项'.ljust(width)}{'结果':<6}{'影响'}")
        out.append("-" * 96)
        for ok, name, detail, hit in self.rows:
            mark = "OK" if ok else ("FAIL" if hit else "WARN")
            scope = "/".join(hit) if hit else "-"
            out.append(f"  {name.ljust(width)}{mark:<6}{scope:<16}{detail}")
        out.append("=" * 96)
        if self.blocking:
            out.append(f"有 {self.blocking} 项阻塞问题（影响你这次要跑的 " +
                       "/".join(STAGE_NAMES[s] for s in self.stages) + "），先修完再跑。")
        else:
            out.append("自检通过。")
        for line in out:
            print(line, file=stream)
        return 1 if self.blocking else 0


def main():
    llm_util.load_config_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--vp-ckpt-dir", required=True)
    ap.add_argument("--vp-ckpt-name", default="best")
    ap.add_argument("--sam-ckpt", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--stages", default="exp1,exp2,exp3")
    ap.add_argument("--log", default="")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    repo = os.path.abspath(args.repo_root)
    r = Report(stages)

    sink = open(args.log, "w", encoding="utf-8") if args.log else None

    def emit():
        code = r.dump()
        if sink:
            r.dump(sink)
            sink.close()
        return code

    def checks():
        unfilled = [k for k, v in os.environ.items()
                    if k in ("DATA_ROOT", "VP_CKPT_DIR", "SAM_CKPT", "WORK_ROOT")
                    and "__FILL_ME__" in str(v)]
        r.add(not unfilled, "config.env 已填写",
              "未填: " + ", ".join(unfilled) if unfilled else "ok", blocks=stages)

        try:
            import torch
            r.add(True, "torch", torch.__version__)
            if not torch.cuda.is_available():
                r.add(False, "CUDA 可用", "torch.cuda.is_available()=False", blocks=stages)
                return
            cap = torch.cuda.get_device_capability(0)
            n = torch.cuda.device_count()
            name = torch.cuda.get_device_name(0)
            r.add(True, "GPU", f"{n} 张，使用 {name} sm_{cap[0]}{cap[1]}")
            if n > 1:
                r.add(False, "多卡机器", "脚本按单卡写死 gpus=0，其余卡不会用到")
            if cap[0] != 9:
                r.add(False, "架构", f"sm_{cap[0]}{cap[1]} 不是 Hopper，脚本仍可跑")
        except Exception as e:
            r.add(False, "import torch", repr(e), blocks=stages)
            return

        sys.path.insert(0, os.path.join(repo, "APE"))
        try:
            import torch  # noqa: F811  必须先导入 torch，否则扩展会缺 libc10.so
            import MultiScaleDeformableAttention  # noqa: F401
            r.add(True, "APE 形变注意力算子", "已可用", blocks=("exp1", "exp3"))
        except Exception as e:
            r.add(False, "APE 形变注意力算子",
                  f"{type(e).__name__}: 未编译或加载失败，跑 ./run_all.sh ops", blocks=("exp1", "exp3"))
        sys.path.pop(0)

        try:
            import detectron2
            r.add(True, "detectron2", detectron2.__version__)
        except Exception:
            r.add(False, "detectron2", "未安装；只有 M2F 重训需要，这三个实验不需要")

        for mod, blocks, hint in (
            ("diffusers", ("exp1", "exp2"), "pip install diffusers"),
            ("transformers", ("exp1", "exp2"), "pip install transformers"),
            ("google.protobuf", ("exp1",), "pip install protobuf（SD3.5 的 T5 tokenizer 必用）"),
            ("sentencepiece", ("exp1",), "pip install sentencepiece（SD3.5 的 T5 tokenizer 必用）"),
            ("openai", (), "缺失会自动退化为内置的极简 HTTP 客户端，不需要装"),
            ("segment_anything", ("exp1", "exp3"),
             "pip install --no-deps git+https://github.com/facebookresearch/segment-anything.git"),
            ("cv2", ("exp1", "exp3"), "pip install opencv-python"),
            ("scipy", ("exp1", "exp3"), "pip install scipy"),
        ):
            try:
                loaded = __import__(mod)
                if mod == "openai" and not hasattr(loaded, "OpenAI"):
                    raise ImportError("已安装的 openai 是 1.0 之前的旧版，缺 OpenAI 类")
                r.add(True, f"import {mod}", getattr(loaded, "__version__", "ok"), blocks=blocks)
            except Exception as e:
                r.add(False, f"import {mod}", f"{hint}" if str(e) == "" else f"{hint}（{e}）", blocks=blocks)

        data = os.path.abspath(args.data_root)
        need_data = ("exp1", "exp3")
        r.add(os.path.isdir(os.path.join(data, "JPEGImages")), "PASCAL JPEGImages",
              os.path.join(data, "JPEGImages"), blocks=need_data)
        r.add(os.path.isdir(os.path.join(data, "SegmentationClassAug")), "PASCAL SegmentationClassAug",
              os.path.join(data, "SegmentationClassAug"), blocks=need_data)

        val_list = os.path.join(repo, "APE", "lists", "pascal", "val.txt")
        if os.path.isfile(val_list):
            lines = [l for l in open(val_list, encoding="utf-8").read().splitlines() if l.strip()]
            missing = 0
            for line in lines[:50]:
                if not os.path.isfile(os.path.join(data, line.split()[0])):
                    missing += 1
            r.add(missing == 0, "val.txt 图像存在", f"{len(lines)} 条，前 50 条缺 {missing}", blocks=need_data)
            if lines:
                seg_sample = os.path.join(data, lines[0].split()[-1])
                if os.path.isfile(seg_sample):
                    from PIL import Image
                    mode = Image.open(seg_sample).mode
                    r.add(mode == "L", "SegmentationClassAug 灰度模式",
                          f"mode={mode}" if mode == "L"
                          else f"mode={mode}（VOC 调色板 PNG 会使 cv2.IMREAD_GRAYSCALE 把 255 读成 220，需转 L）",
                          blocks=need_data)
        else:
            r.add(False, "APE/lists/pascal/val.txt", "不存在", blocks=need_data)

        init_model = os.path.join(repo, "APE", "initmodel", "resnet50_v2.pth")
        r.add(os.path.isfile(init_model), "ResNet-50 骨干权重",
              init_model if os.path.isfile(init_model)
              else f"不存在: {init_model}（APE/model/resnet.py 里路径写死）", blocks=("exp1", "exp3"))

        ckpt = os.path.join(os.path.abspath(args.vp_ckpt_dir), f"{args.vp_ckpt_name}.pth")
        r.add(os.path.isfile(ckpt), "VP checkpoint",
              ckpt if os.path.isfile(ckpt) else f"不存在: {ckpt}", blocks=("exp1", "exp3"))
        r.add(os.path.isfile(os.path.abspath(args.sam_ckpt)), "SAM checkpoint",
              os.path.abspath(args.sam_ckpt), blocks=("exp1", "exp3"))

        try:
            classes = _load_classes(os.path.join(repo, "APE", "dataset", "classes.py"))["pascal"]
            novel = ", ".join(f"{c}:{classes[c]}" for c in range(16, 21))
        except Exception as e:
            novel = f"读不出 APE/dataset/classes.py（{type(e).__name__}），不影响运行"
        r.add(args.split == 3, "split 与代码硬编码一致",
              "APE/enhance_mask.py 里 novel_classes 固定为 16..21，对应 split 3", blocks=("exp1", "exp3"))
        r.add(True, "本 split 的 novel 类", novel)

        work = os.path.abspath(args.work_root)
        try:
            os.makedirs(work, exist_ok=True)
            probe = os.path.join(work, ".probe")
            open(probe, "w").close()
            os.remove(probe)
            r.add(True, "WORK_ROOT 可写", work, blocks=stages)
        except Exception as e:
            r.add(False, "WORK_ROOT 可写", f"{work}: {e}", blocks=stages)
        try:
            free_gb = shutil.disk_usage(work).free / 2 ** 30
            r.add(free_gb > 40, "WORK_ROOT 剩余空间", f"{free_gb:.0f} GB（需 >40 GB）")
        except Exception:
            pass

        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        hub = os.path.join(hf_home, "hub")
        # 未缓存不算阻塞：首次运行会自己下。这里只是提醒需要留出时间和磁盘。
        cached = {}
        for mid in ("models--stabilityai--stable-diffusion-3.5-large",
                    "models--openai--clip-vit-large-patch14",
                    "models--laion--CLIP-ViT-bigG-14-laion2B-39B-b160k"):
            cached[mid] = os.path.isdir(os.path.join(hub, mid))
            r.add(cached[mid], f"HF 缓存 {mid.split('--')[-1][:26]}",
                  "已缓存" if cached[mid] else f"未缓存，首次运行自动下载到 {hub}")
        sd35_cached = cached["models--stabilityai--stable-diffusion-3.5-large"]

        if "exp2" in stages:
            key = os.environ.get("DEEPSEEK_API_KEY", "")
            r.add(bool(key), "DEEPSEEK_API_KEY",
                  "已设置" if key else "未设置", blocks=("exp2",))
            if key:
                pr = llm_util.probe(os.environ.get("DEEPSEEK_BASE_URL", ""), key,
                                    os.environ.get("LLM_MODEL", "deepseek-chat"), timeout=12)
                r.add(pr["ok"], "LLM 网关与模型",
                      f"{pr['base_url']} / {pr['model']}: {pr['detail'][:90]}", blocks=("exp2",))
                if pr["models"]:
                    r.add(True, "网关可用模型", ", ".join(pr["models"][:10]))
                if pr["note"]:
                    r.add(True, "模型名已自动纠正", pr["note"])
        if "exp1" in stages:
            # SD3.5-large 是 gated 仓库，没缓存就必须有 token 才下得来；已缓存时不再要求。
            r.add(bool(os.environ.get("HF_TOKEN")) or sd35_cached, "HF_TOKEN",
                  "已设置" if os.environ.get("HF_TOKEN")
                  else ("未设置，但 SD3.5 已缓存，可以跑" if sd35_cached
                        else "未设置（SD3.5 是 gated 仓库，下载需要它）"),
                  blocks=("exp1",))

    try:
        checks()
    except Exception:
        r.add(False, "preflight 内部错误",
              traceback.format_exc().strip().splitlines()[-1], blocks=stages)
    return emit()


if __name__ == "__main__":
    sys.exit(main())
