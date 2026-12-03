#!/usr/bin/env python3
"""EXP1 第一段：SD3.5 合成并逐图计时（单卡）。

生成参数与 HDIG/images.py 完全一致：SD3.5-large、768x768、40 步、guidance 5.0、fp16。
区别只有两点：只跑给定 dataset 的给定类，以及记录每张图的耗时。
"""
import argparse
import importlib.util
import json
import os
import sys
import time


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _summarize(entries, load_s, settings):
    """把逐图记录汇总成 timing_images.json。

    稳态均值排除每次运行的第一张：每次运行都要重新加载模型，第一张总在预热。
    这样续跑合并后的数字与一次跑完等价，成本表才能写「no extrapolation」。
    """
    first_of_run = {}
    for e in entries:
        first_of_run.setdefault(e.get("run", ""), e["file"])
    steady = [e["s"] for e in entries if e["file"] != first_of_run[e.get("run", "")]]
    all_s = [e["s"] for e in entries]
    pool = steady or all_s
    return {
        "model_load_s": load_s,
        "images": len(entries),
        "wall_s": sum(all_s),
        "s_per_image_median": sorted(pool)[len(pool) // 2] if pool else 0.0,
        "s_per_image_mean_steady": (sum(pool) / len(pool)) if pool else 0.0,
        "s_per_image_mean_all": (sum(all_s) / len(all_s)) if all_s else 0.0,
        "s_per_image_first": all_s[0] if all_s else 0.0,
        "per_image": entries,
        "per_image_s": all_s,
        "settings": settings or {},
    }


def main():
    # 必须早于 import diffusers：huggingface_hub 在 import 时就固定了 HF_ENDPOINT
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import llm_util
    llm_util.load_config_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--prompt-json", required=True)
    ap.add_argument("--classes", required=True, help="逗号分隔的类名")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--model-id", default="stabilityai/stable-diffusion-3.5-large")
    ap.add_argument("--no-offload", action="store_true")
    args = ap.parse_args()

    work = os.path.abspath(args.work_root)
    out_dir = os.path.join(work, "images", "pascal")
    os.makedirs(out_dir, exist_ok=True)

    wanted = [c.strip() for c in args.classes.split(",") if c.strip()]
    data = json.load(open(args.prompt_json, encoding="utf-8"))["pascal"]

    timing_path = os.path.join(work, "timing_images.json")
    prev, prev_load = [], 0.0
    if os.path.isfile(timing_path):
        try:
            doc = json.load(open(timing_path, encoding="utf-8"))
            prev = doc.get("per_image", [])
            prev_load = float(doc.get("model_load_s", 0.0))
        except Exception:
            prev, prev_load = [], 0.0
    tasks = []
    for name in wanted:
        prompts = data.get(name, [])[: args.per_class]
        for i, prompt in enumerate(prompts, 1):
            path = os.path.join(out_dir, f"{name}_{i}.png")
            if not os.path.isfile(path):
                tasks.append((prompt, path))
    if not tasks:
        print("没有新图要生成")
        # 沿用上一次的逐图耗时，不要用空结果把已有计时覆盖掉
        result = _summarize(prev, prev_load, None)
        json.dump(result, open(timing_path, "w", encoding="utf-8"), indent=2)
        print(f"沿用已有计时：{len(prev)} 张，稳态均值 "
              f"{result['s_per_image_mean_steady']:.2f}s/img")
        return
    if prev:
        print(f"续跑：已有 {len(prev)} 张计时，本次补 {len(tasks)} 张")

    import torch
    from diffusers import StableDiffusion3Pipeline

    token = os.environ.get("HF_TOKEN", "") or None
    if token:
        # SD3.5-large 是 gated 仓库：不显式带 token 会直接 401
        try:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)
        except Exception as e:
            print(f"HF 登录失败（继续尝试匿名下载）: {e}")
    t_load = time.perf_counter()
    pipe = StableDiffusion3Pipeline.from_pretrained(args.model_id, torch_dtype=torch.float16,
                                                    token=token)
    if args.no_offload:
        pipe = pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    load_s = time.perf_counter() - t_load
    print(f"模型加载 {load_s:.1f}s  待生成 {len(tasks)} 张  cpu_offload={not args.no_offload}")

    run_id = time.strftime("%Y%m%d-%H%M%S")
    entries = list(prev)
    t_all = time.perf_counter()
    for i, (prompt, path) in enumerate(tasks, 1):
        t0 = time.perf_counter()
        image = pipe(
            prompt=prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            height=args.size,
            width=args.size,
        ).images[0]
        image.save(path)
        dt = time.perf_counter() - t0
        entries.append({"file": os.path.basename(path), "s": round(dt, 4), "run": run_id})
        if i % 20 == 0 or i == len(tasks):
            batch = [e["s"] for e in entries if e["run"] == run_id]
            mean = sum(batch[1:]) / max(1, len(batch) - 1)
            print(f"  {i}/{len(tasks)}  本张 {dt:.2f}s  本次稳态均值 {mean:.2f}s/img")
        if i % 20 == 0:
            # 逐图计时立刻落盘：中途挂了也不丢已经花钱测出来的样本
            json.dump(_summarize(entries, load_s, None),
                      open(timing_path, "w", encoding="utf-8"), indent=2)

    total_s = time.perf_counter() - t_all
    # 续跑时模型会重新加载一次，但成本表只记一次加载，不重复计
    result = _summarize(entries, prev_load or load_s, {
        "model_id": args.model_id,
        "steps": args.steps,
        "guidance": args.guidance,
        "size": args.size,
        "cpu_offload": not args.no_offload,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        "runs": len({e["run"] for e in entries}),
        "wall_s_this_run": total_s,
    })
    json.dump(result, open(timing_path, "w", encoding="utf-8"), indent=2)
    print(f"写出 {timing_path}  中位 {result['s_per_image_median']:.2f}s/img  "
          f"覆盖 {result['images']} 张（{result['settings'].get('runs', 1)} 次运行）")


if __name__ == "__main__":
    main()
