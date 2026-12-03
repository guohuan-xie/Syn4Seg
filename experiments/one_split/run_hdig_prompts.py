#!/usr/bin/env python3
"""EXP2（R1-4）：只为本 split 的 novel 类生成 prompt，并统计 prompt bank 的多样性。

复用 HDIG/prompts.py，不改动它：PromptGenerator / DiversityFilter 原样使用，
HDIGPipeline 因为 __init__ 里把 device 写死成 cuda:5 且会遍历 coco+pascal 全类，
这里绕开它的 __init__，只装配需要的字段，然后调用原来的 run()。
"""
import argparse
import importlib.util
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_env  # noqa: E402
import llm_util  # noqa: E402


def ensure_openai():
    """没有装 openai 时，用一个只依赖标准库的兼容实现顶上。

    HDIG/prompts.py 只用到 OpenAI(...).chat.completions.create(...) 和
    response.choices[0].message.content，这里按这个接口实现。
    """
    try:
        import openai
        if hasattr(openai, "OpenAI"):
            return f"openai-sdk {getattr(openai, '__version__', '')}".strip()
    except Exception:
        pass

    import json as _json
    import types
    import urllib.error
    import urllib.request

    class _Message:
        def __init__(self, content):
            self.content = content

    class _Choice:
        def __init__(self, content):
            self.message = _Message(content)

    class _Response:
        def __init__(self, payload):
            self.payload = payload
            self.choices = [_Choice(payload["choices"][0]["message"]["content"])]

    class _Completions:
        def __init__(self, api_key, base_url):
            self.api_key = api_key
            self.base_url = (base_url or "https://api.deepseek.com").rstrip("/")

        def create(self, model, messages, stream=False, timeout=30, **kwargs):
            body = _json.dumps({"model": model, "messages": messages,
                                "stream": bool(stream)}).encode()
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=body, method="POST",
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _Response(_json.loads(resp.read().decode()))

    class _Chat:
        def __init__(self, api_key, base_url):
            self.completions = _Completions(api_key, base_url)

    class _OpenAI:
        def __init__(self, api_key=None, base_url=None, **kwargs):
            self.chat = _Chat(api_key, base_url)

    import importlib.machinery

    # 先让 transformers 自己把可用性探测做完（它会 find_spec("openai")），
    # 之后再塞假 openai，免得它误判成"装了 openai"而去走别的分支。
    try:
        import transformers  # noqa: F401
    except Exception:
        pass

    stub = types.ModuleType("openai")
    stub.OpenAI = _OpenAI
    # 必须给个真的 __spec__：transformers 会 importlib.util.find_spec("openai")，
    # 模块在 sys.modules 里而 __spec__ 是 None 时，这一步直接抛 ValueError。
    stub.__spec__ = importlib.machinery.ModuleSpec("openai", loader=None)
    stub.__version__ = "1.0.0"
    stub.__path__ = []
    sys.modules["openai"] = stub
    return "stdlib-fallback"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def summarize_stats(stats, elapsed):
    """把计数器变成一行能看的文字。"""
    mins = max(elapsed, 1e-9) / 60.0
    batches = stats["batches"]
    accepted = stats["accepted"]
    calls = stats["calls"]
    rate = accepted / batches if batches else 0.0
    return (f"请求 {calls} 次 / 过滤 {batches} 批 / 收下 {accepted} 条"
            f"（每批接受率 {100 * rate:.0f}%，{accepted / mins:.1f} 条/分钟）")


def instrument(pipe, interval=60.0):
    """给 pipeline 打上请求数与接受数计数，定期打到日志。

    HDIG 自带的进度条只按「被接受的条数」推进，被拒掉多少完全看不见——
    λ_p 设得紧时看起来就是卡住不动。返回一个 stop() 用来收尾。
    """
    import threading

    stats = {"calls": 0, "batches": 0, "accepted": 0}
    start = time.time()
    gen, flt = pipe.generator, pipe.filter
    raw_generate, raw_filter = gen.generate, flt.filter_prompts

    def generate(*a, **k):
        stats["calls"] += 1
        return raw_generate(*a, **k)

    def filter_prompts(prompts, existing):
        out = raw_filter(prompts, existing)
        stats["batches"] += 1
        stats["accepted"] += len(out[0])
        return out

    gen.generate = generate
    flt.filter_prompts = filter_prompts

    done = threading.Event()

    def loop():
        while not done.wait(interval):
            print(f"[{int(time.time() - start)}s] {summarize_stats(stats, time.time() - start)}",
                  flush=True)

    threading.Thread(target=loop, daemon=True).start()

    def stop():
        done.set()
        print(f"EXP2 结束: {summarize_stats(stats, time.time() - start)}", flush=True)
        return stats

    return stop


def bank_stats(filter_obj, prompts):
    import torch
    if len(prompts) < 2:
        return None
    emb = filter_obj.compute_embeddings(prompts).float()
    emb = torch.nn.functional.normalize(emb, dim=1)
    sim = emb @ emb.t()
    n = sim.size(0)
    off = sim.masked_select(~torch.eye(n, dtype=torch.bool, device=sim.device))
    return {
        "n": n,
        "max_pairwise_cosine": float(off.max()),
        "mean_pairwise_cosine": float(off.mean()),
    }


def main():
    llm_util.load_config_env()      # 单独跑时凭据只在 config.env 里
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--lambda-p", type=float, default=0.85,
                    help="与 HDIG/prompts.py 里的 similarity_threshold 保持一致")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sample-per-class", type=int, default=10)
    ap.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", ""))
    ap.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", ""),
                    help="HF 下载源；留空沿用 HDIG 里写死的镜像")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "deepseek-chat"),
                    help="LLM 模型名；名字对不上会自动退到网关上的 deepseek 模型")
    ap.add_argument("--reuse-bank", default="",
                    help="不调 LLM，直接用这个 json 里的 prompt bank 做统计（例如论文当初那份）")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo_root)
    work = os.path.abspath(args.work_root)
    hdig = os.path.join(repo, "HDIG")

    out_dir = os.path.join(work, "prompts")
    os.makedirs(out_dir, exist_ok=True)

    client_kind = ensure_openai()
    print(f"LLM 客户端: {client_kind}")
    endpoint = args.hf_endpoint or os.environ.get("HF_ENDPOINT", "")
    if endpoint:
        print(f"HF 源: {endpoint}")
    mod = hf_env.load_module_with_endpoint(os.path.join(hdig, "prompts.py"),
                                           "hdig_prompts", endpoint)
    classes_path = os.path.join(hdig, "classes.py")
    names = load_module(classes_path, "hdig_classes").classId2className

    novel_ids = list(range(16, 21))
    selected = {cid: names["pascal"][cid] for cid in novel_ids}

    cfg = mod.Config()
    cfg.device = args.device
    cfg.dtype = mod.torch.float16
    cfg.similarity_threshold = args.lambda_p
    cfg.output_dir = out_dir
    cfg.classes_file_path = classes_path
    cfg.targets = {"pascal": args.per_class, "coco": 0}
    if args.base_url:
        cfg.base_url = args.base_url
    cfg.base_url = llm_util.normalize_base_url(cfg.base_url)

    if not cfg.api_key:
        sys.exit("DEEPSEEK_API_KEY 未设置")

    if args.reuse_bank:
        # 复用已有 bank 时根本不调 LLM，没必要去探网关（网关慢会白等 15 秒）
        cfg.model_name = args.model
    else:
        models, err = llm_util.list_models(cfg.base_url, cfg.api_key, timeout=15)
        if models:
            print(f"网关可用模型: {', '.join(models)}")
        else:
            print(f"列不出模型列表（{err}），直接用 {args.model}")
        model, note = llm_util.pick_model(models, args.model)
        if note:
            print(f"注意: {note}")
        cfg.model_name = model
    print(f"使用模型: {cfg.model_name} @ {cfg.base_url}")

    pipe = mod.HDIGPipeline.__new__(mod.HDIGPipeline)
    pipe.config = cfg
    pipe.classes = {"pascal": selected}
    pipe.generator = mod.PromptGenerator(cfg)
    pipe.filter = mod.DiversityFilter(cfg)
    pipe.output_path = os.path.join(cfg.output_dir, cfg.output_filename)
    pipe.data = pipe._load_data()
    pipe.embedding_cache = {}

    print(f"lambda_p={args.lambda_p}  per_class={args.per_class}  classes={selected}")
    if args.reuse_bank:
        # 分析已有 bank（比如论文当初跑出来的那份）：不再调用 LLM，只重算统计，
        # 表里有代表性例子的同时还能立刻看出它当时的多样性水平。
        src = os.path.abspath(args.reuse_bank)
        bank = json.load(open(src, encoding="utf-8"))
        have = bank.get("pascal", {})
        if not pipe.output_path.endswith(".json"):
            pipe.output_path = os.path.join(out_dir, "generated_prompts.json")
        pipe.data = {"pascal": {selected[cid]: list(have.get(selected[cid], []))
                                for cid in novel_ids}}
        json.dump(pipe.data, open(pipe.output_path, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)
        print(f"复用已有 bank: {src}")
        print("  每类条数: " + ", ".join(f"{k}={len(v)}" for k, v in pipe.data["pascal"].items()))
        call_stats = {"calls": 0, "batches": 0,
                      "accepted": sum(len(v) for v in pipe.data["pascal"].values()),
                      "reused_from": src}
    else:
        stop_stats = instrument(pipe)
        try:
            pipe.run()
        finally:
            call_stats = stop_stats()
    json.dump(call_stats, open(os.path.join(out_dir, "exp2_call_stats.json"), "w"), indent=2)

    data = json.load(open(pipe.output_path, encoding="utf-8"))
    samples, stats = {}, {}
    for cid in novel_ids:
        name = selected[cid]
        prompts = data.get("pascal", {}).get(name, [])
        stats[name] = bank_stats(pipe.filter, prompts)
        if prompts:
            step = max(1, len(prompts) // args.sample_per_class)
            samples[name] = prompts[::step][: args.sample_per_class]
        else:
            samples[name] = []

    result = {
        "config": {
            "split": args.split,
            "per_class": args.per_class,
            "lambda_p": args.lambda_p,
            "device": args.device,
            # 复用已有 bank 时，这份 bank 不是用 lambda_p 现场过滤出来的，
            # 表注里不能再声称「按 lambda_p 接受」，否则就是编的
            "reused_from": args.reuse_bank,
        },
        "novel_classes": {str(k): v for k, v in selected.items()},
        "counts": {k: len(v) for k, v in samples.items()},
        "stats": stats,
        "samples": samples,
    }
    out = os.path.join(work, "exp2_prompts.json")
    json.dump(result, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("写出", out)
    for name, st in stats.items():
        if st:
            print(f"  {name:12s} n={st['n']:4d}  max cos={st['max_pairwise_cosine']:.3f}  "
                  f"mean cos={st['mean_pairwise_cosine']:.3f}")


if __name__ == "__main__":
    main()
