#!/usr/bin/env python3
"""HuggingFace 下载源的小工具。

两个坑：

1. `HDIG/prompts.py` 和 `HDIG/images.py` 在模块开头就把 `HF_ENDPOINT` 写死成
   `https://hf-mirror.com`，会盖掉你在 `config.env` 里设的值。这里在加载模块时
   把那一行改写成你指定的源（磁盘上的 HDIG 文件不动）。
2. 换源必须在 `huggingface_hub` 第一次被 import 之前生效，否则改环境变量没用，
   所以改写发生在 exec 之前。
"""
import os
import re
import sys
import types

_HF_ENDPOINT_RE = re.compile(
    r'os\.environ\[\s*["\']HF_ENDPOINT["\']\s*\]\s*=\s*["\'][^"\']*["\']')

REPOS = (
    ("openai/clip-vit-large-patch14", "config.json"),
    ("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", "config.json"),
    ("stabilityai/stable-diffusion-3.5-large", "model_index.json"),
)

ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")


def load_module_with_endpoint(path, name, endpoint=""):
    """按需改写 HF_ENDPOINT 之后加载模块；endpoint 为空时保持原样。"""
    src = open(path, encoding="utf-8").read()
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
        src, n = _HF_ENDPOINT_RE.subn(f'os.environ["HF_ENDPOINT"] = {endpoint!r}', src)
        if n == 0:
            print(f"注意: {os.path.basename(path)} 里没有写死的 HF_ENDPOINT，"
                  f"沿用环境变量 {endpoint}")
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def probe_url(url, nbytes=256, timeout=20, token=""):
    """取文件开头一小段，判断这个源能不能真的下到这个文件。

    401/403 不能算通过：gated 仓库（SD3.5）没带 token 就是这个码，
    真去下载时一样会失败。
    """
    import urllib.error
    import urllib.request

    headers = {"User-Agent": "syn4seg-hfcheck/1", "Range": f"bytes=0-{nbytes - 1}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(nbytes)
            return True, f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return False, f"HTTP {e.code}（需要 token 或无权限）"
        if e.code == 404:
            return False, "HTTP 404（仓库或文件不存在）"
        return e.code < 500, f"HTTP {e.code}"
    except Exception as e:
        return False, type(e).__name__


def resolve_url(endpoint, repo, filename):
    return f"{endpoint.rstrip('/')}/{repo}/resolve/main/{filename}"


def whoami(token, endpoint="https://huggingface.co", timeout=15):
    """这个 token 属于哪个账号。

    403 最常见的原因不是 token 无效，而是 token 属于 A 账号、在模型页点同意的是 B 账号。
    """
    import json
    import urllib.request

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/whoami-v2",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "syn4seg-hfcheck/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
        return d.get("name") or d.get("fullname") or ""
    except Exception:
        return ""


def probe_endpoints(repos=REPOS, endpoints=ENDPOINTS, timeout=20, with_token=False):
    """并发探一遍，返回 {endpoint: [(repo, ok, detail), ...]}。

    并发是为了别在不通的源上串行等 N 倍超时；DNS 卡住时靠 future 的 timeout 兜住。
    """
    import concurrent.futures

    token = os.environ.get("HF_TOKEN", "")
    out = {ep: [] for ep in endpoints}
    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, len(endpoints) * len(repos))) as pool:
        for ep in endpoints:
            for repo, filename in repos:
                extra = f"?token={token}" if (with_token and token) else ""
                url = resolve_url(ep, repo, filename) + extra
                jobs[pool.submit(probe_url, url, 256, timeout, token if with_token else "")] = (ep, repo)
        for fut, (ep, repo) in jobs.items():
            try:
                ok, detail = fut.result(timeout=timeout + 5)
            except Exception:
                ok, detail = False, "超时"
            out[ep].append((repo, ok, detail))
    for ep in out:
        out[ep].sort(key=lambda r: r[0])
    return out


def main():
    import argparse
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import llm_util

    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=20)
    ap.add_argument("--endpoint", action="append", default=[],
                    help="只探指定的源，可给多次")
    ap.add_argument("--no-token", action="store_true", help="不发送 HF_TOKEN")
    args = ap.parse_args()

    loaded = llm_util.load_config_env()
    token = "" if args.no_token else os.environ.get("HF_TOKEN", "")
    proxy = next((os.environ.get(k) for k in
                  ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY")
                  if os.environ.get(k)), "")
    print(f"代理: {proxy or '（未设置，直连）'}")
    print(f"HF_HOME: {os.environ.get('HF_HOME', '（默认 ~/.cache/huggingface）')}")
    src = "config.env" if loaded else "环境变量"
    print(f"HF_TOKEN: {'已带上（来自 ' + src + '）' if token else '未设置'}")
    print()

    results = probe_endpoints(endpoints=args.endpoint or ENDPOINTS,
                              timeout=args.timeout, with_token=bool(token))
    width = max(len(r[0]) for rows in results.values() for r in rows) + 2
    for ep, rows in results.items():
        print(ep)
        for repo, ok, detail in rows:
            print(f"  {repo.ljust(width)}{'OK' if ok else 'FAIL':<6}{detail}")
        print()

    print("-" * 60)
    usable = [ep for ep, rows in results.items() if all(r[1] for r in rows)]
    gated_only = [ep for ep, rows in results.items()
                  if not all(r[1] for r in rows)
                  and all(ok for repo, ok, _ in rows if "stable-diffusion" not in repo)]
    if usable:
        print(f"可用的源: {', '.join(usable)}")
        print(f"在 config.env 里写 HF_ENDPOINT={usable[0]}")
    elif gated_only:
        rows = results[gated_only[0]]
        gated_repo = next(r for r in rows if "stable-diffusion" in r[0])
        detail = gated_repo[2]
        print(f"CLIP 都能下，只有 SD3.5 拿不到（{gated_only[0]}）：{detail}")
        print()
        if "403" in detail:
            print("403 说明 token 本身有效，但该账号没有这个 gated 仓库的访问权——")
            print("换镜像没用（两个源都 403），这是账号级的限制。要做的是：")
        else:
            print("401 说明没带上 token，或者 token 已失效。要做的是：")
        who = whoami(token) if token else ""
        if who:
            print(f"  1) 用账号 {who} 打开下面的页面（就是当前这个 token 的账号）")
        elif token:
            print("  1) 没能确认这个 token 属于哪个账号（可能已失效），直接打开下面的页面，"
                  "确认登录的是同一账号")
        else:
            print("  1) 先在 config.env 里填 HF_TOKEN，再打开下面的页面")
        print(f"     https://huggingface.co/{gated_repo[0]}")
        print("  2) 点 'Agree and access repository' 接受社区协议（一般秒批）")
        print("  3) 回来重跑 ./run_all.sh hfcheck 确认变成 206")
        print("  若 token 是 fine-grained 类型，还要勾上 \"Read access to contents of all "
              "public gated repos you can access\"，否则照样 403")
        if who:
            print(f"  提示: 若页面显示的登录账号不是 {who}，换成它的 token 也一样能过。")
        print()
        print("期间 EXP2（prompt）与 EXP3（真实图逐阶段质量）都不依赖 SD3.5，可以先跑完。")
    else:
        partial = [ep for ep, rows in results.items() if any(r[1] for r in rows)]
        print(f"没有源能下全部仓库。部分可用: {', '.join(partial) if partial else '无'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
