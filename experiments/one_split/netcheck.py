#!/usr/bin/env python3
"""跑实验前先看这台机器到底能连哪里。

数据集、SD3.5、pypi 分别在不同域名，谁也不保证同时通。这个脚本把需要的域名挨个探一遍，
把"哪条路走得通"直接打出来，省得在一个 2 GB 的下载上等到超时才发现不通。

会读 http_proxy / https_proxy / HTTP_PROXY / HTTPS_PROXY。
"""
import concurrent.futures
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROBES = [
    ("VOC2012 官方", "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar", 1024),
    ("VOC2012 镜像", "https://data.deepai.org/voc2012/VOCtrainval_11-May-2012.tar", 1024),
    ("HuggingFace", "https://huggingface.co/api/models/stabilityai/stable-diffusion-3.5-large", 256),
    ("HF 镜像", "https://hf-mirror.com/api/models/stabilityai/stable-diffusion-3.5-large", 256),
    ("PyPI", "https://pypi.org/simple/segment-anything/", 256),
    ("GitHub raw", "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/setup.py", 256),
    ("DeepSeek API", "https://api.deepseek.com/", 256),
]


def fetch(url, nbytes, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "syn4seg-netcheck/1"})
    req.add_header("Range", f"bytes=0-{nbytes - 1}")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(nbytes)
            return True, time.time() - t0, f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return True, time.time() - t0, f"HTTP {e.code}（能连上）"
    except Exception as e:
        return False, time.time() - t0, type(e).__name__


def dns(host, timeout=5):
    try:
        socket.setdefaulttimeout(timeout)
        socket.getaddrinfo(host, 443)
        return True
    except Exception:
        return False


def main():
    timeout = float(os.environ.get("NETCHECK_TIMEOUT", "20"))
    proxy = next((os.environ.get(k) for k in
                  ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY")
                  if os.environ.get(k)), "")
    print(f"代理: {proxy or '（未设置，直连）'}")
    print(f"单次超时: {timeout:.0f}s")
    print()

    def run(item):
        name, url, nbytes = item
        host = urllib.parse.urlsplit(url).hostname
        if not dns(host):
            return name, url, False, 0.0, "DNS 解析失败"
        return (name, url, *fetch(url, nbytes, timeout))

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PROBES)) as pool:
        results = list(pool.map(run, PROBES))

    width = max(len(r[0]) for r in results) + 2
    print(f"{'站点'.ljust(width)}{'结果':<8}{'耗时':<9}详情")
    print("-" * 90)
    for name, url, ok, sec, detail in results:
        mark = "OK" if ok else "FAIL"
        print(f"{name.ljust(width)}{mark:<8}{sec:<9.1f}{detail}")
    print("-" * 90)

    ok_map = {r[0]: r[2] for r in results}
    print()
    if ok_map.get("VOC2012 官方") or ok_map.get("VOC2012 镜像"):
        print("PASCAL 数据: 可以直接下 -> ./prepare_pascal.py --data-root <DATA_ROOT> "
              "--val-list <repo>/APE/lists/pascal/val.txt --download")
    else:
        print("PASCAL 数据: 这台机器下不动。在能下的机器上下好 VOCtrainval_11-May-2012.tar，")
        print("            拷过来后在 config.env 写 VOC_TAR=<路径>，再 ./run_all.sh data")
    if ok_map.get("HuggingFace") or ok_map.get("HF 镜像"):
        print("SD3.5 / CLIP: 首次运行会自动下载（约 20 GB）。")
        if not ok_map.get("HuggingFace"):
            print("             HF 主站不通，需要设 HF_ENDPOINT=https://hf-mirror.com")
    else:
        print("SD3.5 / CLIP: 两个 HF 站点都不通，20 GB 权重下不来，EXP1/EXP2 无法在本机跑。")
    if not ok_map.get("PyPI"):
        print("PyPI: 不通，pip 装不了新包；缺的依赖只能拷源码装。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
