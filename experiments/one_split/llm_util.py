#!/usr/bin/env python3
"""LLM 网关的小工具：探通、列模型、挑模型。

换网关时最容易出问题的两件事——base_url 该不该带 /v1、模型名到底叫什么——
都在这里处理掉，preflight 与 EXP2 共用。

只用标准库，任何环境下都能跑。
"""
import json
import urllib.error
import urllib.parse
import urllib.request


def load_config_env(path=None):
    """把 config.env 里的 KEY=VALUE 读进环境变量（已设置的不覆盖）。

    单独跑这个脚本时不会经过 run_all.sh，凭据只在 config.env 里，所以这里补上。
    """
    import os
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.env")
    loaded = {}
    if not path or not os.path.isfile(path):
        return loaded
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k:
            loaded[k] = v
            os.environ.setdefault(k, v)
    return loaded


def normalize_base_url(url):
    """OpenAI 兼容网关的 base_url 一般要带 /v1；用户常只给域名，这里补齐。"""
    url = (url or "").strip().rstrip("/")
    if not url:
        return "https://api.deepseek.com"
    parsed = urllib.parse.urlsplit(url)
    if parsed.path in ("", "/"):
        return url + "/v1"
    return url


def _get(url, api_key, timeout):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _post(url, api_key, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def list_models(base_url, api_key, timeout=15):
    """返回 (模型 id 列表, 错误信息)。拿不到列表时列表为空。"""
    base = normalize_base_url(base_url)
    try:
        data = _get(f"{base}/models", api_key, timeout)
        items = data.get("data", data if isinstance(data, list) else [])
        ids = [it.get("id") for it in items if isinstance(it, dict) and it.get("id")]
        return sorted(ids), None
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"


# 这些是专用模型（OCR / 视觉 / 向量 / 视频生成 …），拿来写 prompt 不合适
NON_TEXT_TOKENS = ("ocr", "vision", "asr", "embedding", "rerank", "t2i", "t2v", "i2v",
                   "-ev", "audio", "cogview", "wanx")


def _version_score(name):
    """把 V4.1 / 3.5 这类版本号抽出来比大小，抽不到就 0。"""
    import re
    found = re.findall(r"v?(\d+(?:\.\d+)?)", name.lower())
    return max((float(x) for x in found), default=0.0)


def rank_models(models, prefer="deepseek"):
    """通用文本模型排前面：先排除专用模型，再优先 prefer 系列，最后比版本号。"""
    def key(m):
        low = m.lower()
        bad = any(t in low for t in NON_TEXT_TOKENS)
        return (bad, 0 if prefer in low else 1, -_version_score(low), m.lower())
    return sorted(models, key=key)


def pick_model(available, requested, prefer="deepseek"):
    """优先用指定的模型；名字对不上时退到排名最高的通用文本模型。"""
    if requested and (not available or requested in available):
        return requested, None
    ranked = rank_models(available, prefer)
    if ranked:
        return ranked[0], f"指定的 {requested} 不在可用列表里，改用 {ranked[0]}"
    return requested, None


def chat_test(base_url, api_key, model, timeout=20):
    """发一条极短请求，确认 key / base_url / 模型名三者都对。"""
    base = normalize_base_url(base_url)
    payload = {"model": model, "messages": [{"role": "user", "content": "ping"}],
               "max_tokens": 8, "stream": False}
    try:
        data = _post(f"{base}/chat/completions", api_key, payload, timeout)
        msg = (data.get("choices") or [{}])[0].get("message", {})
        text = msg.get("content") or ""
        return True, f"模型 {model} 可用（回复 {text!r}）", len(text)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode()[:200]
        except Exception:
            pass
        if e.code in (401, 403):
            return False, f"HTTP {e.code} 鉴权失败：key 无效或没有带上（{body}）", 0
        return False, f"HTTP {e.code} {body}", 0
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", 0


SCAN_PROMPT = (
    "Please generate 3 realistic and accurate image description prompts for the category "
    "'potted plant' to be used with image generation models. Each prompt should be simple, "
    "focused on the category entity as the main subject, and in a numbered list format."
)


def scan_models(base_url, api_key, models, timeout=40):
    """按真实任务逐个体测：能不能返回可解析的编号列表，比只看模型名可靠。"""
    import re
    import time

    base = normalize_base_url(base_url)
    rows = []
    for m in models:
        # 不设 max_tokens：推理型模型会把预算全烧在 reasoning 上，限长了就只剩空 content，
        # 而 HDIG 真实调用时也不传 max_tokens，这里要跟它一致才有参考价值。
        payload = {"model": m, "messages": [{"role": "user", "content": SCAN_PROMPT}],
                   "stream": False}
        t0 = time.time()
        try:
            data = _post(f"{base}/chat/completions", api_key, payload, timeout)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = msg.get("content") or ""
            reason = msg.get("reasoning_content") or ""
            numbered = len(re.findall(r"^\s*\d+[\.\)]\s+", text, re.M))
            detail = f"reasoning {len(reason)} 字符" if reason else ""
            rows.append({"model": m, "ok": True, "chars": len(text), "numbered": numbered,
                         "sec": time.time() - t0, "detail": detail})
        except urllib.error.HTTPError as e:
            hint = "鉴权失败" if e.code in (401, 403) else ""
            rows.append({"model": m, "ok": False, "chars": 0, "numbered": 0,
                         "sec": time.time() - t0, "detail": f"HTTP {e.code} {hint}".strip()})
        except Exception as e:
            rows.append({"model": m, "ok": False, "chars": 0, "numbered": 0,
                         "sec": time.time() - t0, "detail": type(e).__name__})
    return rows


def probe(base_url, api_key, requested, timeout=15):
    """把上面几步串起来，给 preflight / 命令行用。"""
    base = normalize_base_url(base_url)
    out = {"base_url": base, "requested": requested, "models": [], "model": requested,
           "ok": False, "detail": "", "note": ""}
    if not api_key:
        out["detail"] = "没有 API key"
        return out

    models, err = list_models(base, api_key, timeout)
    out["models"] = models
    if models:
        ranked = rank_models(models)
        if requested in models:
            ranked = [requested] + [m for m in ranked if m != requested]
        out["note"] = "" if requested in models else f"指定的 {requested} 不在可用列表里"
        weak = None
        tried = 0
        for m in ranked:
            if tried >= 4:
                break
            tried += 1
            ok, detail, chars = chat_test(base, api_key, m, timeout)
            if ok and chars:
                out.update(model=m, ok=True, detail=detail)
                if out["note"]:
                    out["note"] += f"，改用 {m}"
                return out
            if ok and weak is None:
                weak = (m, detail)
        if weak:
            out.update(model=weak[0], ok=True,
                       detail=weak[1] + "（content 为空，可能只返回 reasoning）")
            if out["note"]:
                out["note"] += f"，改用 {weak[0]}"
        else:
            out["detail"] = f"列了 {len(models)} 个模型，候选都调不通"
        return out

    ok, detail, _ = chat_test(base, api_key, requested, timeout)
    out["ok"] = ok
    out["detail"] = detail if ok else f"列不出模型（{err}）；直接试 {requested}: {detail}"
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--config", default="", help="凭据文件，默认读同目录的 config.env")
    ap.add_argument("--timeout", type=float, default=20)
    ap.add_argument("--scan", type=int, default=0,
                    help="按真实任务体检前 N 个候选模型，打印字母表后退出")
    args = ap.parse_args()

    import os
    loaded = load_config_env(args.config or None)
    base = args.base_url or os.environ.get("DEEPSEEK_BASE_URL", "")
    key = args.api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    model = args.model or os.environ.get("LLM_MODEL", "deepseek-chat")

    if args.scan:
        models, err = list_models(base, key, args.timeout)
        if not models:
            print(f"列不出模型: {err}")
            return 1
        cands = rank_models([m for m in models if "deepseek" in m.lower()], "deepseek")[:args.scan]
        print(f"体检 {len(cands)} 个候选（按真实 prompt 生成任务）:")
        print(f"{'模型':<34}{'HTTP':<7}{'字符':<7}{'编号行':<7}{'耗时':<7}备注")
        print("-" * 84)
        rows = scan_models(base, key, cands, timeout=max(args.timeout, 30))
        for row in rows:
            print(f"{row['model']:<34}{'OK' if row['ok'] else 'FAIL':<7}{row['chars']:<7}"
                  f"{row['numbered']:<7}{row['sec']:<7.1f}{row['detail']}")
        print("-" * 84)
        good = [r for r in rows if r["ok"] and r["numbered"] >= 2]
        if good:
            best = good[0]          # rows 已按排名排好，取第一个可用的，不按耗时挑
            print(f"建议 LLM_MODEL={best['model']}（返回 {best['numbered']} 条编号 prompt，"
                  f"{best['sec']:.1f}s）")
        else:
            print("没有一个候选返回可解析的编号列表，需要换网关或改解析逻辑")
        return 0

    if not key:
        print(f"没有 API key（看了 {args.config or '同目录 config.env'}）；"
              f"在 config.env 里填 DEEPSEEK_API_KEY，或用 --api-key 传")
        return 2
    if loaded:
        print(f"凭据来源: {args.config or '同目录 config.env'}")

    r = probe(base, key, model, args.timeout)
    print(f"base_url : {r['base_url']}")
    print(f"模型     : {r['model']}")
    if r["models"]:
        print(f"可用模型 : {', '.join(r['models'])}")
    if r["note"]:
        print(f"提示     : {r['note']}")
    print(f"结果     : {'OK' if r['ok'] else 'FAIL'}  {r['detail']}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
