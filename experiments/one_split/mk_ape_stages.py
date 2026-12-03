#!/usr/bin/env python3
"""生成 APE/enhance_mask.py 的插桩副本，以及本次实验专用的两个 yaml。

插桩只做三件事，全部按唯一锚点字符串替换，锚点不匹配就直接失败而不是静默改错：
  1. APF/APR 阈值与 beta 改为从 config 读（缺省仍是原来的 0.6 / 0.6 / 0.5，行为不变）
  2. 把 M0 / M1 / M2 三个阶段落盘成 npy（只有 stage_dump_dir 非空时才生效）
  3. 分别累计「VP 推理」与「APF+APR 后处理」的耗时，写到 timing_json
原文件不改动。
"""
import argparse
import os
import sys

import yaml

HELPER = '''
import json as _stage_json
import time as _stage_time

_STAGE = {"dir": "", "timing": "",
          "time": {"adapt_s": 0.0, "infer_s": 0.0, "post_s": 0.0, "images": 0}}


def _stage_out(name):
    if not _STAGE["dir"]:
        return ""
    d = os.path.join(_STAGE["dir"], name)
    os.makedirs(d, exist_ok=True)
    return d


def _stage_dump(name, fname, tensor):
    d = _stage_out(name)
    if not d:
        return
    stem = os.path.splitext(os.path.basename(fname))[0]
    np.save(os.path.join(d, stem + ".npy"),
            tensor.detach().cpu().numpy().astype(np.uint8))


def _stage_flush():
    if not _STAGE["timing"]:
        return
    os.makedirs(os.path.dirname(_STAGE["timing"]) or ".", exist_ok=True)
    with open(_STAGE["timing"], "w", encoding="utf-8") as f:
        _stage_json.dump(_STAGE["time"], f, indent=2)
'''

PATCHES = [
    (
        "import numpy as np\n",
        "import numpy as np\n" + HELPER,
    ),
    (
        "        # ============ 后处理参数 ============\n"
        "        cosine_threshold = 0.6      # λ_c: APF 阈值\n"
        "        reassign_threshold = 0.6    # λ_c: APR 阈值\n"
        "        beta = 0.7                  # 融合参数：控制全局和局部原型的权重\n",
        "        # ============ 后处理参数 ============\n"
        '        _STAGE["dir"] = str(getattr(args, "stage_dump_dir", "") or "")\n'
        '        _STAGE["timing"] = str(getattr(args, "timing_json", "") or "")\n'
        '        cosine_threshold = float(getattr(args, "cosine_threshold", 0.6))\n'
        '        reassign_threshold = float(getattr(args, "reassign_threshold", 0.6))\n'
        '        beta = float(getattr(args, "beta", 0.7))\n',
    ),
    (
        "        ckpt = torch.load(ckpt_path, map_location='cpu')\n",
        "        try:\n"
        "            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)\n"
        "        except TypeError:\n"
        "            ckpt = torch.load(ckpt_path, map_location='cpu')\n",
    ),
    (
        "                feats_multi = model_real.extract_features(img)\n",
        "                _t0 = _stage_time.perf_counter()\n"
        "                feats_multi = model_real.extract_features(img)\n",
    ),
    (
        "                preds = probas.argmax(2).squeeze(1)  # [B, H, W]\n",
        "                preds = probas.argmax(2).squeeze(1)  # [B, H, W]\n"
        '                _STAGE["time"]["infer_s"] += _stage_time.perf_counter() - _t0\n'
        '                _STAGE["time"]["images"] += int(preds.shape[0])\n'
        "                _t0 = _stage_time.perf_counter()\n",
    ),
    (
        "                    current_pred = preds[i_img].clone()  # [H, W]\n",
        "                    current_pred = preds[i_img].clone()  # [H, W]\n"
        '                    _stage_dump("M0", fname[i_img], current_pred)\n',
    ),
    (
        "                    # mask_2 = current_pred.cpu().numpy().astype(np.uint8)\n",
        '                    _stage_dump("M1", fname[i_img], current_pred)\n'
        "                    # mask_2 = current_pred.cpu().numpy().astype(np.uint8)\n",
    ),
    (
        "                    preds[i_img] = current_pred\n",
        '                    _stage_dump("M2", fname[i_img], current_pred)\n'
        '                    _STAGE["time"]["post_s"] += _stage_time.perf_counter() - _t0\n'
        "                    _t0 = _stage_time.perf_counter()\n"
        "                    preds[i_img] = current_pred\n",
    ),
    (
        '        print(f"[proc {rank}] Inference finished; saved to {save_dir}")\n',
        "        _stage_flush()\n"
        '        print(f"[proc {rank}] Inference finished; saved to {save_dir}")\n',
    ),
    (
        "    classifier, raw_features_s = validate(args=args, val_loader=val_loader, model=model,\n",
        "    _t_adapt = _stage_time.perf_counter()\n"
        "    classifier, raw_features_s = validate(args=args, val_loader=val_loader, model=model,\n",
    ),
    (
        "                                         device=device)\n"
        '    print(f"[proc {rank}] validate done.")\n',
        "                                         device=device)\n"
        '    _STAGE["time"]["adapt_s"] += _stage_time.perf_counter() - _t_adapt\n'
        '    print(f"[proc {rank}] validate done.")\n',
    ),
]

YAML_KEYS = {
    "stage_dump_dir": "",
    "timing_json": "",
    "cosine_threshold": 0.6,
    "reassign_threshold": 0.6,
    "beta": 0.7,
    "filter_infer_by_split": True,
}


def patch(src_path, dst_path):
    src = open(src_path, encoding="utf-8").read()
    for old, new in PATCHES:
        n = src.count(old)
        if n != 1:
            sys.exit(f"锚点匹配 {n} 次（应为 1 次），放弃打补丁:\n{old[:120]}")
        src = src.replace(old, new)
    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(src)
    return dst_path


def make_yaml(template, dst, overrides):
    # load_cfg_from_cfg_file 要求两层字典（外层是 DATA/MODEL/EVALUATION/CLASSIFIER），
    # 拍平成一层会在 cfg_from_file[key].items() 处崩成 AttributeError。
    cfg = yaml.safe_load(open(template, encoding="utf-8"))
    eval_sec = cfg.setdefault("EVALUATION", {})
    for k, v in YAML_KEYS.items():
        eval_sec.setdefault(k, v)
    for k, v in overrides.items():
        placed = False
        for block in cfg.values():
            if isinstance(block, dict) and k in block:
                block[k] = v
                placed = True
        if not placed:
            eval_sec[k] = v
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--vp-ckpt-dir", required=True)
    ap.add_argument("--vp-ckpt-name", default="best")
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--lambda-c", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.7)
    ap.add_argument("--synth-infer-dir", required=True)
    ap.add_argument("--real-infer-dir", required=True)
    args = ap.parse_args()

    repo = os.path.abspath(args.repo_root)
    work = os.path.abspath(args.work_root)
    ape = os.path.join(repo, "APE")

    patched = patch(os.path.join(ape, "enhance_mask.py"),
                    os.path.join(ape, "_enhance_mask_stages.py"))
    print("已生成", patched)

    common = {
        "data_root": os.path.abspath(args.data_root),
        "split": args.split,
        "shot": args.shot,
        "gpus": [0],
        "ckpt_path": os.path.abspath(args.vp_ckpt_dir),
        "ckpt_used": args.vp_ckpt_name,
        "cosine_threshold": args.lambda_c,
        "reassign_threshold": args.lambda_c,
        "beta": args.beta,
    }

    template = os.path.join(ape, "config", "enhance_mask_pascal.yaml")
    cfg_dir = os.path.join(ape, "config")
    synth = dict(common)
    synth.update({
        "infer_dir": os.path.abspath(args.synth_infer_dir),
        "save_dir": os.path.join(work, "masks_synth"),
        "stage_dump_dir": "",
        "timing_json": os.path.join(work, "timing_synth.json"),
        "filter_infer_by_split": True,
    })
    real = dict(common)
    real.update({
        "infer_dir": os.path.abspath(args.real_infer_dir),
        "save_dir": os.path.join(work, "masks_real"),
        "stage_dump_dir": os.path.join(work, "stages"),
        "timing_json": os.path.join(work, "timing_real.json"),
        "filter_infer_by_split": False,
    })

    print("已生成", make_yaml(template, os.path.join(cfg_dir, "_exp_synth.yaml"), synth))
    print("已生成", make_yaml(template, os.path.join(cfg_dir, "_exp_real.yaml"), real))


if __name__ == "__main__":
    main()
