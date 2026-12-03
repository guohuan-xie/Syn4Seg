#!/usr/bin/env python3
"""EXP3（R1 Summary）：在带 GT 的真实图上，统计 M0 -> M1 -> M2 -> M3 的逐阶段掩码质量。

M0/M1/M2 来自插桩后的 APE（npy，417x417，split 标签空间，未做 LUT），
M3 来自 SABR 输出的 PNG（已做 LUT、已缩放回原图尺寸）。
GT 用 PASCAL 的 SegmentationClassAug。
说明：APF/APR/SABR 在论文流程里作用在合成图上，那里没有 GT；这里把同样的算子
作用在有 GT 的真实图上，只是为了量化每个阶段把掩码改好还是改坏。
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

IGNORE = 255
BG = 0


NOVEL_IDS = {0: list(range(1, 6)), 1: list(range(6, 11)),
             2: list(range(11, 16)), 3: list(range(16, 21))}


def build_pascal_lut(split):
    """内部标签空间 -> VOC 原始 id；split 3 是恒等映射。"""
    if split not in NOVEL_IDS:
        raise ValueError(f"只支持 Pascal split 0-3，收到 {split}")
    lut = np.arange(256, dtype=np.uint8)
    lut[0] = 0
    lut[IGNORE] = IGNORE
    if split == 0:
        lut[1:16] = np.arange(6, 21, dtype=np.uint8)
        lut[16:21] = np.arange(1, 6, dtype=np.uint8)
    elif split == 1:
        lut[6:16] = np.arange(11, 21, dtype=np.uint8)
        lut[16:21] = np.arange(6, 11, dtype=np.uint8)
    elif split == 2:
        lut[11:16] = np.arange(16, 21, dtype=np.uint8)
        lut[16:21] = np.arange(11, 16, dtype=np.uint8)
    return lut


def resize_nearest(arr, hw):
    if arr.shape[:2] == hw:
        return arr
    return np.array(Image.fromarray(arr.astype(np.uint8)).resize((hw[1], hw[0]), Image.NEAREST),
                    dtype=np.uint8)


def load_pred(path, lut, hw, apply_lut):
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.uint8)
    else:
        arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    if apply_lut:
        arr = lut[arr]
    return resize_nearest(arr, hw)


def iou_accumulate(pred, gt, num_classes, tp, fp, fn, novel):
    valid = (gt != IGNORE) & (pred != IGNORE)
    p, g = pred[valid], gt[valid]
    for c in range(1, num_classes):
        pc, gc = (p == c), (g == c)
        tp[c] += np.count_nonzero(pc & gc)
        fp[c] += np.count_nonzero(pc & ~gc)
        fn[c] += np.count_nonzero(~pc & gc)


def summarize(tp, fp, fn, base_ids, novel_ids):
    def miou(ids):
        vals = []
        for c in ids:
            denom = tp[c] + fp[c] + fn[c]
            if denom > 0:
                vals.append(tp[c] / denom)
        return float(np.mean(vals)) if vals else 0.0

    base = miou(base_ids)
    novel = miou(novel_ids)
    mean = miou(list(base_ids) + list(novel_ids))
    harm = 2 * base * novel / (base + novel) if (base + novel) > 0 else 0.0
    return {"base": 100 * base, "novel": 100 * novel, "mean": 100 * mean, "harmonic": 100 * harm}


def novel_pr(pred, gt, novel_ids):
    valid = (gt != IGNORE) & (pred != IGNORE)
    pn = np.isin(pred, novel_ids) & valid
    gn = np.isin(gt, novel_ids) & valid
    tp = np.count_nonzero(pn & gn)
    return tp, np.count_nonzero(pn), np.count_nonzero(gn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--num-classes", type=int, default=21)
    ap.add_argument("--stages-dir", default="", help="默认 <work>/stages")
    ap.add_argument("--m3-dir", default="", help="默认 <work>/masks_real_m3")
    args = ap.parse_args()

    work = os.path.abspath(args.work_root)
    data = os.path.abspath(args.data_root)
    stages_dir = os.path.abspath(args.stages_dir or os.path.join(work, "stages"))
    m3_dir = os.path.abspath(args.m3_dir or os.path.join(work, "masks_real_m3"))
    gt_dir = os.path.join(data, "SegmentationClassAug")

    lut = build_pascal_lut(args.split)
    novel_ids = NOVEL_IDS[args.split]
    base_ids = [c for c in range(1, args.num_classes) if c not in novel_ids]

    m0_dir = os.path.join(stages_dir, "M0")
    if not os.path.isdir(m0_dir):
        sys.exit(f"找不到 {m0_dir}")

    stems = sorted(f[:-4] for f in os.listdir(m0_dir) if f.endswith(".npy"))
    if not stems:
        sys.exit(f"{m0_dir} 为空")

    stages = ["M0", "M1", "M2", "M3"]
    tp = {s: np.zeros(args.num_classes, dtype=np.int64) for s in stages}
    fp = {s: np.zeros(args.num_classes, dtype=np.int64) for s in stages}
    fn = {s: np.zeros(args.num_classes, dtype=np.int64) for s in stages}
    pr = {s: np.zeros(3, dtype=np.int64) for s in stages}
    changed = {f"{a}->{b}": [] for a, b in zip(stages, stages[1:])}
    used, skipped = [], []

    for stem in stems:
        gt_path = os.path.join(gt_dir, stem + ".png")
        m3_path = os.path.join(m3_dir, stem + ".png")
        if not os.path.isfile(gt_path) or not os.path.isfile(m3_path):
            skipped.append(stem)
            continue
        gt = np.array(Image.open(gt_path).convert("L"), dtype=np.uint8)
        hw = gt.shape[:2]

        preds = {}
        for s in stages[:3]:
            p = os.path.join(stages_dir, s, stem + ".npy")
            if not os.path.isfile(p):
                break
            preds[s] = load_pred(p, lut, hw, apply_lut=True)
        if "M2" not in preds:
            skipped.append(stem)
            continue
        preds["M3"] = load_pred(m3_path, lut, hw, apply_lut=False)

        for s in stages:
            iou_accumulate(preds[s], gt, args.num_classes, tp[s], fp[s], fn[s], novel_ids)
            t, pn, gn = novel_pr(preds[s], gt, novel_ids)
            pr[s] += np.array([t, pn, gn], dtype=np.int64)

        valid = gt != IGNORE
        for a, b in zip(stages, stages[1:]):
            changed[f"{a}->{b}"].append(float(np.mean(preds[a][valid] != preds[b][valid])))
        used.append(stem)

    if not used:
        sys.exit("没有一张图同时具备 GT、M0-M2 与 M3")

    result = {
        "config": {
            "split": args.split,
            "images": len(used),
            "skipped": len(skipped),
            "stages_dir": stages_dir,
            "m3_dir": m3_dir,
        },
        "mIoU": {s: summarize(tp[s], fp[s], fn[s], base_ids, novel_ids) for s in stages},
        "novel_precision_recall": {
            s: {
                "precision": float(pr[s][0] / pr[s][1]) if pr[s][1] else 0.0,
                "recall": float(pr[s][0] / pr[s][2]) if pr[s][2] else 0.0,
                "pred_novel_px": int(pr[s][1]),
                "gt_novel_px": int(pr[s][2]),
            }
            for s in stages
        },
        "changed_pixel_ratio": {k: float(np.mean(v)) for k, v in changed.items()},
        "per_image_changed_ratio": {k: v for k, v in changed.items()},
    }
    out = os.path.join(work, "exp3_stage_quality.json")
    json.dump(result, open(out, "w", encoding="utf-8"), indent=2)
    print("写出", out)

    print(f"\n真实图 {len(used)} 张（跳过 {len(skipped)}）")
    print(f"{'stage':6s}{'base':>8s}{'novel':>8s}{'mean':>8s}{'harm':>8s}{'novel P':>10s}{'novel R':>10s}")
    for s in stages:
        m, p = result["mIoU"][s], result["novel_precision_recall"][s]
        print(f"{s:6s}{m['base']:8.2f}{m['novel']:8.2f}{m['mean']:8.2f}{m['harmonic']:8.2f}"
              f"{100 * p['precision']:10.2f}{100 * p['recall']:10.2f}")
    print()
    for k, v in result["changed_pixel_ratio"].items():
        print(f"  {k} 改动像素比例 {100 * v:.2f}%")


if __name__ == "__main__":
    main()
