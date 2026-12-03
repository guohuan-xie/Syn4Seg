#!/usr/bin/env python3
"""把 VOC2012 整理成 APE 期望的目录结构。

APE 的 MultiClassValData 在 use_training_images_for_supports=False 时，query 和 support
都取自 val.txt，train_list 不参与，所以这三个实验只需要 VOC2012 的 val 那 1449 张：
    $DATA_ROOT/JPEGImages/<id>.jpg
    $DATA_ROOT/SegmentationClassAug/<id>.png
val 的图像不在 SBD 增广集里，因此 SegmentationClassAug 对这几张就等于 VOC2012 自带的
SegmentationClass，不需要额外下载 SBD。

默认用软链，不复制 2 GB 数据。可反复执行。
"""
import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time

# 只留确认可用的官方源；别的镜像多半已失效（deepai 那个已经 404），要换用 --url 传。
VOC_URLS = [
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
]


def read_ids(val_list):
    ids = []
    for line in open(val_list, encoding="utf-8"):
        if not line.strip():
            continue
        parts = line.split()
        ids.append((os.path.splitext(os.path.basename(parts[0]))[0],
                    os.path.basename(parts[-1])))
    return ids


def download(dest, urls=None, rounds=12):
    """边下边续：curl 自己不会在 --retry 里续传，这里按轮次重试并用 -C - 从断点接着下。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if tar_is_readable(dest):
        print(f"已有可用的 {dest}，跳过下载")
        return dest
    for url in (urls or VOC_URLS):
        print(f"尝试下载 {url}")
        print(f"  目标 {dest}（约 1.9 GB；断了会从断点继续，最多试 {rounds} 轮）")
        stalled = 0
        for rd in range(1, rounds + 1):
            before = os.path.getsize(dest) if os.path.isfile(dest) else 0
            try:
                subprocess.run(["curl", "-fL", "-C", "-", "--connect-timeout", "20",
                                "--speed-limit", "1024", "--speed-time", "60",
                                "-o", dest, url], check=True)
            except Exception as e:
                got = (os.path.getsize(dest) if os.path.isfile(dest) else 0)
                print(f"  第 {rd} 轮中断: {type(e).__name__}；已有 {got / 2 ** 20:.0f} MB")
            if tar_is_readable(dest):
                print(f"  下载完成: {os.path.getsize(dest) / 2 ** 20:.0f} MB")
                return dest
            after = os.path.getsize(dest) if os.path.isfile(dest) else 0
            if after > before:
                stalled = 0
                print(f"  已下 {after / 2 ** 20:.0f} / 1907 MB，继续")
                continue
            stalled += 1
            print(f"  第 {rd} 轮没有进展（停在 {after / 2 ** 20:.0f} MB）")
            if stalled >= 3:
                print("  连续三轮拿不到新数据，换下一个源")
                break
            time.sleep(2 * stalled)
        print(f"  这个源没下完，保留 {dest}，下次重跑会接着下")
    return None


def tar_is_readable(path):
    if not os.path.isfile(path) or os.path.getsize(path) < 1 << 30:
        return False
    # 完整性的判据只能是把成员表读完：VOC 的 tar 前一万多条都是 Annotations，
    # 只看开头几项会误判成"没下完"，进而对一个已完整的文件反复请求（服务器回 416）。
    try:
        with tarfile.open(path) as tf:
            for _ in tf:
                pass
        return True
    except Exception:
        return False


def _save_label_gray(src_file_or_path, dst):
    """VOC 自带的 SegmentationClass 是调色板 PNG（mode='P'），cv2.imread(..., IMREAD_GRAYSCALE)
    会先把调色板展开成 RGB 再算亮度，导致 ignore=255 变成 220、在 APE/dataset/utils.py:91 触发
    AssertionError: 220。这里统一剥掉调色板，按原始索引写成单通道灰度 PNG（mode='L'）。
    """
    import numpy as np
    from PIL import Image
    im = Image.open(src_file_or_path)
    arr = np.asarray(im, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(dst)


def extract_selected(tar_path, data_root, ids):
    """只从 tar 里取 val 需要的文件，不解整包。

    VOC 的 tar 有三万多条成员、解整包在共享盘上要很久；这里流式扫一遍，
    命中就直接写进目标目录（约 170 MB、2900 个文件）。
    """
    want = {}
    for stem, seg_name in ids:
        want[f"VOCdevkit/VOC2012/JPEGImages/{stem}.jpg"] = os.path.join(
            data_root, "JPEGImages", f"{stem}.jpg")
        want[f"VOCdevkit/VOC2012/SegmentationClass/{seg_name}"] = os.path.join(
            data_root, "SegmentationClassAug", seg_name)

    print(f"从 {os.path.basename(tar_path)} 里取 {len(want)} 个文件（不解整包）")
    got, n = set(), 0
    with tarfile.open(tar_path) as tf:
        for member in tf:
            dst = want.get(member.name)
            if dst is None:
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(dst):      # 之前留下的软链可能已经失效，先断掉再写
                os.unlink(dst)
            if "/SegmentationClass/" in member.name:
                _save_label_gray(src, dst)
            else:
                with open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            got.add(member.name)
            n += 1
            if n % 250 == 0:
                print(f"  {n}/{len(want)}")
            if n == len(want):
                break
    return want, got


def link_or_copy(src, dst, copy):
    if os.path.lexists(dst):
        return "exists"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
        return "copied"
    os.symlink(os.path.abspath(src), dst)
    return "linked"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--voc-dir", default="", help="已解包的 VOC2012 根目录（含 JPEGImages/）")
    ap.add_argument("--voc-tar", default="", help="VOCtrainval_11-May-2012.tar 路径")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--url", action="append", default=[],
                    help="自备下载地址，可给多次；给了就不再试内置镜像")
    ap.add_argument("--copy", action="store_true", help="复制而不是软链")
    args = ap.parse_args()

    data_root = os.path.abspath(args.data_root)
    ids = read_ids(args.val_list)
    if not ids:
        sys.exit(f"val.txt 是空的: {args.val_list}")
    print(f"val.txt 需要 {len(ids)} 张图")

    os.makedirs(os.path.join(data_root, "JPEGImages"), exist_ok=True)
    os.makedirs(os.path.join(data_root, "SegmentationClassAug"), exist_ok=True)

    if args.voc_dir:
        img_src_dir = os.path.join(args.voc_dir, "JPEGImages")
        seg_src_dir = os.path.join(args.voc_dir, "SegmentationClass")
        for d in (img_src_dir, seg_src_dir):
            if not os.path.isdir(d):
                sys.exit(f"VOC 目录结构不对，缺 {d}")

        missing_img, missing_seg, made = [], [], 0
        for stem, seg_name in ids:
            src_img = os.path.join(img_src_dir, stem + ".jpg")
            src_seg = os.path.join(seg_src_dir, seg_name)
            if not os.path.isfile(src_img):
                missing_img.append(stem)
                continue
            if not os.path.isfile(src_seg):
                missing_seg.append(stem)
                continue
            link_or_copy(src_img, os.path.join(data_root, "JPEGImages", stem + ".jpg"), args.copy)
            seg_dst = os.path.join(data_root, "SegmentationClassAug", seg_name)
            if not os.path.isfile(seg_dst):
                _save_label_gray(src_seg, seg_dst)
            made += 1
    else:
        tar = args.voc_tar
        tried_download = False
        if not tar and (args.download or args.url):
            tried_download = True
            tar = download(os.path.join(data_root, "..", "download", "VOC2012.tar"),
                           args.url or None)
        if not tar:
            if tried_download:
                sys.exit("下载没成功（上面有 curl 的具体报错）。可选：\n"
                         "  1) 换个源: 加 --url <能下的地址>\n"
                         "  2) 在别的机器下好 tar，拷过来: --voc-tar <路径> / config.env 里的 VOC_TAR\n"
                         "  3) 已经有解包的 VOC2012: --voc-dir <.../VOCdevkit/VOC2012>")
            sys.exit("需要 --voc-dir 或 --voc-tar（或加 --download / --url 自行下载）\n"
                     "  可用源: " + ", ".join(args.url or VOC_URLS) + "\n"
                     "  也可以先在能上网的机器上下好 tar，拷过来再用 --voc-tar 指过来")
        if not os.path.isfile(tar):
            sys.exit(f"找不到 {tar}")
        want, got = extract_selected(tar, data_root, ids)
        missing_img = [stem for stem, seg in ids
                       if f"VOCdevkit/VOC2012/JPEGImages/{stem}.jpg" not in got]
        missing_seg = [stem for stem, seg in ids
                       if f"VOCdevkit/VOC2012/SegmentationClass/{seg}" not in got]
        made = len(got)

    print(f"数据目录就绪: {data_root}")


if __name__ == "__main__":
    main()
