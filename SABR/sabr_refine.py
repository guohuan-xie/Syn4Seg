#!/usr/bin/env python3
"""
SAM-based Boundary Refinement (SABR).

Refine pseudo masks M2 into M3 by applying SAM within tight boxes
around class boundaries and updating only uncertain regions.
"""
import argparse
import os
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
from torch.multiprocessing import Process, set_start_method
from tqdm import tqdm

from segment_anything import sam_model_registry, SamPredictor


IGNORE_LABEL = 255
ERODE_KERNEL = np.ones((3, 3), np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SABR mask refinement with SAM")
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Directory of RGB images.",
    )
    parser.add_argument(
        "--mask-dir",
        required=True,
        help="Directory of input masks (M2).",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory to save refined masks (M3). If empty, overwrite mask-dir.",
    )
    parser.add_argument(
        "--sam-checkpoint",
        required=True,
        help="Path to SAM checkpoint.",
    )
    parser.add_argument(
        "--sam-model-type",
        default="vit_h",
        help="SAM model type (e.g., vit_h).",
    )
    parser.add_argument(
        "--delta",
        type=int,
        default=5,
        help="Boundary band width (delta).",
    )
    parser.add_argument(
        "--gpus",
        default="",
        help="Comma-separated GPU ids (e.g., 0,1,2).",
    )
    parser.add_argument(
        "--extensions",
        default="png,jpg,jpeg",
        help="Image extensions to process.",
    )
    return parser.parse_args()


def parse_gpus(gpus_arg: str) -> List[int]:
    if not gpus_arg:
        return list(range(torch.cuda.device_count()))
    return [int(x) for x in gpus_arg.split(",") if x.strip() != ""]


def list_images(image_dir: str, extensions: str) -> List[str]:
    exts = tuple(f".{e.strip().lower()}" for e in extensions.split(",") if e.strip())
    return sorted([f for f in os.listdir(image_dir) if f.lower().endswith(exts)])


def process_subset(
    gpu_id: int,
    file_subset: List[str],
    image_dir: str,
    mask_dir: str,
    output_dir: str,
    sam_checkpoint: str,
    sam_model_type: str,
    delta: int,
) -> None:
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    print(f"[GPU {gpu_id}] start, {len(file_subset)} images")

    sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint).to(device)
    predictor = SamPredictor(sam)

    for filename in tqdm(file_subset, position=gpu_id, desc=f"GPU {gpu_id}"):
        img_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)
        out_path = os.path.join(output_dir, filename)

        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            print(f"[GPU {gpu_id}] missing image: {img_path}")
            continue
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        init_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if init_mask is None:
            print(f"[GPU {gpu_id}] missing mask: {mask_path}")
            continue

        m2 = init_mask.copy()
        m3 = m2.copy()

        classes_present = np.unique(m2)
        classes_present = classes_present[(classes_present != 0) & (classes_present != IGNORE_LABEL)]
        if classes_present.size == 0:
            cv2.imwrite(out_path, m3)
            continue

        class_areas = [(int(k), int((m2 == k).sum())) for k in classes_present]
        class_areas.sort(key=lambda x: x[1], reverse=True)
        ordered_classes = [k for k, _ in class_areas]

        predictor.set_image(image)

        for k in ordered_classes:
            binary_k = (m2 == k).astype(np.uint8)

            eroded = cv2.erode(binary_k, ERODE_KERNEL, iterations=1)
            boundary = binary_k - eroded
            if boundary.sum() == 0:
                continue

            ys, xs = np.where(boundary > 0)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())

            h, w = m2.shape[:2]
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(w - 1, x_max)
            y_max = min(h - 1, y_max)
            if (x_max - x_min) < 1 or (y_max - y_min) < 1:
                continue

            box = np.array([[x_min, y_min, x_max, y_max]], dtype=np.float32)
            boxes_torch = predictor.transform.apply_boxes_torch(
                torch.tensor(box, device=device, dtype=torch.float),
                image.shape[:2],
            )

            masks, _, _ = predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=boxes_torch,
                multimask_output=False,
            )

            mask_np = masks[0].cpu().numpy().squeeze()
            sam_bin_full = (mask_np > 0.5).astype(np.uint8)

            boundary_binary = (boundary > 0).astype(np.uint8)
            inverted_for_dt = (1 - boundary_binary).astype(np.uint8)
            dist = cv2.distanceTransform(inverted_for_dt, cv2.DIST_L2, 5)

            uncertain = (dist <= float(delta)) | (m2 == IGNORE_LABEL)
            to_update = uncertain & (m3 == m2)

            m3[to_update] = IGNORE_LABEL
            m3[to_update & (sam_bin_full == 1)] = k

        try:
            ok = cv2.imwrite(out_path, m3)
            if not ok:
                Image.fromarray(m3).save(out_path)
        except Exception:
            Image.fromarray(m3).save(out_path)

    print(f"[GPU {gpu_id}] done")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.mask_dir
    os.makedirs(output_dir, exist_ok=True)

    gpus = parse_gpus(args.gpus)
    if not gpus:
        raise RuntimeError("No GPU detected or provided.")

    all_files = list_images(args.image_dir, args.extensions)
    if not all_files:
        raise RuntimeError("No images found in image_dir.")

    try:
        set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    chunk_size = (len(all_files) + len(gpus) - 1) // len(gpus)
    processes = []
    for idx, gpu_id in enumerate(gpus):
        subset = all_files[idx * chunk_size:(idx + 1) * chunk_size]
        if not subset:
            continue
        p = Process(
            target=process_subset,
            args=(
                gpu_id,
                subset,
                args.image_dir,
                args.mask_dir,
                output_dir,
                args.sam_checkpoint,
                args.sam_model_type,
                args.delta,
            ),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("All GPU workers finished.")


if __name__ == "__main__":
    main()
