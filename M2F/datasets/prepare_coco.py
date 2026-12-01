import os
import random
import re
from typing import Iterable, List, Optional, Set

import cv2
import numpy as np
from detectron2.data import DatasetCatalog, MetadataCatalog

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SPLIT = int(os.getenv("SPLIT", "0"))
SHOT = int(os.getenv("SHOT", "1"))

RAW_IMAGE_DIR = os.getenv("COCO_RAW_IMAGE_DIR", "/xieguohuan/dataset/data/coco/train2014_need")
RAW_MASK_DIR_TEMPLATE = os.getenv(
    "COCO_RAW_MASK_DIR_TEMPLATE",
    "/xieguohuan/dataset/data/coco/train2014_need_mask/{shot}shot/split{split}",
)

GEN_IMAGE_DIR = os.getenv("COCO_GEN_IMAGE_DIR", "/xieguohuan/data/generate_dataset/coco")
GEN_MASK_DIR_TEMPLATE = os.getenv("COCO_GEN_MASK_DIR_TEMPLATE", "/xieguohuan/data/generate_dataset/coco_mask/{shot}shot")

VAL_ROOT_DIR = os.getenv("COCO_VAL_ROOT_DIR", "/xieguohuan/dataset/data/coco")
VAL_LIST_PATH = "/xieguohuan/few_shot/Syn4Seg/M2F/datasets/list/coco/val.txt"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
FILENAME_RE = re.compile(r"^(?P<category>.+)_(?P<index>\d+)$", re.IGNORECASE)

# COCO classes (including background at index 0).
COCO_CLASSES = [
    "background",
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "sofa", "pottedplant", "bed",
    "diningtable", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

np.random.seed(42)
COCO_COLORS = [
    (int(r), int(g), int(b))
    for r, g, b in np.random.randint(0, 255, (len(COCO_CLASSES), 3))
]


def get_split_class_names(split: int) -> Set[str]:
    vals_lists = [
        list(range(1, 78, 4)),
        list(range(2, 79, 4)),
        list(range(3, 80, 4)),
        list(range(4, 81, 4)),
    ]
    class_ids = vals_lists[split] if 0 <= split < 4 else []
    return {COCO_CLASSES[cid] for cid in class_ids}


def list_images(image_dir: str) -> Iterable[str]:
    for name in os.listdir(image_dir):
        if name.lower().endswith(IMAGE_EXTS):
            yield name


def find_mask_path(mask_dir: str, stem: str) -> Optional[str]:
    candidates = [f"{stem}.png", f"{stem}.jpg", f"{stem}.jpeg"]
    for candidate in candidates:
        path = os.path.join(mask_dir, candidate)
        if os.path.exists(path):
            return path
    return None


def parse_category_from_name(filename: str) -> Optional[str]:
    stem = os.path.splitext(filename)[0]
    match = FILENAME_RE.match(stem)
    return match.group("category") if match else None


def build_dataset_from_dirs(
    image_dir: str,
    mask_dir: str,
    allowed_categories: Optional[Set[str]] = None,
) -> List[dict]:
    dataset_dicts: List[dict] = []
    for name in list_images(image_dir):
        if allowed_categories is not None:
            category = parse_category_from_name(name)
            if category is None or category not in allowed_categories:
                continue

        stem = os.path.splitext(name)[0]
        mask_path = find_mask_path(mask_dir, stem)
        if mask_path is None:
            continue

        img_path = os.path.join(image_dir, name)
        if not os.path.exists(img_path):
            continue

        height, width = cv2.imread(img_path).shape[:2]
        dataset_dicts.append(
            {
                "file_name": img_path,
                "sem_seg_file_name": mask_path,
                "height": height,
                "width": width,
                "image_id": stem,
            }
        )
    return dataset_dicts


def get_sem_seg_dicts_from_txt(root_dir: str, txt_path: str) -> List[dict]:
    dataset_dicts: List[dict] = []
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in lines:
        image_rel_path, mask_rel_path = line.split()
        img_path = os.path.join(root_dir, image_rel_path)
        mask_path = os.path.join(root_dir, mask_rel_path)
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue

        height, width = cv2.imread(img_path).shape[:2]
        dataset_dicts.append(
            {
                "file_name": img_path,
                "sem_seg_file_name": mask_path,
                "height": height,
                "width": width,
                "image_id": os.path.splitext(os.path.basename(img_path))[0],
            }
        )
    return dataset_dicts


def register_sem_seg_dataset(name: str, dataset_dicts: List[dict]) -> None:
    DatasetCatalog.register(name, lambda: dataset_dicts)
    MetadataCatalog.get(name).stuff_classes = COCO_CLASSES
    MetadataCatalog.get(name).stuff_colors = COCO_COLORS
    MetadataCatalog.get(name).ignore_label = 255
    MetadataCatalog.get(name).evaluator_type = "sem_seg"


def register_coco_train() -> None:
    raw_mask_dir = RAW_MASK_DIR_TEMPLATE.format(split=SPLIT, shot=SHOT)
    raw_data = build_dataset_from_dirs(RAW_IMAGE_DIR, raw_mask_dir)

    split_categories = get_split_class_names(SPLIT)
    gen_mask_dir = GEN_MASK_DIR_TEMPLATE.format(shot=SHOT)
    gen_data = build_dataset_from_dirs(GEN_IMAGE_DIR, gen_mask_dir, split_categories)

    combined = raw_data + gen_data
    random.seed(0)
    random.shuffle(combined)
    register_sem_seg_dataset("coco_train", combined)


def register_coco_val() -> None:
    val_data = get_sem_seg_dicts_from_txt(VAL_ROOT_DIR, VAL_LIST_PATH)
    register_sem_seg_dataset("coco_val", val_data)


register_coco_train()
register_coco_val()
