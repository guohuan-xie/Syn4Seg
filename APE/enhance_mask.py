# enhance_mask_multi_parallel.py
import argparse
import os
import glob
import copy
import re
from typing import List, Dict, Optional, Set

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
import numpy as np
from scipy import ndimage

# --------------- 你的项目模块（保持不变） ---------------
from model.classifier_m2former import Classifier
from dataset.dataset import get_val_loader
from model.util import find_free_port, setup_seed, get_cfg
from model.mask2former import get_model_m2former
from dataset.classes import classId2className, get_split_classes
# -------------------------------------------------------

class InferDataset(torch.utils.data.Dataset):
    def __init__(self, file_list: List[str], image_size, mean, std):
        self.img_paths = sorted(file_list)
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])
    def __len__(self):
        return len(self.img_paths)
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        return img, os.path.basename(img_path)

def parse_args():
    parser = argparse.ArgumentParser(description='Parallel inference & fine-tune')
    # 如果 get_cfg 会把 parser 扩展为包含所有你需要的 args，这里直接返回
    return get_cfg(parser)

def unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


IGNORE_LABEL = 255
FILENAME_RE = re.compile(r"^(?P<category>.+)_(?P<index>\d+)\.(?P<ext>\w+)$", re.IGNORECASE)


def build_pascal_lut(split: int) -> np.ndarray:
    """
    Build label remapping LUT for Pascal splits to restore original class ids.
    """
    if split not in (0, 1, 2, 3):
        raise ValueError("Pascal split must be one of 0, 1, 2, 3.")

    lut = np.arange(256, dtype=np.uint8)
    lut[0] = 0
    lut[IGNORE_LABEL] = IGNORE_LABEL

    if split == 0:
        # 16~20 -> 1~5, 1~15 -> 6~20
        lut[1:16] = np.arange(6, 21, dtype=np.uint8)
        lut[16:21] = np.arange(1, 6, dtype=np.uint8)
    elif split == 1:
        # 16~20 -> 6~10, 6~15 -> 11~20, 1~5 unchanged
        lut[6:16] = np.arange(11, 21, dtype=np.uint8)
        lut[16:21] = np.arange(6, 11, dtype=np.uint8)
    elif split == 2:
        # 16~20 -> 11~15, 11~15 -> 16~20, 1~10 unchanged
        lut[11:16] = np.arange(16, 21, dtype=np.uint8)
        lut[16:21] = np.arange(11, 16, dtype=np.uint8)
    # split == 3: unchanged
    return lut


def build_coco_lut(split: int) -> np.ndarray:
    """
    Build label remapping LUT for COCO splits to restore original class ids.
    """
    if split not in (0, 1, 2, 3):
        raise ValueError("COCO split must be one of 0, 1, 2, 3.")

    vals_lists = [
        list(range(1, 78, 4)),  # split0
        list(range(2, 79, 4)),  # split1
        list(range(3, 80, 4)),  # split2
        list(range(4, 81, 4)),  # split3
    ]

    novel_list = sorted(vals_lists[split])
    all_classes = list(range(1, 81))
    base_list = [c for c in all_classes if c not in novel_list]

    if len(novel_list) != 20 or len(base_list) != 60:
        raise ValueError("COCO split mapping is invalid: expected 20 novel and 60 base classes.")

    lut = np.arange(256, dtype=np.uint8)
    lut[0] = 0
    lut[IGNORE_LABEL] = IGNORE_LABEL

    # current labels: 1..60 -> base, 61..80 -> novel
    for cur in range(1, 61):
        lut[cur] = base_list[cur - 1]
    for cur in range(61, 81):
        lut[cur] = novel_list[cur - 61]
    return lut


def build_label_lut(dataset_name: str, split: int) -> Optional[np.ndarray]:
    dataset = dataset_name.lower()
    if dataset == "pascal":
        return build_pascal_lut(split)
    if dataset == "coco":
        return build_coco_lut(split)
    return None


def resize_mask_to_image(mask: np.ndarray, image_path: str) -> np.ndarray:
    with Image.open(image_path) as img:
        width, height = img.size
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    return np.array(Image.fromarray(mask).resize((width, height), Image.NEAREST), dtype=np.uint8)


def get_split_categories(args) -> Optional[Set[str]]:
    """
    Return the set of category names for the current split.
    """
    dataset = getattr(args, "data_name", "").lower()
    split = getattr(args, "split", None)
    if dataset not in classId2className or split is None:
        return None

    split_classes = get_split_classes(args)
    if split not in split_classes.get(dataset, {}):
        return None

    class_ids = split_classes[dataset][split]["val"]
    return {classId2className[dataset][cid] for cid in class_ids}


def filter_infer_files_by_split(file_paths: List[str], args) -> List[str]:
    """
    Filter files in a unified infer_dir by split class names.
    Expected file naming: "{category}_{index}.png".
    """
    allowed = get_split_categories(args)
    if not allowed:
        return file_paths

    filtered = []
    for path in file_paths:
        name = os.path.basename(path)
        match = FILENAME_RE.match(name)
        if not match:
            continue
        category = match.group("category")
        if category in allowed:
            filtered.append(path)
    return filtered

def extract_regions(mask):
    """
    提取掩码中的连通区域
    Args:
        mask: [H, W] torch.Tensor
    Returns:
        regions: List[Dict], 每个元素包含 {'label', 'mask', 'num_pixels'}
    """
    unique_labels = torch.unique(mask)
    regions = []
    
    for label in unique_labels:
        if label == 255:  # 跳过ignore label
            continue
        
        # 获取该类别的二值掩码
        binary_mask = (mask == label).cpu().numpy().astype(np.uint8)
        
        # 使用连通组件分析
        labeled_array, num_features = ndimage.label(binary_mask)
        
        # 对每个连通区域进行处理
        for region_id in range(1, num_features + 1):
            region_mask = (labeled_array == region_id)
            region_pixels = torch.from_numpy(region_mask).to(mask.device)
            
            regions.append({
                'label': label.item(),
                'mask': region_pixels,
                'num_pixels': region_pixels.sum().item()
            })
    
    return regions

def compute_region_feature(features, region_mask):
    """
    计算区域的平均特征并归一化
    Args:
        features: [C, H, W] torch.Tensor
        region_mask: [H, W] boolean torch.Tensor
    Returns:
        normalized_feature: [C] torch.Tensor
    """
    # 提取区域内的所有特征向量
    region_features = features[:, region_mask]  # [C, N]
    
    # 计算平均特征
    mean_feature = region_features.mean(dim=1)  # [C]
    
    # 归一化
    normalized_feature = F.normalize(mean_feature.unsqueeze(0), dim=1).squeeze(0)
    
    return normalized_feature

def main_worker(rank: int, world_size: int, args, gpu_ids: List[int]) -> None:
    """
    rank: 0..world_size-1
    gpu_ids: 全局物理 GPU id 列表，例如 [0,0,0,0]（四个实例在物理 GPU 0 上）
    在本进程内把物理 GPU gpu_ids[rank] 映射为本进程可见的唯一 GPU (cuda:0)
    """
    # --------- 关键：尽早限制本进程可见 GPU（必须在任何 CUDA 操作之前） ----------
    gpu_id = gpu_ids[rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # 本进程只看见一个物理 GPU
    # 在进程内唯一可见 GPU 的索引为 0
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    print(f"[proc {rank}] mapped physical GPU {gpu_id} -> local cuda:0")

    # 尝试设置 per-process GPU 内存 fraction（若可用）
    instances_per_gpu = getattr(args, 'instances_per_gpu', 1)
    try:
        # 计算保守的 per-process fraction，最大不超过 0.95
        per_proc_fraction = min(0.95, 0.95 / max(1, instances_per_gpu))
        # 仅对当前设备设置（device=0，因为每个进程只见一个 GPU）
        # 注意：某些 PyTorch 版本/环境可能没有这个 API，包在 try/except 中
        torch.cuda.set_per_process_memory_fraction(per_proc_fraction, device=0)
        print(f"[proc {rank}] set per-process GPU memory fraction to {per_proc_fraction:.3f}")
    except Exception as e:
        # 不强制报错，只打印提示（向后兼容）
        print(f"[proc {rank}] cannot set per-process memory fraction (ignored): {e}")

    # 不同进程使用不同随机种子（可选）
    setup_seed(getattr(args, 'manual_seed', 42) + rank)

    # ========== 加载用于微调的 data loader（保持原逻辑） ==========
    val_loader, val_data = get_val_loader(args)
    base_class_names = []
    novel_class_names = []

    # ========== 创建并加载模型到 device ==========
    model = get_model_m2former(args, novel_fine_tune=True)
    model = model.to(device)
    print(f"[proc {rank}] model moved to {device}")

    # ---------- 加载 checkpoint（如果有）并合并到当前模型 state_dict ----------
    model_dict_for_classifier = None
    if getattr(args, 'ckpt_used', None) is not None:
        ckpt_path = os.path.join(args.ckpt_path, f"{args.ckpt_used}.pth")
        assert os.path.isfile(ckpt_path), f"ckpt not found: {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        state_dict = {(k if k.startswith('module.') else f"module.{k}"): v for k, v in state_dict.items()}

        if getattr(args, 'one_vs_rest', False):
            q_feat = state_dict['module.transformer.query_feat.weight']
            q_embed = state_dict['module.transformer.query_embed.weight']
            state_dict['module.transformer.query_feat.weight'] = torch.cat(
                (q_feat, torch.randn(1, q_feat.shape[1])), dim=0)
            state_dict['module.transformer.query_embed.weight'] = torch.cat(
                (q_embed, torch.randn(1, q_embed.shape[1])), dim=0)
        else:
            q_feat = state_dict['module.transformer.query_feat.weight']
            q_embed = state_dict['module.transformer.query_embed.weight']
            state_dict['module.transformer.query_feat.weight'] = torch.cat(
                (q_feat, torch.randn(getattr(args, 'num_novel', 1), q_feat.shape[1])), dim=0)
            state_dict['module.transformer.query_embed.weight'] = torch.cat(
                (q_embed, torch.randn(getattr(args, 'num_novel', 1), q_embed.shape[1])), dim=0)

        cur_state = model.state_dict()
        merged = cur_state.copy()
        for ck_k, ck_v in state_dict.items():
            no_pref = ck_k[len('module.'):] if ck_k.startswith('module.') else ck_k
            if ck_k in merged:
                merged[ck_k] = ck_v.to(device)
            elif no_pref in merged:
                merged[no_pref] = ck_v.to(device)
            else:
                pass
        model.load_state_dict(merged, strict=False)
        print(f"[proc {rank}] loaded checkpoint {ckpt_path}")

    else:
        print(f"[proc {rank}] no checkpoint loaded")

    # --------- 构造给 Classifier 的 model_dict（保证所有 key 以 module. 开头，且 tensors 在 device 上） ----------
    cur_state_after_load = model.state_dict()
    model_dict_for_classifier = {}
    for k, v in cur_state_after_load.items():
        key = k if k.startswith('module.') else ('module.' + k)
        model_dict_for_classifier[key] = v.to(device)

    # ========== run validate (微调) ==========
    classifier, raw_features_s = validate(args=args, val_loader=val_loader, model=model,
                                         model_dict=model_dict_for_classifier,
                                         base_class_names=base_class_names, novel_class_names=novel_class_names,
                                         device=device)
    print(f"[proc {rank}] validate done.")

    # ========== Inference on assigned file subset ==========
    if hasattr(args, 'infer_dir') and args.infer_dir:
        all_files = []
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
            all_files.extend(glob.glob(os.path.join(args.infer_dir, ext)))
        if len(all_files) == 0:
            all_files = sorted(glob.glob(os.path.join(args.infer_dir, '*')))
        all_files = sorted(all_files)

        # Filter by split classes when images from all splits share one folder.
        if getattr(args, "filter_infer_by_split", True):
            filtered = filter_infer_files_by_split(all_files, args)
            if filtered:
                all_files = filtered

        # 轮询分配：files[rank::world_size]
        assigned_files = all_files[rank::world_size]
        print(f"[proc {rank}] total_files={len(all_files)}, assigned={len(assigned_files)}")

        infer_dataset = InferDataset(assigned_files, args.image_size, args.mean, args.std)
        infer_loader = torch.utils.data.DataLoader(
            infer_dataset,
            batch_size=args.batch_size_val,
            shuffle=False,
            num_workers=max(2, getattr(args, 'num_workers', 4) // max(1, world_size)),
            pin_memory=True
        )
        model.eval()
        save_dir = args.save_dir
        
        os.makedirs(save_dir, exist_ok=True)

        # ============ 后处理参数 ============
        cosine_threshold = 0.6      # λ_c: APF 阈值
        reassign_threshold = 0.6    # λ_c: APR 阈值
        beta = 0.7                  # 融合参数：控制全局和局部原型的权重
        novel_classes = list(range(16, 21))

        # ============ 掩码后处理配置 ============
        postprocess_masks = getattr(args, "postprocess_masks", True)
        resize_to_input = getattr(args, "resize_to_input", True)
        split_id = getattr(args, "split", 0)
        dataset_name = getattr(args, "data_name", "")
        label_lut = build_label_lut(dataset_name, split_id) if postprocess_masks else None

        # 初始化 global_feature_dict（raw_features_s 来自 validate 返回）
        global_feature_dict = {}
        for i, class_idx in enumerate(novel_classes):
            global_feature_dict[class_idx] = raw_features_s[i].clone().to(device)

        model_real = unwrap_model(model)
        with torch.no_grad():
            for img, fname in tqdm(infer_loader, desc=f"proc{rank}_infer"):
                img = img.to(device)
                feats_multi = model_real.extract_features(img)
                if isinstance(feats_multi, (tuple, list)):
                    features, multi_scale, _ = feats_multi
                else:
                    features = feats_multi
                    multi_scale = None

                logits = classifier.get_logits(multi_scale, features.squeeze().to(device))
                logits = logits.detach()
                if logits.dim() == 3:
                    logits = logits.unsqueeze(0)
                probas = classifier.get_probas(logits)
                n_task, shots, num_classes, h, w = probas.size()
                probas = F.interpolate(probas.view(n_task * shots, num_classes, h, w),
                                      size=(args.image_size, args.image_size), mode='bilinear', align_corners=True) \
                    .view(n_task, shots, num_classes, args.image_size, args.image_size)
                preds = probas.argmax(2).squeeze(1)  # [B, H, W]
                
                # preds_np = preds.cpu().numpy()
                # for i_img in range(preds_np.shape[0]):
                #     mask_1 = preds_np[i_img].astype(np.uint8)
                #     out_path = os.path.join(save_dir_1, fname[i_img].replace('.jpg', '.png').replace('.jpeg', '.png'))
                #     Image.fromarray(mask_1).save(out_path)
                    
                for i_img in range(preds.shape[0]):
                    current_pred = preds[i_img].clone()  # [H, W]
                    if features.dim() == 4:
                        current_features = features[i_img]
                    else:
                        current_features = features

                    if current_features.dim() == 3:
                        resized_features = F.interpolate(
                            current_features.unsqueeze(0),
                            size=(args.image_size, args.image_size),
                            mode='bilinear', align_corners=True
                        ).squeeze(0)
                    else:
                        resized_features = current_features
                        
                    # ============ 步骤1: APF - Adaptive Pseudo-label Filtering ============
                    # 提取所有区域
                    regions = extract_regions(current_pred)
                    
                    # 对每个novel class的区域进行相似度过滤
                    for region in regions:
                        if region['label'] in novel_classes:
                            # 计算区域平均特征
                            region_feature = compute_region_feature(resized_features, region['mask'])
                            
                            # 获取该novel class的全局原型
                            global_prototype = global_feature_dict[region['label']]
                            global_prototype_norm = F.normalize(global_prototype.unsqueeze(0), dim=1).squeeze(0)
                            
                            # 计算余弦相似度
                            cosine_sim = F.cosine_similarity(
                                region_feature.unsqueeze(0), 
                                global_prototype_norm.unsqueeze(0), 
                                dim=1
                            ).item()
                            
                            # 如果相似度低于阈值λ2，将该区域标记为255（free）
                            if cosine_sim < cosine_threshold:
                                current_pred[region['mask']] = 255
                                
                    # mask_2 = current_pred.cpu().numpy().astype(np.uint8)
                    # out_path = os.path.join(save_dir_2, fname[i_img].replace('.jpg', '.png').replace('.jpeg', '.png'))
                    # Image.fromarray(mask_2).save(out_path)
                    # ============ 步骤2: 构建图像级原型字典 ============
                    # 初始化局部字典
                    image_feature_dict = {}
                    
                    # 对于novel classes，使用融合的原型
                    for novel_cls in novel_classes:
                        # 全局原型
                        global_proto = F.normalize(global_feature_dict[novel_cls].unsqueeze(0), dim=1).squeeze(0)
                        
                        # 计算图像级原型（如果该类在当前图像中存在）
                        mask_positions = (current_pred == novel_cls)
                        if mask_positions.sum() > 0:
                            cls_feats = resized_features[:, mask_positions]
                            image_proto = F.normalize(cls_feats.mean(dim=1).unsqueeze(0), dim=1).squeeze(0)
                            
                            # 融合全局和局部原型 (Eq. 9)
                            fused_proto = beta * global_proto + (1 - beta) * image_proto
                            image_feature_dict[novel_cls] = F.normalize(fused_proto.unsqueeze(0), dim=1).squeeze(0)
                        else:
                            # 如果图像中没有该类，使用全局原型
                            image_feature_dict[novel_cls] = global_proto
                    
                    # 对于base classes，仅使用图像级原型
                    updated_unique = torch.unique(current_pred)
                    updated_unique = updated_unique[updated_unique != 255]
                    for cls_idx in updated_unique:
                        cls_idx = cls_idx.item()
                        if cls_idx not in novel_classes:  # base class
                            mask_positions = (current_pred == cls_idx)
                            if mask_positions.sum() > 0:
                                cls_feats = resized_features[:, mask_positions]
                                image_proto = F.normalize(cls_feats.mean(dim=1).unsqueeze(0), dim=1).squeeze(0)
                                image_feature_dict[cls_idx] = image_proto

                    # ============ 步骤3: APR - Adaptive Pseudo-label Relabeling ============
                    # 提取所有free区域（label=255）
                    free_mask = (current_pred == 255)
                    if free_mask.sum() > 0:
                        free_mask_np = free_mask.cpu().numpy().astype(np.uint8)
                        labeled_array, num_free_regions = ndimage.label(free_mask_np)
                        
                        # 对每个free区域进行重新分配
                        for region_id in range(1, num_free_regions + 1):
                            region_mask = (labeled_array == region_id)
                            region_mask_torch = torch.from_numpy(region_mask).to(device)
                            
                            # 计算该free区域的平均特征
                            region_feature = compute_region_feature(resized_features, region_mask_torch)
                            
                            # 与字典中所有类别的原型计算相似度 (Eq. 10)
                            max_sim = -1
                            best_cls = 255
                            
                            for dict_cls, dict_proto in image_feature_dict.items():
                                sim = F.cosine_similarity(
                                    region_feature.unsqueeze(0), 
                                    dict_proto.unsqueeze(0), 
                                    dim=1
                                ).item()
                                
                                if sim > max_sim:
                                    max_sim = sim
                                    best_cls = dict_cls
                            
                            # 如果最大相似度超过阈值λ3，分配该类别 (Eq. 11)
                            if max_sim > reassign_threshold:
                                current_pred[region_mask_torch] = best_cls

                    preds[i_img] = current_pred

                # 保存结果
                preds_np = preds.cpu().numpy()
                for i_img in range(preds_np.shape[0]):
                    mask = preds_np[i_img].astype(np.uint8)
                    if label_lut is not None:
                        mask = label_lut[mask]
                    if resize_to_input:
                        img_path = os.path.join(args.infer_dir, fname[i_img])
                        if os.path.isfile(img_path):
                            mask = resize_mask_to_image(mask, img_path)
                    out_path = os.path.join(save_dir, fname[i_img].replace('.jpg', '.png').replace('.jpeg', '.png'))
                    Image.fromarray(mask).save(out_path)

        print(f"[proc {rank}] Inference finished; saved to {save_dir}")

def validate(args, val_loader, model, model_dict, base_class_names, novel_class_names, device):
    """
    与你原来 validate 函数保持一致的逻辑（只做最小适配：unwrap_model，以及把 tensor 放到 device）
    返回 classifier, novel_prototypes (raw_features_s)
    """
    print('\n==> Start fine-tuning (1 run)')
    model.eval()
    c = 256

    classifier = None
    novel_prototypes = None

    model_real = unwrap_model(model)

    # 只做一次微调（与你原脚本一致）
    for run in range(1):
        print('Run', run + 1, 'of', 1)
        features_s, gt_s = None, None
        print("Shots ", args.shot)
        if (not args.generate_new_support_set_for_each_task and args.multi_way):
            with torch.no_grad():
                spprt_imgs, s_label, s_label_original = val_loader.dataset.generate_support([], remove_them_from_query_data_list=True)
                s_label = s_label.to(device, non_blocking=True)
                s_label_original = s_label_original.to(device, non_blocking=True)

                gt_s = s_label.view((args.num_classes_val, args.shot, args.image_size, args.image_size))
                base_gt_s = s_label_original.view((args.num_classes_val, args.shot, args.image_size, args.image_size))

                spprt_imgs = spprt_imgs.to(device, non_blocking=True)
                features_s, multi_scale_s, last_layer = model_real.extract_features(spprt_imgs)
                h = features_s.shape[-2]
                w = features_s.shape[-1]
                features_s = features_s.detach().view((args.num_classes_val, args.shot, c, h, w))

        if args.multi_way:
            base_model = copy.deepcopy(model_real.transformer)
            classifier = Classifier(args, n_tasks=args.batch_size_val, classifier=base_model, model_dict=model_dict)
            print("[validate] Optimizing M2Former ...")
            print("[validate] use_cross_attention:", classifier.classifier.use_cross_attention)
            classifier.init_prototypes(features_s, gt_s)
            classifier.optimize_cross_entropy(features_s, multi_scale_s, gt_s, total_iters=args.adapt_iter)

            # 计算 novel prototypes（与你原逻辑一致）
            novel_prototypes_list = []
            for class_idx in range(5):
                class_feats = []
                for shot_idx in range(args.shot):
                    feats = features_s[class_idx, shot_idx]  # (c, h, w)
                    mask_orig = gt_s[class_idx, shot_idx].unsqueeze(0).unsqueeze(0).float()
                    mask_resized = F.interpolate(mask_orig, size=(h, w), mode='nearest')
                    mask = mask_resized[0, 0] == class_idx + 16
                    feats_flat = feats.view(c, -1)
                    mask_flat = mask.view(-1)
                    selected_feats = feats_flat[:, mask_flat].T
                    if selected_feats.shape[0] > 0:
                        class_feats.append(selected_feats)
                if class_feats:
                    class_feats = torch.cat(class_feats, dim=0)
                    prototype = class_feats.mean(dim=0)
                else:
                    prototype = torch.zeros(c, device=device)
                novel_prototypes_list.append(prototype)
            novel_prototypes = torch.stack(novel_prototypes_list, dim=0)

    print("Fine-tuning finished.")
    return classifier, novel_prototypes

if __name__ == "__main__":
    args = parse_args()
    # Expand placeholders like {split} and {shot} in config paths.
    if hasattr(args, "save_dir") and isinstance(args.save_dir, str):
        args.save_dir = args.save_dir.format(
            split=getattr(args, "split", ""),
            shot=getattr(args, "shot", 1)
        )
    # Allow placeholders like {split} in config paths.
    if hasattr(args, "ckpt_path") and isinstance(args.ckpt_path, str):
        args.ckpt_path = args.ckpt_path.format(split=getattr(args, "split", ""))
    # 限制线程数避免 CPU 过多并发
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

    if args.debug:
        args.test_num = 64

    # ------------- 解析 args.gpus（支持 "0,1,2" 字符串或 list），并支持 instances_per_gpu --------------
    # 如果你的 get_cfg/argparser 已经添加了 instances_per_gpu，这里会读取；否则默认为 1
    instances_per_gpu = getattr(args, 'instances_per_gpu', 1)
    # 解析物理 GPU 列表（base）
    if isinstance(args.gpus, int):
        base_gpu_ids = [int(args.gpus)]
    elif isinstance(args.gpus, (list, tuple)):
        base_gpu_ids = [int(x) for x in args.gpus]
    elif isinstance(args.gpus, str):
        if ',' in args.gpus:
            base_gpu_ids = [int(x) for x in args.gpus.split(',') if x.strip() != '']
        else:
            base_gpu_ids = [int(x) for x in args.gpus.split() if x.strip() != '']
    else:
        base_gpu_ids = [0]

    # 把每个物理 GPU 重复 instances_per_gpu 次（在同一张卡上跑多个实例）
    gpu_ids = []
    for g in base_gpu_ids:
        gpu_ids.extend([g] * max(1, int(instances_per_gpu)))

    world_size = len(gpu_ids)
    assert world_size >= 1
    print("Parallel instances (gpu_ids):", gpu_ids)
    print(f"instances_per_gpu={instances_per_gpu}, world_size={world_size}")

    # spawn 子进程
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    if world_size == 1:
        main_worker(0, 1, args, gpu_ids)
    else:
        mp.spawn(main_worker, args=(world_size, args, gpu_ids), nprocs=world_size, join=True)