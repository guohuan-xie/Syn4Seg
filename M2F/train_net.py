# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
MaskFormer Training Script.

This script is a simplified version of the training script in detectron2/tools.
"""
try:
    # ignore ShapelyDeprecationWarning from fvcore
    from shapely.errors import ShapelyDeprecationWarning
    import warnings
    warnings.filterwarnings('ignore', category=ShapelyDeprecationWarning)
except:
    pass
import mask2former
import copy
import itertools
import logging
import os
import sys

# Conditionally import dataset preparation based on config file
config_file = None
for i, arg in enumerate(sys.argv):
    if arg == '--config-file' and i + 1 < len(sys.argv):
        config_file = sys.argv[i + 1]
        break

if config_file and 'pascal' in config_file.lower():
    import datasets.prepare_pascal
elif config_file and 'coco' in config_file.lower():
    import datasets.prepare_coco

from collections import OrderedDict
from typing import Any, Dict, List, Set

import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_train_loader
from detectron2.engine import (
    DefaultTrainer,
    default_argument_parser,
    default_setup,
    launch,
)
from detectron2.evaluation import (
    CityscapesInstanceEvaluator,
    CityscapesSemSegEvaluator,
    COCOEvaluator,
    COCOPanopticEvaluator,
    DatasetEvaluators,
    LVISEvaluator,
    SemSegEvaluator,
    verify_results,
)
from detectron2.evaluation.sem_seg_evaluation import SemSegEvaluator as BaseSemSegEvaluator
import numpy as np
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger

# MaskFormer
from mask2former import (
    COCOInstanceNewBaselineDatasetMapper,
    COCOPanopticNewBaselineDatasetMapper,
    InstanceSegEvaluator,
    MaskFormerInstanceDatasetMapper,
    MaskFormerPanopticDatasetMapper,
    MaskFormerSemanticDatasetMapper,
    SemanticSegmentorWithTTA,
    add_maskformer2_config,
)


# Split configurations for Pascal and COCO
def get_split_classes(dataset_name, split):
    """Get base and novel class ids for different splits."""
    dataset_name = dataset_name.lower()
    
    if dataset_name == "pascal":
        # Pascal has 20 foreground classes (1-20), split into 4 folds of 5 novel classes each
        split_map = {
            0: list(range(1, 6)),    # classes 1-5 are novel
            1: list(range(6, 11)),   # classes 6-10 are novel
            2: list(range(11, 16)),  # classes 11-15 are novel
            3: list(range(16, 21)),  # classes 16-20 are novel
        }
        novel_classes = split_map.get(split, [])
        all_classes = list(range(1, 21))
        base_classes = [c for c in all_classes if c not in novel_classes]
        return base_classes, novel_classes
    
    elif dataset_name == "coco":
        # COCO has 80 foreground classes (1-80), split into 4 folds of 20 novel classes each
        vals_lists = [
            list(range(1, 78, 4)),  # split0
            list(range(2, 79, 4)),  # split1
            list(range(3, 80, 4)),  # split2
            list(range(4, 81, 4)),  # split3
        ]
        novel_classes = sorted(vals_lists[split]) if 0 <= split < 4 else []
        all_classes = list(range(1, 81))
        base_classes = [c for c in all_classes if c not in novel_classes]
        return base_classes, novel_classes
    
    return [], []


class SplitAwareSemSegEvaluator(BaseSemSegEvaluator):
    """Semantic Segmentation Evaluator that reports base and novel class mIoU separately."""
    
    def __init__(self, dataset_name, distributed=True, output_dir=None, num_classes=None, 
                 ignore_label=255, base_classes=None, novel_classes=None):
        super().__init__(dataset_name, distributed=distributed, output_dir=output_dir,
                        num_classes=num_classes, ignore_label=ignore_label)
        self._base_classes = base_classes or []
        self._novel_classes = novel_classes or []
        self._logger = logging.getLogger(__name__)
    
    def evaluate(self):
        """Compute mIoU for all, base, and novel classes."""
        # Call parent evaluate to get standard results
        results = super().evaluate()
        
        if results is None:
            return None
        
        # Get per-class IoU from confusion matrix
        if hasattr(self, '_conf_matrix'):
            # Handle both numpy arrays and torch tensors
            if isinstance(self._conf_matrix, np.ndarray):
                conf_matrix = self._conf_matrix
            else:
                conf_matrix = self._conf_matrix.numpy()
        else:
            # Fallback: reconstruct from accumulated predictions
            return results
        
        # Calculate per-class IoU
        acc = np.full(self._num_classes, np.nan, dtype=float)
        iou = np.full(self._num_classes, np.nan, dtype=float)
        tp = conf_matrix.diagonal()[:-1].astype(float)
        pos_gt = np.sum(conf_matrix[:-1, :-1], axis=0).astype(float)
        pos_pred = np.sum(conf_matrix[:-1, :-1], axis=1).astype(float)
        acc_valid = pos_gt > 0
        acc[acc_valid] = tp[acc_valid] / pos_gt[acc_valid]
        union = pos_gt + pos_pred - tp
        iou_valid = union > 0
        iou[iou_valid] = tp[iou_valid] / union[iou_valid]
        
        # Calculate base and novel mIoU
        base_iou_list = [iou[i] for i in self._base_classes if i < len(iou) and not np.isnan(iou[i])]
        novel_iou_list = [iou[i] for i in self._novel_classes if i < len(iou) and not np.isnan(iou[i])]
        
        if base_iou_list:
            base_miou = np.mean(base_iou_list) * 100
            results["base_mIoU"] = base_miou
            self._logger.info(f"Base classes mIoU: {base_miou:.2f}%")
        
        if novel_iou_list:
            novel_miou = np.mean(novel_iou_list) * 100
            results["novel_mIoU"] = novel_miou
            self._logger.info(f"Novel classes mIoU: {novel_miou:.2f}%")
        
        if base_iou_list and novel_iou_list:
            harmonic_miou = 2 * base_miou * novel_miou / (base_miou + novel_miou)
            results["harmonic_mIoU"] = harmonic_miou
            self._logger.info(f"Harmonic mean mIoU: {harmonic_miou:.2f}%")
        
        return results


class Trainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to MaskFormer.
    """

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each
        builtin dataset. For your own dataset, you can simply create an
        evaluator manually in your script and do not have to worry about the
        hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        
        # Get split information for base/novel class evaluation
        split = int(os.getenv("SPLIT", "0"))
        dataset_type = None
        if "pascal" in dataset_name.lower():
            dataset_type = "pascal"
        elif "coco" in dataset_name.lower():
            dataset_type = "coco"
        
        # semantic segmentation
        if evaluator_type in ["sem_seg", "ade20k_panoptic_seg"]:
            if dataset_type:
                # Use split-aware evaluator
                base_classes, novel_classes = get_split_classes(dataset_type, split)
                evaluator_list.append(
                    SplitAwareSemSegEvaluator(
                        dataset_name,
                        distributed=True,
                        output_dir=output_folder,
                        base_classes=base_classes,
                        novel_classes=novel_classes,
                    )
                )
            else:
                # Use standard evaluator
                evaluator_list.append(
                    SemSegEvaluator(
                        dataset_name,
                        distributed=True,
                        output_dir=output_folder,
                    )
                )
        # instance segmentation
        if evaluator_type == "coco":
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        # panoptic segmentation
        if evaluator_type in [
            "coco_panoptic_seg",
            "ade20k_panoptic_seg",
            "cityscapes_panoptic_seg",
            "mapillary_vistas_panoptic_seg",
        ]:
            if cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON:
                evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
        # COCO
        if evaluator_type == "coco_panoptic_seg" and cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type == "coco_panoptic_seg" and cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON:
            evaluator_list.append(SemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder))
        # Mapillary Vistas
        if evaluator_type == "mapillary_vistas_panoptic_seg" and cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
            evaluator_list.append(InstanceSegEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type == "mapillary_vistas_panoptic_seg" and cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON:
            evaluator_list.append(SemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder))
        # Cityscapes
        if evaluator_type == "cityscapes_instance":
            assert (
                torch.cuda.device_count() > comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesInstanceEvaluator(dataset_name)
        if evaluator_type == "cityscapes_sem_seg":
            assert (
                torch.cuda.device_count() > comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesSemSegEvaluator(dataset_name)
        if evaluator_type == "cityscapes_panoptic_seg":
            if cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON:
                assert (
                    torch.cuda.device_count() > comm.get_rank()
                ), "CityscapesEvaluator currently do not work with multiple machines."
                evaluator_list.append(CityscapesSemSegEvaluator(dataset_name))
            if cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
                assert (
                    torch.cuda.device_count() > comm.get_rank()
                ), "CityscapesEvaluator currently do not work with multiple machines."
                evaluator_list.append(CityscapesInstanceEvaluator(dataset_name))
        # ADE20K
        if evaluator_type == "ade20k_panoptic_seg" and cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
            evaluator_list.append(InstanceSegEvaluator(dataset_name, output_dir=output_folder))
        # LVIS
        if evaluator_type == "lvis":
            return LVISEvaluator(dataset_name, output_dir=output_folder)
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_train_loader(cls, cfg):
        # Semantic segmentation dataset mapper
        if cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_semantic":
            mapper = MaskFormerSemanticDatasetMapper(cfg, True)
            return build_detection_train_loader(cfg, mapper=mapper)
        # Panoptic segmentation dataset mapper
        elif cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_panoptic":
            mapper = MaskFormerPanopticDatasetMapper(cfg, True)
            return build_detection_train_loader(cfg, mapper=mapper)
        # Instance segmentation dataset mapper
        elif cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_instance":
            mapper = MaskFormerInstanceDatasetMapper(cfg, True)
            return build_detection_train_loader(cfg, mapper=mapper)
        # coco instance segmentation lsj new baseline
        elif cfg.INPUT.DATASET_MAPPER_NAME == "coco_instance_lsj":
            mapper = COCOInstanceNewBaselineDatasetMapper(cfg, True)
            return build_detection_train_loader(cfg, mapper=mapper)
        # coco panoptic segmentation lsj new baseline
        elif cfg.INPUT.DATASET_MAPPER_NAME == "coco_panoptic_lsj":
            mapper = COCOPanopticNewBaselineDatasetMapper(cfg, True)
            return build_detection_train_loader(cfg, mapper=mapper)
        else:
            mapper = None
            return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)

                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                if (
                    "relative_position_bias_table" in module_param_name
                    or "absolute_pos_embed" in module_param_name
                ):
                    print(module_param_name)
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA.
        logger.info("Running inference with test-time augmentation ...")
        model = SemanticSegmentorWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    # for poly lr schedule
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    
    # Modify OUTPUT_DIR to include dataset, shot, and split information
    split = int(os.getenv("SPLIT", "0"))
    shot = int(os.getenv("SHOT", "1"))
    
    # Detect dataset type from config file
    config_file = args.config_file.lower()
    if "pascal" in config_file:
        dataset_name = "pascal"
    elif "coco" in config_file:
        dataset_name = "coco"
    else:
        dataset_name = "unknown"
    
    # Construct new output directory
    original_output_dir = cfg.OUTPUT_DIR
    new_output_dir = os.path.join(
        original_output_dir,
        f"{dataset_name}/{shot}shot/split{split}"
    )
    
    # Update cfg with new output directory
    cfg.defrost()
    cfg.OUTPUT_DIR = new_output_dir
    cfg.freeze()
    
    default_setup(cfg, args)
    
    # Setup logger for "mask_former" module
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="mask2former")
    
    # Log the configuration
    logger = logging.getLogger("detectron2")
    logger.info(f"Dataset: {dataset_name}, Split: {split}, Shot: {shot}")
    logger.info(f"Output directory: {cfg.OUTPUT_DIR}")
    
    return cfg


def main(args):
    cfg = setup(args)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
