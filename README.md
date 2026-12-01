# Syn4Seg

Official implementation of **“Make It Up: Fake Images, Real Gains in Generalized Few-shot Semantic Segmentation”**.

Syn4Seg augments Generalized Few-shot Semantic Segmentation (GFSS) with synthetic novel-class images
whose masks are repaired before they are used as supervision. The pipeline has four stages:

| Stage | Directory | What it does |
|---|---|---|
| **HDIG** — High-quality Diverse Image Generation | `HDIG/` | An LLM proposes candidate prompts per novel class; a candidate is admitted only if its SD3.5 text embedding is sufficiently dissimilar to the existing per-class bank; accepted prompts render 768×768 images with SD3.5-large. |
| **APE** — Adaptive Pseudo-label Enhancement | `APE/` | Runs the pretrained GFSS model on the synthetic images, then repairs the predicted masks with **APF** (prototype-consistency filtering) and **APR** (prototype-based relabeling). |
| **SABR** — SAM-based Boundary Refinement | `SABR/` | Re-segments a narrow boundary band plus the remaining free pixels with SAM-ViT-H under a per-class box prompt, resolving class overlap by descending area. |
| **Mask2Former re-training** | `M2F/` | Trains Mask2Former on the original base images plus the refined synthetic novel-class images. |

```
image ──HDIG──► synthetic image ──GFSS model──► M0
                                                 │ APF
                                                 ▼
                                                M1 ──APR──► M2 ──SABR──► M3 ──► Mask2Former
```

## Repository layout

```
HDIG/     prompt generation + image synthesis (SD3.5)
APE/      mask filtering / relabeling (APF, APR)
SABR/     SAM-based boundary refinement
M2F/      Mask2Former training on the mixed dataset
```

## Setup

```bash
conda env create -f environment.yaml      # or: pip install -r requirements.txt
```

The deformable-attention operator has to be compiled once for both APE and M2F:

```bash
(cd APE/model/ops && sh make.sh)
(cd M2F/mask2former/modeling/pixel_decoder/ops && sh make.sh)
```

Additionally, `detectron2` (for `M2F/`) and `segment-anything` (for `SABR/`) must be installed.
`detectron2` is not vendored here; install the version matching your PyTorch and CUDA.

## Required assets

These are **not** included in the repository:

| Asset | Used by | Notes |
|---|---|---|
| PASCAL-5ⁱ / COCO-20ⁱ images and annotations | all | see `APE/lists/` and `M2F/datasets/` |
| GFSS model checkpoints (VP) | `APE/` | one per split, loaded via `EVALUATION.ckpt_path` in `APE/config/*.yaml` |
| SAM-ViT-H checkpoint (`sam_vit_h_4b8939.pth`) | `SABR/` | passed with `--sam-checkpoint` |
| SD3.5-large (downloaded by `diffusers`) | `HDIG/` | needs a Hugging Face token |

## Running the pipeline

**1. Generate prompts and images** (PASCAL: 300 prompts/class, COCO: 1000 prompts/class)

```bash
export DEEPSEEK_API_KEY=<your key>
python HDIG/prompts.py        # writes generated_prompts.json
export HF_TOKEN=<your token>
python HDIG/images.py         # reads generated_prompts.json, writes <out>/<dataset>/<class>_<i>.png
```

`HDIG/generated_prompts_sample.json` shows the expected format.

**2. Predict and repair masks** (APF + APR)

```bash
cd APE
python enhance_mask.py --config ./config/enhance_mask_pascal.yaml   # or enhance_mask_coco.yaml
```

Set `EVALUATION.infer_dir` to the synthetic images and `EVALUATION.save_dir` to the output mask
directory in the config. `config/raw_mask_*.yaml` runs the same inference **without** APF/APR, which
produces the unrefined masks used by the ablation baseline.

**3. Refine boundaries with SAM**

```bash
cd SABR
bash run_sabr.sh    # edit --image-dir / --mask-dir / --sam-checkpoint first
```

**4. Train Mask2Former on the mixed dataset**

Prepare the dataset dicts (real base images + synthetic images with the refined masks), then:

```bash
cd M2F
bash train_m2f.sh   # SPLIT / SHOT / CUDA_VISIBLE_DEVICES are set at the top of the script
```

## Implementation notes

* **APF/APR region granularity.** Regions are connected components extracted with
  `scipy.ndimage.label` under the default **four-connected** structure. No minimum-size filter is
  applied. Components are computed on the semantic prediction map at the GFSS network input
  resolution (417×417 in our configuration), and the refined mask is nearest-neighbour upsampled to
  the synthetic image resolution afterwards. APR relabels a whole free component as a unit, using the
  component's ℓ₂-normalized mean feature.
* **Ignore index.** After SABR, pixels that SAM does not predict as foreground are written as `255`,
  which is the `IGNORE_VALUE` of Mask2Former's cross-entropy; they are not mapped to background.
  Base-class predictions inside the synthetic images are kept and remapped to the original class
  indices, so synthetic images also carry base-class supervision.
* **SAM interface.** SAM receives the full image and a box prompt only
  (`multimask_output=False`, no point prompts). The box is the tight coordinate-wise min/max of the
  class boundary pixels, with no padding and no minimum side length. Re-segmentation is done once per
  class; classes are merged in descending order of area in `M2`, each pixel being updatable once.
* **Hyperparameters** reported in the paper: λ_c = 0.6 (APF and APR), δ = 5. See
  `APE/enhance_mask.py` and `SABR/sabr_refine.py`.

## Known limitations of this snapshot

* Absolute dataset paths (`/xieguohuan/...`) are hard-coded in `APE/config/*.yaml` and in the default
  fields of `HDIG/*.py`; they must be adapted to your filesystem.
* `APE/enhance_mask.py` currently hard-codes the novel-class indices of a PASCAL split
  (`novel_classes = range(16, 21)`, and `range(5)` in `validate`). Running COCO requires
  parameterising these two places.

## Citation

The manuscript is currently under review. Please cite the arXiv version:

```bibtex
@misc{xie2026syn4seg,
  title         = {Make It Up: Fake Images, Real Gains in Generalized Few-shot Semantic Segmentation},
  author        = {Guohuan Xie and others},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

