<div align="center">
  <img src="assets/logo.png" alt="Syn4Seg Logo" width="72%">
  <h2 align="center"><strong>Make It Up: Fake Images, Real Gains in Generalized Few-shot Semantic Segmentation</strong></h2>
  <p align="center">
    <a href="https://github.com/guohuan-xie">Guohuan Xie</a><sup>1</sup>&nbsp;&nbsp;
    <a>Xin He</a><sup>2</sup>&nbsp;&nbsp;
    <a>Dingying Fan</a><sup>1</sup>&nbsp;&nbsp;
    <a>Le Zhang</a><sup>3</sup>&nbsp;&nbsp;
    <a>Ming-Ming Cheng</a><sup>1</sup>&nbsp;&nbsp;
    <a>Yun Liu</a><sup>1,✉️</sup>
    <br>
    <sub><em>
      <sup>1</sup>Nankai University&nbsp;&nbsp;&nbsp;
      <sup>2</sup>Tianjin University of Technology&nbsp;&nbsp;&nbsp;
      <sup>3</sup>University of Electronic Science and Technology of China (UESTC)
    </em></sub>
  </p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/IEEE%20TMM-Under%20Review-blueviolet" alt="IEEE TMM">
  <a href="https://arxiv.org/pdf/2603.27206"><img src="https://img.shields.io/badge/Preprint-PDF-blue" alt="Preprint PDF"></a>
  <a href="https://huggingface.co/stabilityai/stable-diffusion-3.5-large"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Generator-SD3.5--Large-yellow" alt="SD3.5-Large"></a>
  <a href="mailto:xieguohuan@mail.nankai.edu.cn"><img src="https://img.shields.io/badge/Contact-Email-green" alt="Contact Email"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-orange" alt="Apache 2.0 License"></a>
</p>

## 🔥 News
- **[2026.12]** Update the full pipeline, hyperparameter defaults ($\lambda_p=0.85, \lambda_c=0.6, \beta=0.7, \delta=5$), and one-split evaluation scripts in [`experiments/h800_one_split/`](experiments/h800_one_split/).
- **[2026.03]** Release the preprint on [arXiv (2603.27206)](https://arxiv.org/pdf/2603.27206) and the official codebase of **Syn4Seg**.

## 🔍 Overview
**Syn4Seg** is a generation-enhanced framework for Generalized Few-shot Semantic Segmentation (GFSS). It expands novel-class coverage via **High-quality Diverse Image Generation (HDIG)**, repairs noisy initial pseudo-masks through support-guided **Adaptive Pseudo-label Enhancement (APE: APF + APR)**, sharpens object contours with **SAM-based Boundary Refinement (SABR)**, and trains **Mask2Former** on the resulting mixed dataset with zero additional test-time overhead.

<p align="center">
  <img src="assets/overview.png" alt="Overview of Syn4Seg" width="92%">
</p>

## 📊 Main Results

### Summary on PASCAL-5<sup>i</sup> & COCO-20<sup>i</sup> (ResNet-50)

<div align="center">

| Method | Backbone | PASCAL-5<sup>i</sup> (1-shot)<br>(Base / Novel / Mean / Harmonic) | PASCAL-5<sup>i</sup> (5-shot)<br>(Base / Novel / Mean / Harmonic) | COCO-20<sup>i</sup> (1-shot)<br>(Base / Novel / Mean / Harmonic) | COCO-20<sup>i</sup> (5-shot)<br>(Base / Novel / Mean / Harmonic) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DIaM (CVPR'23) | ResNet-50 | 66.79 / 27.36 / 47.08 / 38.82 | 64.05 / 34.56 / 49.31 / 44.90 | 42.69 / 15.32 / 29.00 / 22.55 | 38.47 / 20.87 / 29.67 / 27.06 |
| AlignDiff (ECCV'24) | ResNet-50 | 67.32 / <u>43.34</u> / 55.33 / <u>52.73</u> | 68.43 / 47.41 / 57.92 / 56.01 | 41.72 / **22.44** / 32.08 / <u>29.18</u> | 41.84 / 27.92 / 34.88 / 33.49 |
| VP (CVPR'24) | ResNet-50 | <u>74.58</u> / 34.99 / 54.79 / 47.63 | **74.86** / 50.34 / 62.60 / 60.20 | <u>51.55</u> / 18.00 / <u>34.78</u> / 26.68 | <u>51.59</u> / 30.06 / <u>40.83</u> / <u>37.99</u> |
| BCM (NeurIPS'24) | ResNet-50 | 71.15 / 41.24 / <u>56.20</u> / 52.22 | 71.23 / <u>55.36</u> / <u>63.29</u> / <u>62.30</u> | 49.43 / 18.28 / 33.85 / 26.69 | 49.88 / <u>30.60</u> / 40.24 / 37.93 |
| **Syn4Seg (Ours)** | ResNet-50 | **74.80** / **46.13** / **60.47** / **57.07** | <u>74.26</u> / **58.72** / **65.49** / **65.58** | **53.50** / <u>21.32</u> / **37.41** / **30.49** | **53.24** / **35.80** / **44.52** / **42.33** |

</div>

<details>
<summary><b>🧩 Component Ablation on PASCAL-5<sup>i</sup> 1-shot (Click to expand)</b></summary>
<br>

<div align="center">

| ID | HDIG | APF | APR | SABR | Base ↑ | Novel ↑ | Mean ↑ | Harmonic ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| (1) | | | | | 73.68 | 41.75 | 57.22 | 52.48 |
| (2) | ✓ | | | | **74.97** | 43.47 | 59.22 | 55.03 |
| (3) | ✓ | ✓ | – | – | 74.74 | 44.46 | 59.10 | 54.96 |
| (4) | ✓ | ✓ | ✓ | – | 74.64 | <u>45.65</u> | <u>60.15</u> | <u>56.65</u> |
| (5) | ✓ | ✓ | ✓ | ✓ | <u>74.80</u> | **46.13** | **60.47** | **57.07** |

</div>
</details>

## 🚀 Quick Start

### 1. Environment Setup

Create the environment and compile the deformable-attention CUDA operators used by `APE/` and `M2F/`:

```bash
conda env create -f environment.yaml
conda activate syn4seg

# Compile deformable-attention CUDA ops once
(cd APE/model/ops && sh make.sh)
(cd M2F/mask2former/modeling/pixel_decoder/ops && sh make.sh)
```

Install [`detectron2`](https://github.com/facebookresearch/detectron2) (for `M2F/`) and [`segment-anything`](https://github.com/facebookresearch/segment-anything) (for `SABR/`) matching your PyTorch/CUDA build.

### 2. Data & Pretrained Checkpoints

| Asset | Used by | Description |
| :--- | :---: | :--- |
| **PASCAL-5<sup>i</sup> / COCO-20<sup>i</sup>** | All stages | Standard splits under `APE/lists/` and `M2F/datasets/` (`JPEGImages/` & `SegmentationClassAug/`) |
| **VP GFSS Checkpoints** | `APE/` | Set via `EVALUATION.ckpt_path` in `APE/config/*.yaml` (ResNet-50 backbone in `APE/initmodel/resnet50_v2.pth`) |
| **SAM-ViT-H (`sam_vit_h_4b8939.pth`)** | `SABR/` | Passed via `--sam-checkpoint` |
| **SD3.5-Large & CLIP-L/G** | `HDIG/` | Automatically downloaded by `diffusers` / `transformers` (requires `HF_TOKEN`) |

### 3. Run the Four-Stage Pipeline

Default hyperparameters match the paper: $\lambda_p = 0.85$, $\lambda_c = 0.6$, $\beta = 0.7$, and $\delta = 5$.

#### (1) Stage 1 — Diverse Prompt & Image Generation (`HDIG/`)

```bash
export DEEPSEEK_API_KEY="<your_deepseek_api_key>"
python HDIG/prompts.py        # Generates embedding-deduplicated prompts (λ_p = 0.85)

export HF_TOKEN="<your_hf_token>"
python HDIG/images.py         # Synthesizes 768x768 images with SD3.5-Large (40 steps, CFG 5.0)
```

#### (2) Stage 2 — Adaptive Pseudo-label Enhancement (`APE/`)

```bash
cd APE
# PASCAL-5^i (or use ./config/enhance_mask_coco.yaml for COCO-20^i)
python enhance_mask.py --config ./config/enhance_mask_pascal.yaml
```

#### (3) Stage 3 — SAM-based Boundary Refinement (`SABR/`)

```bash
cd SABR
bash run_sabr.sh              # Configure --image-dir, --mask-dir, and --sam-checkpoint (δ = 5)
```

#### (4) Stage 4 — Downstream Mask2Former Training (`M2F/`)

```bash
cd M2F
bash train_m2f.sh             # Configure SPLIT, SHOT, and CUDA_VISIBLE_DEVICES at top of script
```

### 4. One-Click Reproduction of Cost, Prompt Diversity & Stage Quality

To reproduce the end-to-end cost breakdown, prompt-bank cosine statistics, and stage-wise mask quality on a single GPU (PASCAL-5<sup>i</sup> split 3):

```bash
cd experiments/h800_one_split
./run_all.sh
```

## 👍 Acknowledgments

Thanks to [DIaM](https://github.com/sinahmr/DIaM), [BCM](https://github.com/tamaru-sakai/BCM), [PFENet](https://github.com/dvlab-research/PFENet), [BAM](https://github.com/chunbolang/BAM), [Stable Diffusion 3.5](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) ([diffusers](https://github.com/huggingface/diffusers)), [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything), [Mask2Former](https://github.com/facebookresearch/Mask2Former), and [Detectron2](https://github.com/facebookresearch/detectron2) projects.

## 🏷️ Citation

If this project is useful for your research, please cite:

```bibtex
@article{xie2026make,
  title={Make It Up: Fake Images, Real Gains in Generalized Few-shot Semantic Segmentation},
  author={Xie, Guohuan and He, Xin and Fan, Dingying and Zhang, Le and Cheng, Ming-Ming and Liu, Yun},
  journal={arXiv preprint arXiv:2603.27206},
  year={2026}
}
```

## 📄 License

This project is released under the Apache 2.0 License. Third-party components and pretrained weights (e.g., Stable Diffusion 3.5, SAM, Mask2Former, and Detectron2) remain subject to their respective licenses.
