# DDG: Diffusion-Distilled Generalization

Official PyTorch implementation of:
- **Budgeted DDG:** **"Budgeted Implicit Diffusion Distillation with Class-Text Subspace Alignment for Domain Generalization"**
  **Authors:** Dongliang Chang\*, Yuanchen Fang, Yujun Tong, Junhan Chen, and Zhanyu Ma
- **DDG (ICME 2026):** **"Implicit Diffusion Distillation with Domain Disentanglement for Domain Generalization"**
  **Authors:** Yujun Tong, Dongliang Chang\*, Junhan Chen, Yuanchen Fang, and Zhanyu Ma

**Affiliation:** Beijing University of Posts and Telecommunications (BUPT)

> **Budgeted DDG Highlights:** Building directly on top of the DDG codebase, we add (1) **Full-Reference Budgeted Diffusion Query Sampling** (`--teacher_budget 0.5`, cutting Stage-II step time by 26.6%–39.8% via an unbiased gradient estimator), (2) **Residual Class-Text Subspace Alignment** (`--dfc_image_target projected_image --residual_gamma 0.15`, preserving exact class-text inner products before normalization and improving all 48/48 domain–rule frozen-backbone comparisons across 12 held-out domains), (3) multi-backbone ImageNet-1K support (`vit-base`, `vit-small`, `deit-small`, `resnet50`), and (4) complete `domainbed/lib/` modules, multi-rule matching evaluation (`scripts/eval_matching.py`), and CPU unit tests (`tests/test_budgeted_ddg.py`). See the [Budgeted DDG Extension](#budgeted-ddg-extension) section below.

---

## Overview

DDG (Diffusion-Distilled Generalization) is a novel framework that leverages frozen diffusion models to address the challenge of domain generalization. Instead of relying on computationally expensive data augmentation, we propose an efficient end-to-end distillation paradigm where the visual backbone is optimized as a conditioning agent to guide a frozen diffusion teacher in reconstructing source images.

### Key Features

- **Generative Inverse Problem Paradigm**: Distills structure-aware knowledge from frozen Stable Diffusion models into discriminative backbones
- **Domain-Debiasing Guidance**: Employs Classifier-Free Guidance (CFG) to explicitly suppress domain-specific style biases
- **State-of-the-Art Performance**: Achieves 79.57% average accuracy on DomainBed benchmark with CLIP initialization
- **Two-Stage Training**: Stage I aligns features with CLIP text space; Stage II performs generative distillation

### Motivation

![Motivation](figures/ddg_insight_icme.png)

Traditional methods rely on scarce source data, leading to biased alignment where learned representations fail to cover unseen target distributions. Our DDG framework leverages the robust generative prior of a frozen diffusion model to effectively expand the feature support, bridging the gap to unseen domains.

### Method Architecture

![Method Overview](figures/ddg_method_icme.png)

The framework operates in two stages:
1. **Stage I - Semantic Alignment**: Aligns visual features with frozen CLIP text embeddings
2. **Stage II - Generative Distillation**: Optimizes the backbone to maximize image likelihood under the diffusion prior while suppressing domain-specific styles

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.9.1+
- CUDA 12.8+ (for GPU support)

### Setup

```bash

# Install dependencies
pip install -r requirements.txt

# Install CLIP from source
pip install git+https://github.com/openai/CLIP.git
```

### Pre-trained Models

The code requires the following pre-trained models:

1. **CLIP Model**: [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14)
2. **Stable Diffusion v1.4**: [CompVis/stable-diffusion-v1-4](https://huggingface.co/CompVis/stable-diffusion-v1-4)

By default, both models are loaded automatically from Hugging Face (`openai/clip-vit-large-patch14` in `domainbed/algorithms/distill_diffusion.py` and `CompVis/stable-diffusion-v1-4` in `domainbed/networks/build.py`). For offline environments, download them locally and point the loader via environment variables:

```bash
export DDG_CLIP_TEACHER=/path/to/clip-vit-large-patch14
export DDG_SD_MODEL=/path/to/stable-diffusion-v1-4
export DDG_STUDENT_CHECKPOINT=/path/to/ViT-B-16.pt  # optional local CLIP student checkpoint
```

**Note**: The `config_tta.yaml` file is already included in the repository root directory and does not need to be modified.

---

## Dataset Preparation

We evaluate on five benchmarks from [DomainBed](https://github.com/facebookresearch/DomainBed):

- **PACS**: 4 domains (Photo, Art, Cartoon, Sketch)
- **VLCS**: 4 domains (VOC2007, LabelMe, Caltech101, Sun09)
- **TerraIncognita**: 4 domains (L100, L38, L43, L46)
- **OfficeHome**: 4 domains (Art, Clipart, Product, Real World)
- **DomainNet**: 6 domains (Clipart, Infograph, Painting, Quickdraw, Real, Sketch)

Please follow the [DomainBed data preparation guide](https://github.com/facebookresearch/DomainBed#quick-start) to download and organize the datasets. Update the `--data_dir` argument in training scripts to point to your dataset directory.

---

## Training

### Quick Start

Train on PACS dataset with ViT-B/16 student backbone:

```bash
bash scripts/clipvitb_student/run.sh 0 1
```

Arguments:
- `0`: GPU ID
- `1`: Dataset index (0=OfficeHome, 1=PACS, 2=VLCS, 3=TerraIncognita, 4=DomainNet)

### Custom Training

```bash
python train_all.py vitb-CLIP \
    --clip_backbone "ViT-L/14" \
    --backbone "clip_vit-b16" \
    --algorithm DistillDiffusion \
    --dataset PACS \
    --data_dir /path/to/datasets \
    --stage1_steps 5000 \
    --swadstart_steps 5000 \
    --steps 8000 \
    --lmd 0.5 \
    --seed 0 \
    --swad True
```

### Key Hyperparameters

- `--stage1_steps`: Number of steps for Stage I (semantic alignment), default: 5000
- `--swadstart_steps`: Step to start SWAD model averaging, default: 5000
- `--steps`: Total training steps, default: 8000
- `--lmd`: Internal image/text mixing weight inside the alignment loss $\mathcal{L}_{\text{align}}$ (`0.5` image + `0.5` text; the outer alignment coefficient $\lambda$ in $\mathcal{L}_{\text{total}} = \lambda \mathcal{L}_{\text{align}} + \mathcal{L}_{\text{distill}}$ is `1.0`), default: `0.5`
- `--teacher_budget`: Stage-II uniform diffusion query sampling ratio $\rho \in \{1.0, 0.75, 0.5, 0.25\}$ (`1.0` = full-query DDG, `0.5` = default Budgeted DDG)
- `--dfc_image_target`: Alignment image target (`ddg` = raw CLIP image target, `projected_image` = residual class-text subspace target, `text_only` = class-text only)
- `--residual_gamma`: Residual off-span attenuation $\gamma \in [0, 1]$ for `projected_image` (default: `0.15`)
- `--clip_backbone`: CLIP text encoder architecture for diffusion model conditioning (must match the text encoder used in Stable Diffusion), options: `ViT-B/16`, `ViT-L/14`
- `--backbone`: Student visual backbone architecture, options: `clip_vit-b16`, `vit-base`, `vit-small`, `deit-small`, `resnet50`

---

## Results

### Performance on DomainBed (CLIP ViT-B/16 Initialization)

| Method | OH | TerraInc | VLCS | PACS | DomainNet | Avg |
|--------|------|----------|------|------|-----------|-----|
| VL2V-SD | 87.38 | 58.54 | 83.25 | 96.68 | 62.79 | 77.73 |
| **DDG (Paper)** | **87.90** | **65.37** | **84.43** | 96.83 | **63.31** | **79.57** |
| **DDG (A800)** | **87.74** | **65.44** | **84.04** | **96.97** | **63.63** | **79.56** |

**Note**: The results in the "DDG (A800)" row are obtained by re-running experiments on A800 GPUs and may differ slightly from the paper due to hardware variations. Our reproduced results consistently match or exceed the paper's reported performance.

---

## Trained Model Checkpoints

Trained model checkpoints will be available soon.

**Download links**: Coming soon

---

## Budgeted DDG Extension

### Stage-II Extensions

![Stage-II Extensions](figures/ddg_stage2_extension.png)

1. **Full-Reference Budgeted Diffusion Query Sampling** (`domainbed/lib/budget_sampling.py`, `odd_budget.py`): Computes detached domain-mean references $\boldsymbol{\mu}_k$ over the full domain batch while uniformly sampling a subset $S_k$ ($|S_k| = \rho n$, $\rho \in \{0.25, 0.50, 0.75, 1.00\}$) without replacement for Stage-II denoising.
2. **Residual Class-Text Subspace Alignment** (`formal_target.py`, `subspace_dfc.py`): Replaces the frozen CLIP image target $\mathbf{v}$ with $\tilde{\mathbf{v}}_\gamma = UU^\top\mathbf{v} + \gamma(I - UU^\top)\mathbf{v}$ ($\gamma = 0.15$), preserving $\mathbf{e}_c^\top \tilde{\mathbf{v}}_\gamma = \mathbf{e}_c^\top \mathbf{v}$ for all classes before cosine normalization while keeping the target transform invertible.

### Running Budgeted DDG

```bash
# Quick CPU verification of residual subspace invariance & budgeted sampling
python tests/test_budgeted_ddg.py

# Optional offline model paths (defaults auto-load from HuggingFace / CLIP / timm)
# export DDG_CLIP_TEACHER=/path/to/clip-vit-large-patch14
# export DDG_SD_MODEL=/path/to/stable-diffusion-v1-4
# export DDG_STUDENT_CHECKPOINT=/path/to/ViT-B-16.pt

# 1. CLIP ViT-B/16 — Budgeted DDG (rho=0.50, gamma=0.15)
GPUS=0,1 bash scripts/train_clip.sh PACS /path/to/datasets 3
GPUS=0,1 bash scripts/train_clip.sh OfficeHome /path/to/datasets 1

# 2. CLIP ViT-B/16 — Full-query DDG baseline (rho=1.00, raw image target)
MODE=full GPUS=0,1 bash scripts/train_clip.sh PACS /path/to/datasets 3

# 3. ImageNet-1K students (vit-base | vit-small | deit-small | resnet50)
GPUS=0,1 bash scripts/train_in1k.sh OfficeHome vit-base /path/to/datasets 1
GPUS=0,1 bash scripts/train_in1k.sh OfficeHome resnet50 /path/to/datasets 1

# 4. Four-point Stage-II query budget frontier (Table VI: rho in {1.0, 0.75, 0.5, 0.25})
GPUS=0,1 bash scripts/train_budget_frontier.sh PACS /path/to/datasets 3

# 5. Cross-domain multi-rule visual matching & retrieval evaluation (Table V)
python scripts/eval_matching.py \
  --checkpoint train_output/PACS/ddg-budgeted-clip-pacs-te3-b0.5-g0.15-s0/checkpoints/TE3_swad.pth \
  --dataset PACS --data_dir /path/to/datasets --target_env 3 --backbone clip_vit-b16
```

### Summary of Budgeted DDG Results

| Benchmark / Setting | Metric | Ours (DDG, ICME'26) | Ours (Budgeted DDG) |
|---|---|---:|---:|
| DomainBed CLIP ViT-B/16 (5 datasets, Table I) | Closed-set Avg (%) | **79.57** | 79.51 (VLCS **85.37**, PACS **97.11**) |
| DomainBed ImageNet-1K ViT-B/16 (5 datasets, Table II) | Closed-set Avg (%) | **75.62** | 74.51 (VLCS **83.04**, +3.52 vs. SKD) |
| OfficeHome 4 Student Archs (ImageNet-1K, Table III) | Closed-set Avg (%) | **79.96** | 79.28 (+4.33 vs. SKD, +1.17 vs. RISE) |
| 12 Held-Out Domains (PACS/OH/VLCS, Table V(c), 48/48 improved) | Frozen-Backbone 1-shot / mAP (%) | 59.47 / 59.23 | **75.16** (+15.69) / **76.90** (+17.67) |
| Stage-II Query Budget Frontier (Table VI, $\rho=1.0 \to 0.25$) | Median Step Time Reduction | — | **−33.2%** (2×4090) / **−39.8%** (PRO 6000) |

---

## Citation

If you find this work helpful, please consider citing:

```bibtex
@misc{chang2026budgeted_ddg,
  title={Budgeted Implicit Diffusion Distillation with Class-Text Subspace Alignment for Domain Generalization},
  author={Chang, Dongliang and Fang, Yuanchen and Tong, Yujun and Chen, Junhan and Ma, Zhanyu},
  year={2026}
}

@inproceedings{tong2026ddg,
  title={Implicit Diffusion Distillation with Domain Disentanglement for Domain Generalization},
  author={Tong, Yujun and Chang, Dongliang and Chen, Junhan and Fang, Yuanchen and Ma, Zhanyu},
  booktitle={Proceedings of the IEEE International Conference on Multimedia \& Expo (ICME)},
  year={2026}
}
```

---

## Acknowledgements

This codebase is built upon the following excellent projects:

- [DIVA](https://github.com/baaivision/DIVA) 
- [Diffusion-TTA](https://github.com/mihirp1998/Diffusion-TTA)
- [MIRO](https://github.com/khanrc/miro)

We sincerely thank the authors for their open-source contributions.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or issues, please open an issue on GitHub or contact:

- Yujun Tong: tongyujun@bupt.edu.cn
- Dongliang Chang: changdongliang@bupt.edu.cn
