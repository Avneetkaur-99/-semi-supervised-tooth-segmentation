# Semi-Supervised Tooth-Region Segmentation in Panoramic Dental X-rays

**Course:** UCS532 – Computer Vision  
**Academic Year:** 2026

## 1. Project Overview

This project implements and evaluates semi-supervised learning for tooth-region segmentation in panoramic dental X-ray images.

The objective is to investigate whether unlabelled dental images can improve segmentation performance when only a limited number of labelled images are available.

Two approaches are implemented:

- **Supervised U-Net:** trained using labelled dental images.
- **Semi-Supervised U-Net:** uses a frozen teacher model to generate confidence-filtered pseudo-labels for unlabelled images, which are then used to train a student model.

The project performs **binary semantic segmentation**. It identifies tooth regions as foreground and the remaining image as background. It does not perform individual tooth instance segmentation.

## 2. Dataset

**Dataset:** [STS-2D-Tooth – Hugging Face](https://huggingface.co/datasets/MedOtter/STS-2D-Tooth)

The adult subsets were used in this project.

| Subset | Number of images |
|---|---:|
| Adult labelled | 850 |
| Adult unlabelled | 2,650 |
| Total adult images | 3,500 |

The paediatric subsets (50 labelled and 450 unlabelled images) were not used.

### Dataset split

The 850 labelled adult images were divided into:

| Split | Images |
|---|---:|
| Training | 595 |
| Validation | 127 |
| Testing | 128 |
| Total | 850 |

The split used random seed 42.

### Preprocessing

- Images resized to 512 × 256 pixels.
- Images converted to RGB.
- Pixel values normalized to the range [0, 1].
- Masks converted into binary foreground/background masks.
- Images and masks converted into PyTorch tensors.
- Dataset loading performed using a custom Dataset implementation.

Dataset source and usage terms: refer to the [Hugging Face dataset card](https://huggingface.co/datasets/MedOtter/STS-2D-Tooth).

## 3. Methodology

### 3.1 U-Net Architecture

A 2D U-Net architecture was implemented using PyTorch.

- Encoder channels: 32, 64, 128 and 256.
- Bottleneck channels: 512.
- Skip connections between encoder and decoder.
- Total trainable parameters: 7,765,985.

### 3.2 Supervised Baseline

The baseline model was trained using labelled images.

- Optimizer: Adam
