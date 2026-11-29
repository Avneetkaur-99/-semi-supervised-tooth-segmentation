# Semi-Supervised Tooth-Region Segmentation in Panoramic Dental X-rays

Computer Vision project (UCS532), 2026.

## Overview
This repository contains a U-Net baseline and a frozen-teacher, confidence-filtered pseudo-label self-training experiment for **binary semantic tooth-region segmentation** in adult panoramic dental X-rays.

The implemented task predicts a foreground mask for the tooth regions. It does **not** assign a separate instance ID to each tooth.

## Dataset
- Dataset: [STS-2D-Tooth on Hugging Face](https://huggingface.co/datasets/MedOtter/STS-2D-Tooth)
- Subsets used: `a_pxi_labeled` (850 adult labelled images) and `a_pxi_unlabeled` (2,650 adult unlabelled images).
- Paediatric subsets were not used.
- Images resized to 512 × 256; images normalized to [0, 1]; masks converted to binary foreground/background masks.
- Labelled subset split using `random_state=42`: 595 train / 127 validation / 128 test.
- Dataset license and terms: see the Hugging Face dataset card. Cite the dataset if you use it.

The notebook includes earlier exploratory cells for the originally considered STS challenge polygon archive. The final executed experiment uses the Hugging Face `MedOtter/STS-2D-Tooth` adult subsets, as described above.

## Method
1. Train a U-Net baseline using BCE-with-logits + soft Dice loss.
2. Initialize a frozen teacher from the best supervised checkpoint.
3. Initialize a student from the teacher.
4. Generate hard pseudo-labels on unlabelled images (`p >= 0.5`).
5. Retain pixels where `max(p, 1-p) >= threshold`.
6. Train the student with supervised loss plus 0.5 × masked pseudo-label BCE.
7. Compare confidence thresholds 0.90 and 0.95.

This is a frozen-teacher pseudo-label self-training approach. It is not an EMA Mean Teacher implementation and does not use augmentation-consistency training.

## Archived experiment results
The supplied Colab run reported the following held-out test metrics:

| Model | Test Dice | Test IoU |
|---|---:|---:|
| Supervised U-Net | 0.920266 | 0.853645 |
| Semi-supervised U-Net (0.90) | 0.911539 | 0.838092 |
| Semi-supervised U-Net (0.95) | **0.922832** | **0.857626** |

These values are copied from the archived experiment's `final_comparison.csv`. A fresh run may produce different values due to hardware, library versions, data-loader order and training stochasticity. The 0.95 improvement over the baseline is small; the 0.90 configuration is lower than the baseline.

## Repository layout
- `notebooks/`: submitted Google Colab notebook (full experiment workflow).
- `src/model.py`: U-Net architecture.
- `src/data.py`: dataset loading and preprocessing.
- `src/train.py`: standalone training/evaluation pipeline.
- `results/`: archived CSV logs, comparison tables and qualitative figure.
- `checkpoints/`: archived PyTorch model weights.
- `report/`: research report PDF.

## Run
Recommended: open `notebooks/Semi_Supervised_Tooth_Segmentation.ipynb` in Google Colab, select a GPU runtime, and run the final workflow cells in order.

Local environment:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
bash run_all.sh
```
The standalone script downloads the dataset from Hugging Face and starts a fresh run. It does not overwrite the archived CSVs or checkpoints. Run from the repository root.

For Windows without Bash, run:
```bash
python -m pip install -r requirements.txt
python src/train.py --epochs 5 --ss-epochs 3 --batch-size 4
```

## Important scope and limitations
- The original proposal asked whether segmentation could be achieved with only 10% of expert labels. The submitted experiment trained the baseline on the full 595-image training partition; a dedicated 10% label-budget experiment was not completed.
- Only one fixed train/validation/test split and one random seed were used.
- Only Dice and IoU are reported. NSD, instance affinity, missed-tooth rate and false-positive rate were not computed.
- No external test set or clinical validation was performed.
- The experiment is semantic tooth-region segmentation, not instance-level segmentation.

## Reproducibility note
The notebook is the primary record of the Colab workflow and contains some earlier exploratory/repeated cells. The `src/` scripts provide a cleaned standalone pipeline, but a fresh run should be treated as a reproduction attempt rather than expected to exactly recreate the archived metrics.
