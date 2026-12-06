# Skin Cancer Detection Across Dermoscopy & Smartphone Imaging (PyTorch CNN)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Precision](https://img.shields.io/badge/Training-FP16%20AMP-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end, reproducible PyTorch classification pipeline comparing **ConvNeXt-Tiny** (`27.82M` params) and **DenseNet121** (`6.96M` params) across two distinct clinical imaging modalities:
1. **Dermoscopy (Binary):** [Skin Cancer: Malignant vs. Benign (ISIC)](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) — `3,297` images, `1.20:1` class ratio.
2. **Clinical Smartphone Photos (6-Class):** [PAD-UFES-20](https://www.kaggle.com/datasets/mahdavi1202/skin-cancer) — `2,298` images from `1,373` unique patients, `16.25:1` class imbalance (`MEL` = `2.3%`).

Developed by **Yusuf Baslı** (`122200109`) as part of **CMPE 460: Deep Learning — Group 31** (with Yusuf Selim `122200161` and Ulaş Ekici `123200146`) at İstanbul Bilgi University.

---

## Key Engineering Highlights

- **Zero Patient Leakage:** PAD-UFES-20 is split with patient-level `StratifiedGroupKFold` (`1,640 / 329 / 329` train/val/test) verified to have **0 overlapping patients** across splits.
- **Imbalance-Aware Training:** Balanced inverse-frequency class weights (`w_c = N / (K · N_c)`), AdamW + CosineAnnealingLR, train-only geometric/color augmentations, and early stopping on **Validation Macro F1**.
- **Measured Fine-Tuning Gain:** Benchmarks every model both **before training (Epoch 0)** and **after fine-tuning** on held-out test sets.
- **Modular OOP + JSON Configs:** Clean separation of dataset loading, model factory, FP16 AMP trainer, evaluator, single-image CLI inference, and unit tests.

---

## Benchmark Results

### Overall Test Performance (Before vs. After Fine-Tuning)

| Dataset | Model | Params | Train Time | Epoch-0 Acc / F1 | Test Acc | Macro F1 | Weighted F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Malignant vs. Benign** (ISIC) | **ConvNeXt-Tiny** | 27.82M | 253.6s | 0.6167 / 0.5983 | **0.9015** | **0.9006** | **0.9015** | **0.9761** |
| **Malignant vs. Benign** (ISIC) | **DenseNet121** | 6.96M | 119.1s | 0.4606 / 0.3768 | 0.8833 | 0.8830 | 0.8836 | 0.9634 |
| **PAD-UFES-20** (Smartphone, 6-class) | **ConvNeXt-Tiny** | 27.82M | 340.3s | 0.2614 / 0.2019 | **0.7751** | **0.7366** | **0.7716** | **0.9403** |
| **PAD-UFES-20** (Smartphone, 6-class) | **DenseNet121** | 6.96M | 359.4s | 0.3313 / 0.1498 | 0.7112 | 0.6517 | 0.7138 | 0.9291 |

> Trained on an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB) with PyTorch FP16 AMP, deterministic seed `42`, batch size `32`, `224 × 224` input resolution.

### Key Findings

- **ConvNeXt-Tiny leads on both modalities** (`0.9761` binary ROC-AUC, `0.9403` multi-class ROC-AUC), widening its Macro F1 advantage to **`+8.5` points** on noisy smartphone images and achieving **`100%` Melanoma recall** (`7/7`, `0.824` F1) on PAD-UFES-20.
- **DenseNet121 offers a strong efficiency & sensitivity tradeoff:** **`4×` fewer parameters** (`6.96M`), **`2×` faster** binary training, higher binary malignant sensitivity (**`91.0%` vs. `88.7%` recall**, `27` vs. `34` missed malignant cases), a smaller train–val gap on PAD-UFES-20, and **`+10.9` higher F1** on the hardest class (`SCC`: `0.462` vs. `0.353`).
- **Clinical error mode:** Without dermoscopy zoom or patient metadata, `SCC` is most frequently confused with `BCC`, motivating future multimodal fusion with PAD-UFES-20 patient metadata.

### PAD-UFES-20 Per-Class Test Results (`n = 329`, 0 Patient Overlap)

| Class | Support | ConvNeXt-Tiny Recall | ConvNeXt-Tiny F1 | DenseNet121 Recall | DenseNet121 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MEL** (Melanoma) | 7 | **1.000** | **0.824** | 0.429 | 0.545 |
| **SCC** (Squamous Cell Carcinoma) | 28 | 0.321 | 0.353 | **0.536** | **0.462** |
| **SEK** (Seborrheic Keratosis) | 34 | **0.794** | **0.806** | 0.706 | 0.658 |
| **NEV** (Nevus) | 35 | **0.829** | **0.817** | **0.829** | 0.725 |
| **ACK** (Actinic Keratosis) | 104 | 0.798 | **0.814** | **0.817** | 0.802 |
| **BCC** (Basal Cell Carcinoma) | 121 | **0.826** | **0.806** | 0.645 | 0.719 |
| **Macro Avg** | **329** | **0.761** | **0.737** | **0.660** | **0.652** |

---

## Visual Summary

### Model Comparison & Per-Class F1
![Model Comparison](results/summary/model_comparison.png)

### Before vs. After Fine-Tuning (Epoch 0 → Best Checkpoint)
![Before vs After Fine-Tuning](results/summary/before_vs_after_training.png)

### PAD-UFES-20 Confusion Matrices (Zero Patient Overlap)
| ConvNeXt-Tiny | DenseNet121 |
| :---: | :---: |
| ![ConvNeXt PAD-UFES-20 CM](results/yusuf_basli_pad_ufes_20_convnext_tiny/confusion_matrix.png) | ![DenseNet PAD-UFES-20 CM](results/yusuf_basli_pad_ufes_20_densenet121/confusion_matrix.png) |

---

## Repository Structure

```text
31_cmpe460_project/
├── main.py                        # CLI entry point (ExperimentRunner)
├── requirements.txt               # Python dependencies
├── LICENSE                        # MIT License
├── src/
│   ├── config.py                  # ExperimentConfig dataclass (JSON load/save)
│   ├── dataset.py                 # SkinLesionDataset & DatasetManager (StratifiedGroupKFold)
│   ├── models.py                  # SkinCancerModelFactory (ConvNeXt-Tiny, DenseNet121)
│   ├── trainer.py                 # Trainer (FP16 AMP, AdamW, CosineAnnealingLR, early stopping)
│   ├── evaluator.py               # Evaluator (Acc, Macro/Weighted F1, ROC-AUC, 300 DPI plots)
│   └── utils.py                   # Seed control, device selection, structured logging
├── configs/                       # Reproducible JSON experiment configs
├── scripts/
│   ├── download_datasets.py       # Downloads & extracts public Kaggle datasets into data/
│   ├── eda.py                     # Dataset stats, patient-leakage verification, EDA figures
│   ├── run_experiments.py         # Runs all experiment configs matching a prefix
│   ├── summarize_results.py       # Measures Epoch-0 baseline & exports unified charts
│   └── predict.py                 # Single-image CLI inference using a saved checkpoint
├── tests/
│   └── test_pipeline.py           # Fast CPU unit tests (configs, forward passes, transforms)
└── results/                       # Exported JSON metrics, reports, EDA, and 300 DPI plots
```

> **Note:** Raw datasets (`data/`) and trained model weights (`checkpoints/*.pt`) are excluded via `.gitignore`.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests (No Dataset Download Required)
```bash
python -m unittest discover -s tests -v
```

### 3. Reproduce Full Training & Evaluation
```bash
# Download public Kaggle datasets
python scripts/download_datasets.py --dataset all

# Verify class distributions & zero patient overlap
python scripts/eda.py

# Train & evaluate all 4 experiments
python scripts/run_experiments.py --prefix yusuf_basli

# Compute Epoch-0 baselines & generate comparison figures
python scripts/summarize_results.py
```

### 4. Run Single-Image Inference
```bash
python scripts/predict.py \
  --config configs/yusuf_basli_pad_ufes_20_convnext_tiny.json \
  --checkpoint checkpoints/yusuf_basli_pad_ufes_20_convnext_tiny_best.pt \
  --image path/to/skin_lesion.png
```

---

## Disclaimer

This codebase is an academic and research deep learning prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient triage.
