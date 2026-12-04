# CMPE 460 - Deep Learning Final Project (Group 31)

**Topic:** Skin Cancer Detection (CNN)  
**Group Members:**
- Yusuf Baslı (`122200109`)
- Yusuf Selim (`122200161`)
- Ulaş Ekici

---

## Project Structure

```text
31_cmpe460_project/
├── main.py                      # CLI entry point (ExperimentRunner)
├── requirements.txt             # Python dependencies
├── src/
│   ├── config.py                # ExperimentConfig dataclass (JSON load/save)
│   ├── dataset.py               # SkinLesionDataset & DatasetManager (HAM10000, ImageFolder)
│   ├── models.py                # SkinCancerModelFactory (ConvNeXt-Tiny, DenseNet121)
│   ├── trainer.py               # Trainer (AMP, AdamW, CosineAnnealingLR, weighted loss, early stopping)
│   ├── evaluator.py             # Evaluator (Accuracy, Macro/Weighted F1, ROC-AUC, plots)
│   └── utils.py                 # Reproducibility, device selection, logging
├── configs/                     # Per-experiment JSON configuration files
├── scripts/
│   ├── download_datasets.py     # Downloads & extracts public Kaggle datasets into data/
│   ├── eda.py                   # Generates dataset stats, leakage checks, and EDA plots
│   ├── run_experiments.py       # Runs all configs matching a student prefix
│   └── summarize_results.py     # Measures Epoch-0 baseline & exports unified comparison plots
└── results/                     # Exported metrics, reports, EDA, and 300 DPI figures
```

> **Note:** `data/` and `checkpoints/` are excluded via `.gitignore` and must **not** be committed to GitHub or included in the final `.zip` submission.

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Yusuf Baslı's Experiments (`122200109`)

- **Datasets:**
  1. [Skin Cancer: Malignant vs. Benign (ISIC)](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) — 3,297 images, 2 classes (`benign`, `malignant`), 1.20:1 ratio
  2. [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — 10,015 images (7,470 unique lesions), 7 classes, 58.3:1 imbalance ratio, lesion-level `StratifiedGroupKFold` split (0 lesion overlap across train/val/test)
- **Models:** `convnext_tiny` (27.8M params), `densenet121` (6.96M params)

### Final Test Results

| Model | Malignant vs. Benign (Acc / Macro F1 / ROC-AUC) | HAM10000 (Acc / Macro F1 / ROC-AUC) |
| :--- | :---: | :---: |
| **ConvNeXt-Tiny** | **0.9015 / 0.9006 / 0.9761** | **0.8386 / 0.6950 / 0.9649** |
| **DenseNet121** | **0.8833 / 0.8830 / 0.9634** | **0.8148 / 0.6925 / 0.9560** |

---

## Reproducing the Experiments

1. Download datasets:
   ```bash
   python scripts/download_datasets.py --dataset all
   ```
2. Run EDA and leakage verification:
   ```bash
   python scripts/eda.py
   ```
3. Run all 4 experiments:
   ```bash
   python scripts/run_experiments.py --prefix yusuf_basli
   ```
4. Generate before-vs-after fine-tuning baseline and comparison charts:
   ```bash
   python scripts/summarize_results.py
   ```

---

## Team Git Workflow
1. Create your own branch: `git checkout -b feat/<your-name>`
2. Add your own dataset loader, models, and configs in your branch
3. Never commit `data/` or `checkpoints/`
4. Push your branch and open a Pull Request into `main`
