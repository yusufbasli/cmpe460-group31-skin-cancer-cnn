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
├── main.py                  # CLI entry point (ExperimentRunner)
├── requirements.txt         # Python dependencies
├── src/
│   ├── config.py            # ExperimentConfig dataclass (JSON load/save)
│   ├── dataset.py           # SkinLesionDataset & DatasetManager (HAM10000, ImageFolder)
│   ├── models.py            # SkinCancerModelFactory (ConvNeXt-Tiny, DenseNet121)
│   ├── trainer.py           # Trainer (AMP, AdamW, CosineAnnealingLR, weighted loss, early stopping)
│   ├── evaluator.py         # Evaluator (Accuracy, Macro/Weighted F1, ROC-AUC, plots)
│   └── utils.py             # Reproducibility, device selection, logging
├── configs/                 # Per-experiment JSON configuration files
├── scripts/
│   └── run_experiments.py   # Runs all configs matching a student prefix & builds summary table
└── results/                 # Exported metrics.json, classification_report.txt, and figures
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
  1. [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) -> extract to `data/ham10000/`
  2. [Skin Cancer: Malignant vs. Benign](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) -> extract to `data/malignant_vs_benign/`
- **Models:** `convnext_tiny`, `densenet121`

---

## Running Experiments

Run a single experiment:
```bash
python main.py --config configs/yusuf_basli_malignant_benign_convnext_tiny.json
```

Run all experiments for a student:
```bash
python scripts/run_experiments.py --prefix yusuf_basli
```

Each run writes:
- `results/<experiment_name>/metrics.json`
- `results/<experiment_name>/classification_report.txt`
- `results/<experiment_name>/training_curves.png`
- `results/<experiment_name>/confusion_matrix.png`

---

## Team Git Workflow
1. Create your own branch: `git checkout -b feat/<your-name>`
2. Add your own dataset loader, models, and configs in your branch
3. Never commit `data/` or `checkpoints/`
4. Push your branch and open a Pull Request into `main`
