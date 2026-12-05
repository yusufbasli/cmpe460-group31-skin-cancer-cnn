# Experiment Summary — Yusuf Baslı (Group 31)

## Before vs. After Fine-Tuning (Test Set)

| Dataset | Model | Before Acc / F1 / AUC | After Acc / F1 / AUC | Gain (Acc / F1 / AUC) |
| :--- | :--- | :---: | :---: | :---: |
| Skin Cancer Malignant vs. Benign (ISIC) | convnext_tiny | 0.6167 / 0.5983 / 0.6459 | **0.9015 / 0.9006 / 0.9761** | +0.2848 / +0.3023 / +0.3302 |
| Skin Cancer Malignant vs. Benign (ISIC) | densenet121 | 0.4606 / 0.3768 / 0.5070 | **0.8833 / 0.8830 / 0.9634** | +0.4227 / +0.5062 / +0.4564 |
| PAD-UFES-20 | convnext_tiny | 0.2614 / 0.2019 / 0.5813 | **0.7751 / 0.7366 / 0.9403** | +0.5137 / +0.5347 / +0.3590 |
| PAD-UFES-20 | densenet121 | 0.3313 / 0.1498 / 0.5820 | **0.7112 / 0.6517 / 0.9291** | +0.3799 / +0.5019 / +0.3471 |
