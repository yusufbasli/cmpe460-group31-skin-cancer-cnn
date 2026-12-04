# Experiment Summary — Yusuf Baslı (Group 31)

## Before vs. After Fine-Tuning (Test Set)

| Dataset | Model | Before Acc / F1 / AUC | After Acc / F1 / AUC | Gain (Acc / F1 / AUC) |
| :--- | :--- | :---: | :---: | :---: |
| Skin Cancer Malignant vs. Benign (ISIC) | convnext_tiny | 0.6167 / 0.5983 / 0.6459 | **0.9015 / 0.9006 / 0.9761** | +0.2848 / +0.3023 / +0.3302 |
| Skin Cancer Malignant vs. Benign (ISIC) | densenet121 | 0.4606 / 0.3768 / 0.5070 | **0.8833 / 0.8830 / 0.9634** | +0.4227 / +0.5062 / +0.4564 |
| HAM10000 | convnext_tiny | 0.0901 / 0.0708 / 0.5056 | **0.8386 / 0.6950 / 0.9649** | +0.7485 / +0.6242 / +0.4593 |
| HAM10000 | densenet121 | 0.0335 / 0.0340 / 0.5489 | **0.8148 / 0.6925 / 0.9560** | +0.7813 / +0.6585 / +0.4071 |
