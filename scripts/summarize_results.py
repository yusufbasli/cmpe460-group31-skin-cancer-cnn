"""Aggregate all 4 experiment results, measure Epoch-0 (before fine-tuning) baselines, and export summary charts."""

import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig
from src.dataset import DatasetManager
from src.models import SkinCancerModelFactory
from src.utils import ensure_dir, get_device, set_seed


class ResultsSummarizer:
    """Computes before-vs-after fine-tuning deltas and exports unified comparison plots."""

    EXPERIMENTS = [
        ("configs/yusuf_basli_malignant_benign_convnext_tiny.json", "results/yusuf_basli_malignant_benign_convnext_tiny/metrics.json"),
        ("configs/yusuf_basli_malignant_benign_densenet121.json", "results/yusuf_basli_malignant_benign_densenet121/metrics.json"),
        ("configs/yusuf_basli_pad_ufes_20_convnext_tiny.json", "results/yusuf_basli_pad_ufes_20_convnext_tiny/metrics.json"),
        ("configs/yusuf_basli_pad_ufes_20_densenet121.json", "results/yusuf_basli_pad_ufes_20_densenet121/metrics.json"),
    ]

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = ensure_dir(out_dir)
        self.device = get_device()

    @torch.no_grad()
    def _eval_before_training(self, cfg: ExperimentConfig) -> Dict[str, float]:
        """Evaluate the ImageNet-pretrained backbone + untrained head (Epoch 0) on the test set."""
        set_seed(cfg.seed)
        cfg.num_workers = 0
        manager = DatasetManager(cfg)
        _, _, test_loader, class_names, _, _ = manager.build_dataloaders()
        model = SkinCancerModelFactory.create_model(
            model_name=cfg.model_name,
            num_classes=len(class_names),
            pretrained=cfg.pretrained,
            dropout=cfg.dropout,
            freeze_backbone=False,
        ).to(self.device)
        model.eval()

        targets, preds, probs_list = [], [], []
        for images, labels in test_loader:
            images = images.to(self.device, non_blocking=True)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            pred = outputs.argmax(dim=1).cpu().numpy()
            probs_list.append(probs)
            preds.extend(pred.tolist())
            targets.extend(labels.numpy().tolist())

        probs_arr = np.concatenate(probs_list, axis=0)
        targets_arr = np.array(targets)
        preds_arr = np.array(preds)

        acc = float(accuracy_score(targets_arr, preds_arr))
        macro_f1 = float(f1_score(targets_arr, preds_arr, average="macro", zero_division=0))
        if len(class_names) == 2:
            auc = float(roc_auc_score(targets_arr, probs_arr[:, 1]))
        else:
            auc = float(roc_auc_score(targets_arr, probs_arr, multi_class="ovr", average="macro"))

        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "roc_auc": round(auc, 4),
        }

    def run(self) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        pad_reports: Dict[str, Dict[str, object]] = {}

        for cfg_rel, metrics_rel in self.EXPERIMENTS:
            cfg = ExperimentConfig.from_json(PROJECT_ROOT / cfg_rel)
            with open(PROJECT_ROOT / metrics_rel, "r", encoding="utf-8") as f:
                trained = json.load(f)

            before = self._eval_before_training(cfg)
            after = trained["test_metrics"]
            epoch1_val_acc = round(float(trained["history"]["val_acc"][0]), 4)
            epoch1_val_f1 = round(float(trained["history"]["val_f1_macro"][0]), 4)

            row = {
                "experiment_name": trained["experiment_name"],
                "dataset_name": trained["dataset_name"],
                "model_name": trained["model_name"],
                "parameters": trained["parameters"]["total"],
                "training_time_sec": trained["training_time_sec"],
                "before_training_test": before,
                "after_epoch1_val": {
                    "accuracy": epoch1_val_acc,
                    "macro_f1": epoch1_val_f1,
                },
                "after_training_test": {
                    "accuracy": after["accuracy"],
                    "macro_f1": after["macro_f1"],
                    "weighted_f1": after["weighted_f1"],
                    "macro_precision": after["macro_precision"],
                    "macro_recall": after["macro_recall"],
                    "roc_auc": after["roc_auc"],
                },
                "gain": {
                    "accuracy": round(after["accuracy"] - before["accuracy"], 4),
                    "macro_f1": round(after["macro_f1"] - before["macro_f1"], 4),
                    "roc_auc": round(after["roc_auc"] - before["roc_auc"], 4),
                },
            }
            rows.append(row)

            if trained["dataset_name"] == "PAD-UFES-20":
                pad_reports[trained["model_name"]] = trained["per_class_report"]

        with open(self.out_dir / "summary_table.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)

        self._write_markdown_summary(rows)
        self._plot_model_comparison(rows, pad_reports)
        self._plot_before_vs_after(rows)
        return rows

    def _write_markdown_summary(self, rows: List[Dict[str, object]]) -> None:
        lines = [
            "# Experiment Summary — Yusuf Baslı (Group 31)",
            "",
            "## Before vs. After Fine-Tuning (Test Set)",
            "",
            "| Dataset | Model | Before Acc / F1 / AUC | After Acc / F1 / AUC | Gain (Acc / F1 / AUC) |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        for r in rows:
            b = r["before_training_test"]
            a = r["after_training_test"]
            g = r["gain"]
            lines.append(
                f"| {r['dataset_name']} | {r['model_name']} | "
                f"{b['accuracy']:.4f} / {b['macro_f1']:.4f} / {b['roc_auc']:.4f} | "
                f"**{a['accuracy']:.4f} / {a['macro_f1']:.4f} / {a['roc_auc']:.4f}** | "
                f"+{g['accuracy']:.4f} / +{g['macro_f1']:.4f} / +{g['roc_auc']:.4f} |"
            )
        (self.out_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _plot_model_comparison(
        self, rows: List[Dict[str, object]], pad_reports: Dict[str, Dict[str, object]]
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

        labels = [
            "Binary\nAccuracy",
            "Binary\nMacro F1",
            "Binary\nROC-AUC",
            "PAD-UFES-20\nAccuracy",
            "PAD-UFES-20\nMacro F1",
            "PAD-UFES-20\nROC-AUC",
        ]
        by_key = {(r["dataset_name"], r["model_name"]): r["after_training_test"] for r in rows}
        bin_name = "Skin Cancer Malignant vs. Benign (ISIC)"
        conv_vals = [
            by_key[(bin_name, "convnext_tiny")]["accuracy"],
            by_key[(bin_name, "convnext_tiny")]["macro_f1"],
            by_key[(bin_name, "convnext_tiny")]["roc_auc"],
            by_key[("PAD-UFES-20", "convnext_tiny")]["accuracy"],
            by_key[("PAD-UFES-20", "convnext_tiny")]["macro_f1"],
            by_key[("PAD-UFES-20", "convnext_tiny")]["roc_auc"],
        ]
        dense_vals = [
            by_key[(bin_name, "densenet121")]["accuracy"],
            by_key[(bin_name, "densenet121")]["macro_f1"],
            by_key[(bin_name, "densenet121")]["roc_auc"],
            by_key[("PAD-UFES-20", "densenet121")]["accuracy"],
            by_key[("PAD-UFES-20", "densenet121")]["macro_f1"],
            by_key[("PAD-UFES-20", "densenet121")]["roc_auc"],
        ]

        x = np.arange(len(labels))
        w = 0.36
        b1 = axes[0].bar(x - w / 2, conv_vals, w, label="ConvNeXt-Tiny (27.8M)", color="#2b6cb0")
        b2 = axes[0].bar(x + w / 2, dense_vals, w, label="DenseNet121 (6.96M)", color="#dd6b20")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, fontsize=8.5)
        axes[0].set_ylim(0.40, 1.12)
        axes[0].set_ylabel("Score")
        axes[0].set_title("Test Performance Across Both Datasets", fontweight="bold")
        axes[0].legend(loc="upper center", ncol=2, frameon=True)
        axes[0].grid(axis="y", alpha=0.3)
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.012,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        # Right panel: Per-class F1 on PAD-UFES-20 (rarest -> most frequent)
        classes = ["MEL", "SCC", "SEK", "NEV", "ACK", "BCC"]
        c_f1 = [pad_reports["convnext_tiny"][c]["f1-score"] for c in classes]
        d_f1 = [pad_reports["densenet121"][c]["f1-score"] for c in classes]
        x2 = np.arange(len(classes))
        b3 = axes[1].bar(x2 - w / 2, c_f1, w, label="ConvNeXt-Tiny", color="#2b6cb0")
        b4 = axes[1].bar(x2 + w / 2, d_f1, w, label="DenseNet121", color="#dd6b20")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(classes, fontsize=9)
        axes[1].set_ylim(0.0, 1.08)
        axes[1].set_ylabel("F1-Score")
        axes[1].set_title("PAD-UFES-20 Per-Class F1 (Rarest → Most Frequent)", fontweight="bold")
        axes[1].legend(loc="upper left", frameon=True)
        axes[1].grid(axis="y", alpha=0.3)
        for bars in (b3, b4):
            for bar in bars:
                v = bar.get_height()
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        plt.tight_layout()
        plt.savefig(self.out_dir / "model_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _plot_before_vs_after(self, rows: List[Dict[str, object]]) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
        short_labels = [
            "Binary\nConvNeXt-Tiny",
            "Binary\nDenseNet121",
            "PAD-UFES-20\nConvNeXt-Tiny",
            "PAD-UFES-20\nDenseNet121",
        ]
        x = np.arange(len(rows))
        w = 0.35

        for ax, metric_key, title in [
            (axes[0], "accuracy", "Test Accuracy: Before vs. After Fine-Tuning"),
            (axes[1], "macro_f1", "Test Macro F1: Before vs. After Fine-Tuning"),
        ]:
            before_vals = [r["before_training_test"][metric_key] for r in rows]
            after_vals = [r["after_training_test"][metric_key] for r in rows]

            b1 = ax.bar(x - w / 2, before_vals, w, label="Before Training (Epoch 0)", color="#a0aec0")
            b2 = ax.bar(x + w / 2, after_vals, w, label="After Fine-Tuning (Best)", color="#2f855a")
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, fontsize=9)
            ax.set_ylim(0.0, 1.08)
            ax.set_ylabel("Score")
            ax.set_title(title, fontweight="bold")
            ax.legend(loc="upper right")
            ax.grid(axis="y", alpha=0.3)

            for bars in (b1, b2):
                for bar in bars:
                    v = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 0.015,
                        f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

        plt.tight_layout()
        plt.savefig(self.out_dir / "before_vs_after_training.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    summarizer = ResultsSummarizer(PROJECT_ROOT / "results" / "summary")
    rows = summarizer.run()
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
