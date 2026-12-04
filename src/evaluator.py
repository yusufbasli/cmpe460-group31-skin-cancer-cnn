"""Model evaluation, metric computation, and publication-quality plotting."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.utils import ensure_dir, setup_logger


class Evaluator:
    """Evaluates a trained model on the test set and exports metrics and plots."""

    def __init__(
        self,
        model: nn.Module,
        config: ExperimentConfig,
        device: torch.device,
        class_names: List[str],
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.class_names = class_names
        self.logger = setup_logger()
        self.result_dir = ensure_dir(Path(config.output_dir) / config.experiment_name)

    @torch.no_grad()
    def evaluate(
        self,
        test_loader: DataLoader,
        checkpoint_path: Path,
        history: Dict[str, List[float]],
        split_sizes: Dict[str, int],
        param_counts: Dict[str, int],
        training_time_sec: float,
    ) -> Dict[str, object]:
        """Load best weights, compute test metrics, and save reports and figures."""
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        all_targets: List[int] = []
        all_preds: List[int] = []
        all_probs: List[np.ndarray] = []

        for images, labels in test_loader:
            images = images.to(self.device, non_blocking=True)
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_targets.extend(labels.numpy().tolist())

        probs_array = np.concatenate(all_probs, axis=0)
        targets_array = np.array(all_targets)
        preds_array = np.array(all_preds)

        test_acc = float(accuracy_score(targets_array, preds_array))
        macro_f1 = float(f1_score(targets_array, preds_array, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(targets_array, preds_array, average="weighted", zero_division=0))
        macro_precision = float(
            precision_score(targets_array, preds_array, average="macro", zero_division=0)
        )
        macro_recall = float(
            recall_score(targets_array, preds_array, average="macro", zero_division=0)
        )

        roc_auc = self._compute_roc_auc(targets_array, probs_array)

        report_text = classification_report(
            targets_array,
            preds_array,
            target_names=self.class_names,
            digits=4,
            zero_division=0,
        )
        report_dict = classification_report(
            targets_array,
            preds_array,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(targets_array, preds_array)

        # Save outputs
        (self.result_dir / "classification_report.txt").write_text(
            report_text, encoding="utf-8"
        )
        self._plot_training_curves(history)
        self._plot_confusion_matrix(cm)

        summary: Dict[str, object] = {
            "experiment_name": self.config.experiment_name,
            "student_name": self.config.student_name,
            "dataset_name": self.config.dataset_name,
            "model_name": self.config.model_name,
            "class_names": self.class_names,
            "split_sizes": split_sizes,
            "parameters": param_counts,
            "training_time_sec": round(training_time_sec, 2),
            "test_metrics": {
                "accuracy": round(test_acc, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "macro_precision": round(macro_precision, 4),
                "macro_recall": round(macro_recall, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            },
            "per_class_report": report_dict,
            "confusion_matrix": cm.tolist(),
            "history": history,
            "config": asdict(self.config),
        }

        with open(self.result_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self.logger.info(
            "Test Results [%s] | Acc=%.4f | Macro-F1=%.4f | Weighted-F1=%.4f | ROC-AUC=%s",
            self.config.experiment_name,
            test_acc,
            macro_f1,
            weighted_f1,
            f"{roc_auc:.4f}" if roc_auc is not None else "N/A",
        )
        return summary

    def _compute_roc_auc(
        self, targets: np.ndarray, probs: np.ndarray
    ) -> float | None:
        try:
            if len(self.class_names) == 2:
                return float(roc_auc_score(targets, probs[:, 1]))
            return float(
                roc_auc_score(targets, probs, multi_class="ovr", average="macro")
            )
        except ValueError:
            return None

    def _plot_training_curves(self, history: Dict[str, List[float]]) -> None:
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

        axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
        axes[0].set_title("Loss Curve")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["train_acc"], label="Train Acc", marker="o", markersize=3)
        axes[1].plot(epochs, history["val_acc"], label="Val Acc", marker="s", markersize=3)
        axes[1].set_title("Accuracy Curve")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        axes[2].plot(
            epochs,
            history["val_f1_macro"],
            label="Val Macro F1",
            color="tab:green",
            marker="^",
            markersize=3,
        )
        axes[2].set_title("Validation Macro F1")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Macro F1-Score")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        fig.suptitle(
            f"{self.config.model_name.upper()} on {self.config.dataset_name}",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(self.result_dir / "training_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _plot_confusion_matrix(self, cm: np.ndarray) -> None:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )

        fig_size = max(5.5, len(self.class_names) * 1.05)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ticks = np.arange(len(self.class_names))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(self.class_names, rotation=30, ha="right")
        ax.set_yticklabels(self.class_names)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                text_color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                )

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(
            f"Confusion Matrix: {self.config.model_name.upper()} on {self.config.dataset_name}"
        )
        plt.tight_layout()
        plt.savefig(self.result_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
