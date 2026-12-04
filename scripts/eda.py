"""Exploratory Data Analysis (EDA) script for HAM10000 and Malignant vs. Benign."""

import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig
from src.dataset import DatasetManager
from src.utils import ensure_dir

HAM10000_LABELS = {
    "akiec": "Actinic Keratoses (akiec)",
    "bcc": "Basal Cell Carcinoma (bcc)",
    "bkl": "Benign Keratosis (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic Nevi (nv)",
    "vasc": "Vascular Lesions (vasc)",
}


class DatasetExplorer:
    """Computes split statistics, verifies zero leakage, and exports EDA figures."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = ensure_dir(out_dir)

    def inspect_all(self, config_paths: List[Path]) -> Dict[str, object]:
        stats: Dict[str, object] = {}
        loaded_data = []

        for cfg_path in config_paths:
            cfg = ExperimentConfig.from_json(cfg_path)
            cfg.num_workers = 0  # Fast inspection without spawning workers
            manager = DatasetManager(cfg)

            if cfg.dataset_type == "ham10000":
                train_df, val_df, test_df, class_names = manager._load_ham10000()
                leakage = self._check_lesion_leakage(train_df, val_df, test_df)
            else:
                train_df, val_df, test_df, class_names = manager._load_imagefolder()
                leakage = None

            # Also obtain balanced class weights from DatasetManager
            _, _, _, _, class_weights, split_sizes = manager.build_dataloaders()

            train_counts = self._counts_by_class(train_df["label"].tolist(), class_names)
            val_counts = self._counts_by_class(val_df["label"].tolist(), class_names)
            test_counts = self._counts_by_class(test_df["label"].tolist(), class_names)
            total_counts = {
                c: train_counts[c] + val_counts[c] + test_counts[c] for c in class_names
            }
            max_c = max(total_counts.values())
            min_c = min(total_counts.values())

            sample_img_path = train_df["path"].iloc[0]
            with Image.open(sample_img_path) as im:
                sample_size = list(im.size)  # [width, height]

            stats[cfg.dataset_name] = {
                "dataset_type": cfg.dataset_type,
                "num_classes": len(class_names),
                "class_names": class_names,
                "total_images": sum(split_sizes.values()),
                "split_sizes": split_sizes,
                "counts_total": total_counts,
                "counts_train": train_counts,
                "counts_val": val_counts,
                "counts_test": test_counts,
                "imbalance_ratio": round(max_c / max(min_c, 1), 2),
                "class_weights": {
                    c: round(float(w), 4) for c, w in zip(class_names, class_weights.tolist())
                },
                "sample_original_wh": sample_size,
                "lesion_leakage_overlap": leakage,
            }
            loaded_data.append((cfg.dataset_name, train_df, class_names, total_counts))

        with open(self.out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        self._plot_class_distributions(loaded_data)
        self._plot_sample_grids(loaded_data)
        return stats

    @staticmethod
    def _counts_by_class(labels: List[int], class_names: List[str]) -> Dict[str, int]:
        counts = {c: 0 for c in class_names}
        for lbl in labels:
            counts[class_names[lbl]] += 1
        return counts

    @staticmethod
    def _check_lesion_leakage(train_df, val_df, test_df) -> Dict[str, int]:
        if "lesion_id" not in train_df.columns:
            return {"checked": 0}
        tr = set(train_df["lesion_id"])
        va = set(val_df["lesion_id"])
        te = set(test_df["lesion_id"])
        return {
            "train_val_overlap": len(tr & va),
            "train_test_overlap": len(tr & te),
            "val_test_overlap": len(va & te),
            "unique_lesions_total": len(tr | va | te),
        }

    def _plot_class_distributions(self, loaded_data) -> None:
        fig, axes = plt.subplots(1, len(loaded_data), figsize=(13, 4.6))
        if len(loaded_data) == 1:
            axes = [axes]

        colors = ["#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1", "#319795", "#dd6b20"]
        for ax, (name, _, class_names, total_counts) in zip(axes, loaded_data):
            vals = [total_counts[c] for c in class_names]
            bar_colors = [colors[i % len(colors)] for i in range(len(class_names))]
            bars = ax.bar(class_names, vals, color=bar_colors, edgecolor="black", alpha=0.88)
            ax.set_title(f"{name}\n(Total: {sum(vals):,} images)", fontweight="bold")
            ax.set_ylabel("Number of Images")
            ax.set_xlabel("Class")
            ax.grid(axis="y", alpha=0.3)
            for bar, v in zip(bars, vals):
                pct = 100.0 * v / sum(vals)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.015,
                    f"{v}\n({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax.set_ylim(0, max(vals) * 1.18)

        plt.tight_layout()
        plt.savefig(self.out_dir / "class_distributions.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _plot_sample_grids(self, loaded_data) -> None:
        for name, train_df, class_names, _ in loaded_data:
            n = len(class_names)
            fig, axes = plt.subplots(1, n, figsize=(max(6, n * 2.1), 2.6))
            if n == 1:
                axes = [axes]
            for idx, (ax, cls_name) in enumerate(zip(axes, class_names)):
                sample_path = train_df[train_df["label"] == idx]["path"].iloc[0]
                with Image.open(sample_path) as im:
                    ax.imshow(im.convert("RGB").resize((224, 224)))
                ax.set_title(cls_name, fontsize=10, fontweight="bold")
                ax.axis("off")
            fig.suptitle(f"Sample Images — {name}", fontsize=11, fontweight="bold")
            plt.tight_layout()
            slug = name.lower().replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")
            plt.savefig(self.out_dir / f"samples_{slug}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    explorer = DatasetExplorer(PROJECT_ROOT / "results" / "eda")
    configs = [
        PROJECT_ROOT / "configs" / "yusuf_basli_malignant_benign_convnext_tiny.json",
        PROJECT_ROOT / "configs" / "yusuf_basli_ham10000_convnext_tiny.json",
    ]
    stats = explorer.inspect_all(configs)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
