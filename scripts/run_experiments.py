"""Batch runner that executes multiple experiment configs and prints a summary table."""

import argparse
import json
from pathlib import Path
import sys
from typing import List

# Ensure project root is on sys.path when invoked as `python scripts/run_experiments.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import ExperimentRunner
from src.config import ExperimentConfig


def run_batch(config_paths: List[Path]) -> None:
    summaries = []
    for cfg_path in config_paths:
        print(f"\n{'=' * 72}")
        print(f"Running config: {cfg_path}")
        print(f"{'=' * 72}")
        config = ExperimentConfig.from_json(cfg_path)
        summary = ExperimentRunner(config).run()
        summaries.append(summary)

    print("\n" + "=" * 86)
    print(f"{'Experiment':<38} {'Model':<14} {'Acc':>8} {'Macro F1':>10} {'ROC-AUC':>10}")
    print("-" * 86)
    for item in summaries:
        metrics = item["test_metrics"]
        auc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
        print(
            f"{item['experiment_name']:<38} "
            f"{item['model_name']:<14} "
            f"{metrics['accuracy']:>8.4f} "
            f"{metrics['macro_f1']:>10.4f} "
            f"{auc_str:>10}"
        )
    print("=" * 86)

    out_path = PROJECT_ROOT / "results" / "batch_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved aggregated summary to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multiple experiment config files sequentially."
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="yusuf_basli",
        help="Filename prefix inside configs/ (e.g., 'yusuf_basli', 'ulas', 'yusuf_selim').",
    )
    args = parser.parse_args()

    config_dir = PROJECT_ROOT / "configs"
    config_paths = sorted(config_dir.glob(f"{args.prefix}*.json"))
    if not config_paths:
        raise FileNotFoundError(
            f"No config files matching '{args.prefix}*.json' found in {config_dir}"
        )
    run_batch(config_paths)


if __name__ == "__main__":
    main()
