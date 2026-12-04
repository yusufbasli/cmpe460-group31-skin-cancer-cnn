"""Main CLI entry point for CMPE 460 Group 31 Skin Cancer Detection experiments."""

import argparse
from pathlib import Path
from typing import Dict

from src.config import ExperimentConfig
from src.dataset import DatasetManager
from src.evaluator import Evaluator
from src.models import SkinCancerModelFactory
from src.trainer import Trainer
from src.utils import get_device, set_seed, setup_logger


class ExperimentRunner:
    """Orchestrates data loading, model construction, training, and evaluation."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.logger = setup_logger()

    def run(self) -> Dict[str, object]:
        """Execute a full training and test evaluation experiment."""
        set_seed(self.config.seed)
        device = get_device()
        self.logger.info("Using device: %s", device)

        dataset_manager = DatasetManager(self.config)
        (
            train_loader,
            val_loader,
            test_loader,
            class_names,
            class_weights,
            split_sizes,
        ) = dataset_manager.build_dataloaders()

        self.config.num_classes = len(class_names)
        self.logger.info(
            "Dataset '%s' loaded | classes (%d): %s | splits: %s",
            self.config.dataset_name,
            len(class_names),
            class_names,
            split_sizes,
        )

        model = SkinCancerModelFactory.create_model(
            model_name=self.config.model_name,
            num_classes=self.config.num_classes,
            pretrained=self.config.pretrained,
            dropout=self.config.dropout,
            freeze_backbone=self.config.freeze_backbone,
        )
        total_params, trainable_params = SkinCancerModelFactory.count_parameters(model)
        self.logger.info(
            "Model '%s' ready | total_params=%s | trainable_params=%s",
            self.config.model_name,
            f"{total_params:,}",
            f"{trainable_params:,}",
        )

        trainer = Trainer(
            model=model,
            config=self.config,
            device=device,
            class_weights=class_weights,
        )
        history, best_ckpt_path, training_time_sec = trainer.fit(train_loader, val_loader)

        evaluator = Evaluator(
            model=model,
            config=self.config,
            device=device,
            class_names=class_names,
        )
        summary = evaluator.evaluate(
            test_loader=test_loader,
            checkpoint_path=best_ckpt_path,
            history=history,
            split_sizes=split_sizes,
            param_counts={"total": total_params, "trainable": trainable_params},
            training_time_sec=training_time_sec,
        )
        return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CMPE 460 Group 31 - Skin Cancer Detection (CNN)"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment JSON configuration file.",
    )
    parser.add_argument("--data_dir", type=str, default=None, help="Override data_dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--num_workers", type=int, default=None, help="Override DataLoader workers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_json(Path(args.config))

    if args.data_dir is not None:
        config.data_dir = args.data_dir
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.num_workers is not None:
        config.num_workers = args.num_workers

    runner = ExperimentRunner(config)
    runner.run()


if __name__ == "__main__":
    main()
