"""Configuration dataclass and JSON serialization utilities."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class ExperimentConfig:
    """Stores all hyperparameters and paths for a single training experiment."""

    experiment_name: str
    student_name: str
    dataset_name: str
    dataset_type: str  # "pad_ufes_20" or "imagefolder"
    data_dir: str
    model_name: str  # "convnext_tiny" or "densenet121"
    num_classes: int = 2
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    dropout: float = 0.3
    pretrained: bool = True
    freeze_backbone: bool = False
    use_class_weights: bool = True
    use_amp: bool = True
    patience: int = 6
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    num_workers: int = 4
    seed: int = 42
    output_dir: str = "results"
    checkpoint_dir: str = "checkpoints"

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        """Load an ExperimentConfig instance from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        """Save the configuration to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
