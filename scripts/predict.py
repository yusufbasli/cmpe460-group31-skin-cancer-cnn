"""Single-image CLI inference for trained skin cancer classification models.

Disclaimer: For educational and research use only. Not a clinical diagnostic tool.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import List, Tuple

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig
from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.models import SkinCancerModelFactory
from src.utils import get_device

DEFAULT_CLASS_NAMES = {
    "imagefolder": ["benign", "malignant"],
    "pad_ufes_20": ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"],
}


def resolve_class_names(config: ExperimentConfig) -> List[str]:
    """Load class names from saved metrics.json, falling back to dataset defaults."""
    metrics_path = Path(config.output_dir) / config.experiment_name / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        if "class_names" in metrics and metrics["class_names"]:
            return list(metrics["class_names"])
    return DEFAULT_CLASS_NAMES.get(
        config.dataset_type.lower(), [f"class_{i}" for i in range(config.num_classes)]
    )


def predict_image(
    config_path: str, checkpoint_path: str, image_path: str
) -> List[Tuple[str, float]]:
    """Run inference on a single image and return sorted (class_name, probability) pairs."""
    config = ExperimentConfig.from_json(config_path)
    class_names = resolve_class_names(config)
    device = get_device()

    model = SkinCancerModelFactory.create_model(
        model_name=config.model_name,
        num_classes=len(class_names),
        pretrained=False,
        dropout=config.dropout,
    )
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    ranked = sorted(zip(class_names, probs), key=lambda pair: pair[1], reverse=True)
    return ranked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-image inference with a trained skin lesion CNN."
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to experiment JSON config."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to saved .pt weights."
    )
    parser.add_argument(
        "--image", type=str, required=True, help="Path to input skin lesion image."
    )
    parser.add_argument(
        "--top-k", type=int, default=3, help="Number of top classes to display."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ranked = predict_image(args.config, args.checkpoint, args.image)

    print(f"\nPredictions for: {args.image}")
    print("-" * 44)
    for rank, (label, prob) in enumerate(ranked[: args.top_k], start=1):
        print(f"  {rank}. {label:<12s} {prob * 100:6.2f}%")
    print("-" * 44)
    print("Note: Research prototype only — not for clinical diagnosis.\n")


if __name__ == "__main__":
    main()
