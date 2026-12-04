"""CNN architecture factory for skin cancer classification."""

from typing import Tuple

import torch.nn as nn
from torchvision import models


class SkinCancerModelFactory:
    """Creates pretrained CNN models with custom classification heads."""

    SUPPORTED_MODELS = (
        "convnext_tiny",
        "densenet121",
    )

    @classmethod
    def create_model(
        cls,
        model_name: str,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ) -> nn.Module:
        """Instantiate a CNN architecture adapted to `num_classes`."""
        name = model_name.lower().strip()

        if name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.convnext_tiny(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            return model

        if name == "densenet121":
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.densenet121(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            return model

        raise ValueError(
            f"Unsupported model '{model_name}'. "
            f"Choose one of: {', '.join(cls.SUPPORTED_MODELS)}"
        )

    @staticmethod
    def _maybe_freeze(model: nn.Module, freeze_backbone: bool) -> None:
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

    @staticmethod
    def count_parameters(model: nn.Module) -> Tuple[int, int]:
        """Return (total_parameters, trainable_parameters)."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable
