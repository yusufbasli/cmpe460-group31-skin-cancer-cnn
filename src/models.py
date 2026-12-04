"""CNN architecture factory for skin cancer classification."""

from typing import Tuple

import torch.nn as nn
from torchvision import models


class SkinCancerModelFactory:
    """Creates pretrained CNN models with custom classification heads."""

    SUPPORTED_MODELS = (
        "resnet50",
        "densenet121",
        "vgg16",
        "mobilenet_v2",
        "efficientnet_b0",
        "convnext_tiny",
        "inception_v3",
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

        if name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            model = models.resnet50(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.fc.in_features
            model.fc = nn.Sequential(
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

        if name == "vgg16":
            weights = models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.vgg16_bn(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
            return model

        if name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
            model = models.mobilenet_v2(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.classifier[-1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            return model

        if name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.efficientnet_b0(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.classifier[-1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            return model

        if name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.convnext_tiny(weights=weights)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
            return model

        if name == "inception_v3":
            weights = models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.inception_v3(weights=weights, aux_logits=False)
            cls._maybe_freeze(model, freeze_backbone)
            in_features = model.fc.in_features
            model.fc = nn.Sequential(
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
