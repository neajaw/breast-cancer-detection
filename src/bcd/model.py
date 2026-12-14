"""Model factory: ImageNet-pretrained CNN backbones with a new classification head."""
from __future__ import annotations

from torch import nn
from torchvision import models

SUPPORTED = ("resnet18", "resnet50", "densenet121", "efficientnet_b0", "efficientnet_b3", "convnext_tiny")


def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    if name not in SUPPORTED:
        raise ValueError(f"Unknown model '{name}'. Choose from {SUPPORTED}.")
    weights = "DEFAULT" if pretrained else None
    m = getattr(models, name)(weights=weights)

    if name.startswith("resnet"):
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    elif name.startswith("densenet"):
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier.in_features, num_classes))
    elif name.startswith("efficientnet"):
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[-1].in_features, num_classes))
    elif name.startswith("convnext"):
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    return m


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Return the last convolutional block, used as the Grad-CAM target."""
    if name.startswith("resnet"):
        return model.layer4[-1]
    if name.startswith("densenet"):
        return model.features.denseblock4
    if name.startswith("efficientnet"):
        return model.features[-1]
    if name.startswith("convnext"):
        return model.features[-1]
    raise ValueError(f"No Grad-CAM layer defined for '{name}'.")
