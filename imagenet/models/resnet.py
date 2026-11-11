import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


def build_resnet50(
    num_classes: int = 1000,
    pretrained: bool = False,
    zero_init_residual: bool = False,
):
    """
    Build ResNet-50 for ImageNet classification.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet pretrained weights.
        zero_init_residual: Initialize residual branch's final BN to zero.

    Returns:
        torch.nn.Module
    """
    weights = ResNet50_Weights.DEFAULT if pretrained else None

    model = resnet50(
        weights=weights,
        zero_init_residual=zero_init_residual,
    )

    if num_classes != 1000:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    return model


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    return {
        "total": total,
        "trainable": trainable,
    }
