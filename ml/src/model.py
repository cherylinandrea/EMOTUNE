"""EfficientNetV2-S fine-tuning model for 7-class emotion classification.

Fixed architecture decision (do not change without explicit approval):
EfficientNetV2-S, pretrained on ImageNet, via torchvision, with its
final classifier layer replaced by a 7-class Linear layer.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

from .labels import NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build EfficientNetV2-S with a fresh `num_classes`-way classifier head.

    When `pretrained` is True, ImageNet weights are loaded for the backbone
    and only the final classifier layer is freshly initialized. Every layer
    remains trainable (full fine-tuning, not a frozen backbone) — Step 2
    keeps this simple; freezing/unfreezing schedules are a later
    optimization, not part of this pipeline.
    """
    weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_v2_s(weights=weights)

    # torchvision's EfficientNetV2-S classifier is:
    #   Sequential(Dropout(p=0.2), Linear(in_features=1280, out_features=1000))
    # Replace only the final Linear layer, keeping the same dropout.
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    return model
