
"""
VisionGuard - ResNet-18 Transfer Learning Model
Day 3: Model Development
"""

import torch
import torch.nn as nn
from torchvision import models


# --------------------------------------------------
# 1. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "ResNet18"
NUM_CLASSES = 2

CLASS_NAMES = {
    0: "Normal",
    1: "Defective"
}


# --------------------------------------------------
# 2. DEVICE CONFIGURATION
# --------------------------------------------------

def get_device():
    """Select GPU when available, otherwise use CPU."""
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# --------------------------------------------------
# 3. BUILD RESNET-18 MODEL
# --------------------------------------------------

def build_model(pretrained=True):
    """
    Build a ResNet-18 model for binary classification.

    Transfer learning strategy:
    - Freeze initial layers, layer1 and layer2.
    - Fine-tune layer3 and layer4.
    - Replace and train the final classification layer.
    """

    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    # Load ResNet-18
    model = models.resnet18(weights=weights)

    # Freeze all existing parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the last two residual stages
    for param in model.layer3.parameters():
        param.requires_grad = True

    for param in model.layer4.parameters():
        param.requires_grad = True

    # Replace the original ImageNet classification layer
    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        NUM_CLASSES
    )

    return model


# --------------------------------------------------
# 4. PARAMETER COUNT
# --------------------------------------------------

def count_parameters(model):
    """Count total and trainable model parameters."""

    total_parameters = sum(
        param.numel()
        for param in model.parameters()
    )

    trainable_parameters = sum(
        param.numel()
        for param in model.parameters()
        if param.requires_grad
    )

    frozen_parameters = total_parameters - trainable_parameters

    return {
        "total": total_parameters,
        "trainable": trainable_parameters,
        "frozen": frozen_parameters
    }


# --------------------------------------------------
# 5. GET TRAINABLE PARAMETERS
# --------------------------------------------------

def get_trainable_parameters(model):
    """Return only parameters that should be optimized."""

    return [
        param
        for param in model.parameters()
        if param.requires_grad
    ]
