
"""
VisionGuard - Shared Inference Module
Loads the trained ResNet-18 model and predicts
Normal or Defective for a single product image.
"""

from pathlib import Path

import torch
from PIL import Image

from src.model import build_model, get_device
from src.dataset import get_eval_transform


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "visionguard_resnet18"
    / "best_model.pt"
)

CLASS_NAMES = {
    0: "Normal",
    1: "Defective"
}


def load_model():

    device = get_device()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model = build_model(pretrained=False)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, device


def predict_image(image, model, device):

    if not isinstance(image, Image.Image):
        raise TypeError(
            "Input must be a PIL Image."
        )

    image = image.convert("RGB")

    transform = get_eval_transform()

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(device)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        predicted_class = torch.argmax(
            probabilities
        ).item()

    return {
        "predicted_class": CLASS_NAMES[predicted_class],
        "normal_probability": probabilities[0].item(),
        "defective_probability": probabilities[1].item()
    }
