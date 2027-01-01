
"""
VisionGuard - Day 7
Single Image Defect Prediction CLI
"""

import argparse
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


def load_model(device):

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

    return model


def predict_image(image_path, model, device):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as error:
        raise ValueError(
            f"Unable to read image: {error}"
        )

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


def main():

    parser = argparse.ArgumentParser(
        description="VisionGuard Product Defect Detection"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input product image"
    )

    args = parser.parse_args()

    device = get_device()

    print("\n========== VISIONGUARD INFERENCE ==========\n")

    print("Device:", device)
    print("Loading trained model...")

    model = load_model(device)

    print("Model loaded successfully.")

    result = predict_image(
        args.image,
        model,
        device
    )

    print("\n---------- PREDICTION RESULT ----------")

    print(
        "Predicted Class:",
        result["predicted_class"]
    )

    print(
        f"Normal Probability: "
        f"{result['normal_probability'] * 100:.2f}%"
    )

    print(
        f"Defective Probability: "
        f"{result['defective_probability'] * 100:.2f}%"
    )

    print("---------------------------------------")

    print("\nInference completed successfully.")


if __name__ == "__main__":
    main()