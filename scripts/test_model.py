
"""
VisionGuard - Day 3 Model Verification
"""

import torch

from src.model import (
    build_model,
    get_device,
    count_parameters,
    get_trainable_parameters,
    NUM_CLASSES,
)


def main():

    print("\n========== VISIONGUARD DAY 3 TEST ==========\n")

    # 1. DEVICE CHECK
    print("1. DEVICE CONFIGURATION")

    device = get_device()
    print("Selected device:", device)

    # 2. MODEL CREATION
    print("\n2. LOADING RESNET-18")

    model = build_model(pretrained=True)
    model = model.to(device)

    print("ResNet-18 loaded successfully.")
    print("Model architecture:", model.__class__.__name__)

    # 3. CLASSIFICATION HEAD
    print("\n3. CLASSIFICATION HEAD")

    print("Final layer:", model.fc)
    print("Output classes:", model.fc.out_features)

    assert model.fc.out_features == NUM_CLASSES
    print("Binary classification head: PASSED")

    # 4. PARAMETER VERIFICATION
    print("\n4. PARAMETER VERIFICATION")

    parameter_info = count_parameters(model)

    print("Total parameters:", f"{parameter_info['total']:,}")
    print("Trainable parameters:", f"{parameter_info['trainable']:,}")
    print("Frozen parameters:", f"{parameter_info['frozen']:,}")

    assert parameter_info["trainable"] > 0
    assert parameter_info["frozen"] > 0

    print("Parameter configuration: PASSED")

    # 5. VERIFY LAYER FREEZING
    print("\n5. LAYER FREEZING VERIFICATION")

    frozen_layers = [
        "conv1", "bn1", "layer1", "layer2"
    ]

    trainable_layers = [
        "layer3", "layer4", "fc"
    ]

    for name, parameter in model.named_parameters():

        if name.startswith(tuple(frozen_layers)):
            assert parameter.requires_grad is False

        elif name.startswith(tuple(trainable_layers)):
            assert parameter.requires_grad is True

    print("Initial layers frozen: PASSED")
    print("Last two stages and classifier trainable: PASSED")

    # 6. FORWARD PASS
    print("\n6. FORWARD PASS TEST")

    batch_size = 4

    dummy_images = torch.randn(
        batch_size, 3, 224, 224
    ).to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(dummy_images)

    print("Input shape:", dummy_images.shape)
    print("Output shape:", outputs.shape)

    assert outputs.shape == (batch_size, NUM_CLASSES)
    assert torch.isfinite(outputs).all()

    print("Forward pass: PASSED")

    # 7. PROBABILITY TEST
    print("\n7. PROBABILITY TEST")

    probabilities = torch.softmax(outputs, dim=1)

    print("Predicted probabilities:")
    print(probabilities.cpu())

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(batch_size),
        atol=1e-5
    )

    print("Probability verification: PASSED")

    # FINAL RESULT
    print("\n============================================")
    print("ALL DAY 3 MODEL TESTS PASSED")
    print("============================================")


if __name__ == "__main__":
    main()
