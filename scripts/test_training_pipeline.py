
"""
VisionGuard - Day 4 Training Pipeline Verification
"""

import torch
import torch.nn as nn

from src.dataset import create_dataloaders
from src.model import build_model, get_device
from src.training import (
    run_epoch,
    create_optimizer,
    create_scheduler
)


def main():

    print("\n========== VISIONGUARD DAY 4 TEST ==========\n")

    # 1. DEVICE
    device = get_device()
    print("1. DEVICE:", device)

    # 2. LOAD DATALOADERS
    print("\n2. LOADING DATA")

    train_loader, val_loader, _ = create_dataloaders()

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # 3. BUILD MODEL
    print("\n3. LOADING RESNET-18")

    model = build_model(pretrained=True).to(device)

    print("Model loaded successfully.")

    # 4. LOSS FUNCTION
    print("\n4. LOSS FUNCTION")

    criterion = nn.CrossEntropyLoss()

    print("CrossEntropyLoss created: PASSED")

    # 5. OPTIMIZER
    print("\n5. OPTIMIZER")

    optimizer = create_optimizer(
        model,
        learning_rate=0.0001
    )

    print("Optimizer:", optimizer.__class__.__name__)
    print("Learning rate:", optimizer.param_groups[0]["lr"])

    # 6. SCHEDULER
    print("\n6. LEARNING RATE SCHEDULER")

    scheduler = create_scheduler(optimizer)

    print("Scheduler:", scheduler.__class__.__name__)

    # 7. SAVE INITIAL PARAMETER FOR UPDATE TEST
    print("\n7. TRAINING STEP TEST")

    parameter_before = (
        model.fc.weight.detach().clone()
    )

    train_metrics = run_epoch(
        model=model,
        dataloader=train_loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        max_batches=1
    )

    parameter_after = model.fc.weight.detach()

    parameter_updated = not torch.equal(
        parameter_before,
        parameter_after
    )

    print("Training loss:", round(train_metrics["loss"], 4))
    print("Training accuracy:", round(train_metrics["accuracy"], 2), "%")
    print("Samples processed:", train_metrics["samples"])
    print("Batches processed:", train_metrics["batches"])

    assert train_metrics["loss"] > 0
    assert torch.isfinite(torch.tensor(train_metrics["loss"]))
    assert parameter_updated

    print("Loss calculation: PASSED")
    print("Backpropagation: PASSED")
    print("Optimizer parameter update: PASSED")

    # 8. VALIDATION STEP
    print("\n8. VALIDATION STEP TEST")

    val_metrics = run_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        max_batches=1
    )

    print("Validation loss:", round(val_metrics["loss"], 4))
    print("Validation accuracy:", round(val_metrics["accuracy"], 2), "%")
    print("Samples processed:", val_metrics["samples"])

    assert val_metrics["loss"] > 0
    assert torch.isfinite(torch.tensor(val_metrics["loss"]))

    print("Validation execution: PASSED")

    # 9. SCHEDULER TEST
    print("\n9. SCHEDULER STEP TEST")

    scheduler.step(val_metrics["loss"])

    current_lr = optimizer.param_groups[0]["lr"]

    print("Current learning rate:", current_lr)

    assert current_lr > 0

    print("Scheduler execution: PASSED")

    # FINAL
    print("\n============================================")
    print("ALL DAY 4 TRAINING PIPELINE TESTS PASSED")
    print("============================================")


if __name__ == "__main__":
    main()