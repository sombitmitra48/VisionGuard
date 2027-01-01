
"""
VisionGuard - Day 4
Training and Validation Engine
"""

import torch
import torch.nn as nn


def set_training_mode(model):
    """
    Enable training for the model while keeping frozen
    ResNet stages in evaluation mode.

    This prevents BatchNorm running statistics in frozen
    stages from changing during training.
    """
    model.train()

    model.conv1.eval()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()


def run_epoch(
    model,
    dataloader,
    criterion,
    device,
    optimizer=None,
    max_batches=None
):
    """
    Run one training or validation epoch.

    optimizer provided  -> training mode
    optimizer omitted   -> validation mode

    max_batches is used for short pipeline verification.
    """

    is_training = optimizer is not None

    if is_training:
        set_training_mode(model)
    else:
        model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    batches_processed = 0

    if is_training:
        context = torch.enable_grad()
    else:
        context = torch.no_grad()

    with context:

        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            # Forward pass
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation and parameter update
            if is_training:
                loss.backward()
                optimizer.step()

            # Calculate predictions
            predictions = torch.argmax(outputs, dim=1)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size
            batches_processed += 1

            if (
                max_batches is not None
                and batches_processed >= max_batches
            ):
                break

    if total_samples == 0:
        raise RuntimeError("No samples were processed.")

    average_loss = running_loss / total_samples

    accuracy = (
        correct_predictions / total_samples
    ) * 100

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "samples": total_samples,
        "batches": batches_processed
    }


def create_optimizer(model, learning_rate=0.0001):
    """
    Adam optimizer for trainable parameters only.
    """

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("No trainable parameters found.")

    return torch.optim.Adam(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=0.0001
    )


def create_scheduler(optimizer):
    """
    Reduce learning rate when validation loss stops improving.
    """

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=2,
        min_lr=1e-7
    )
