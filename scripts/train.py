
"""
VisionGuard - Day 5
Full ResNet-18 Training Pipeline
"""

import argparse
import csv
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.tensorboard import SummaryWriter

from src.dataset import create_dataloaders
from src.model import build_model, get_device
from src.training import (
    run_epoch,
    create_optimizer,
    create_scheduler
)

from configs.training_config import (
    EPOCHS,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    CHECKPOINT_DIR,
    LOG_DIR,
    PLOT_DIR,
    REPORT_DIR
)


# --------------------------------------------------
# 1. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# 2. CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(train_dataset, device):

    targets = np.array(train_dataset.targets)

    counts = np.bincount(targets, minlength=2)

    if np.any(counts == 0):
        raise ValueError("Both classes must be present.")

    total = len(targets)

    weights = total / (2.0 * counts)

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    print("\nClass distribution:")
    print("Normal:", counts[0])
    print("Defective:", counts[1])

    print("\nClass weights:")
    print("Normal:", round(weights[0].item(), 4))
    print("Defective:", round(weights[1].item(), 4))

    return weights


# --------------------------------------------------
# 3. SAVE CHECKPOINT
# --------------------------------------------------

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    history
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
        "history": history,
        "class_mapping": {
            "normal": 0,
            "defective": 1
        }
    }

    torch.save(checkpoint, path)


# --------------------------------------------------
# 4. SAVE TRAINING HISTORY
# --------------------------------------------------

def save_history(history, path):

    if not history:
        return

    fieldnames = list(history[0].keys())

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)


# --------------------------------------------------
# 5. PLOT TRAINING CURVES
# --------------------------------------------------

def plot_training_curves(history, output_path):

    epochs = [row["epoch"] for row in history]

    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]

    train_accuracy = [
        row["train_accuracy"] for row in history
    ]

    val_accuracy = [
        row["val_accuracy"] for row in history
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss
    axes[0].plot(
        epochs,
        train_loss,
        marker="o",
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        val_loss,
        marker="o",
        label="Validation Loss"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy
    axes[1].plot(
        epochs,
        train_accuracy,
        marker="o",
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        val_accuracy,
        marker="o",
        label="Validation Accuracy"
    )

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


# --------------------------------------------------
# 6. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="visionguard_resnet18"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.patience < 1:
        raise ValueError("Epochs and patience must be positive.")

    set_seed(42)

    print("\n========== VISIONGUARD DAY 5 TRAINING ==========\n")

    # DEVICE
    device = get_device()

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # DATA
    print("\n1. LOADING DATASETS")

    train_loader, val_loader, _ = create_dataloaders()

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    # MODEL
    print("\n2. BUILDING MODEL")

    model = build_model(pretrained=True).to(device)

    print("ResNet-18 loaded.")

    # CLASS WEIGHTS
    print("\n3. CALCULATING CLASS WEIGHTS")

    class_weights = calculate_class_weights(
        train_loader.dataset,
        device
    )

    # LOSS
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # OPTIMIZER
    print("\n4. CREATING OPTIMIZER")

    optimizer = create_optimizer(
        model,
        learning_rate=LEARNING_RATE
    )

    # SCHEDULER
    scheduler = create_scheduler(optimizer)

    print("Optimizer: Adam")
    print("Scheduler: ReduceLROnPlateau")

    # OUTPUT PATHS
    checkpoint_dir = CHECKPOINT_DIR / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    run_log_dir = LOG_DIR / args.run_name
    run_log_dir.mkdir(parents=True, exist_ok=True)

    # TENSORBOARD
    writer = SummaryWriter(log_dir=str(run_log_dir))

    history = []

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    best_model_state = None

    try:

        # ------------------------------------------
        # EPOCH LOOP
        # ------------------------------------------

        for epoch in range(1, args.epochs + 1):

            print("\n" + "=" * 55)
            print(f"EPOCH {epoch}/{args.epochs}")
            print("=" * 55)

            # TRAIN
            train_metrics = run_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                device=device,
                optimizer=optimizer,
                max_batches=args.max_train_batches
            )

            # VALIDATE
            val_metrics = run_epoch(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                optimizer=None,
                max_batches=args.max_val_batches
            )

            # SCHEDULER
            scheduler.step(val_metrics["loss"])

            current_lr = optimizer.param_groups[0]["lr"]

            # RECORD
            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "learning_rate": current_lr
            }

            history.append(row)

            # DISPLAY
            print(
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Accuracy: {train_metrics['accuracy']:.2f}%"
            )

            print(
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Accuracy: {val_metrics['accuracy']:.2f}%"
            )

            print(f"Learning Rate: {current_lr:.8f}")

            # TENSORBOARD
            writer.add_scalar(
                "Loss/Train",
                train_metrics["loss"],
                epoch
            )

            writer.add_scalar(
                "Loss/Validation",
                val_metrics["loss"],
                epoch
            )

            writer.add_scalar(
                "Accuracy/Train",
                train_metrics["accuracy"],
                epoch
            )

            writer.add_scalar(
                "Accuracy/Validation",
                val_metrics["accuracy"],
                epoch
            )

            writer.add_scalar(
                "Learning_Rate",
                current_lr,
                epoch
            )

            # SAVE LATEST CHECKPOINT
            save_checkpoint(
                checkpoint_dir / "last_checkpoint.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                history
            )

            # BEST MODEL
            if val_metrics["loss"] < best_val_loss:

                best_val_loss = val_metrics["loss"]
                best_epoch = epoch

                best_model_state = copy.deepcopy(
                    model.state_dict()
                )

                save_checkpoint(
                    checkpoint_dir / "best_model.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_val_loss,
                    history
                )

                print("Best model checkpoint saved.")

                epochs_without_improvement = 0

            else:

                epochs_without_improvement += 1

                print(
                    "No validation improvement:",
                    epochs_without_improvement,
                    "/",
                    args.patience
                )

            # SAVE HISTORY
            save_history(
                history,
                REPORT_DIR / f"{args.run_name}_history.csv"
            )

            # EARLY STOPPING
            if epochs_without_improvement >= args.patience:

                print("\nEarly stopping triggered.")
                break

        # ------------------------------------------
        # FINAL OUTPUTS
        # ------------------------------------------

        print("\n========== TRAINING FINISHED ==========")

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        print("Best epoch:", best_epoch)
        print("Best validation loss:", round(best_val_loss, 4))

        plot_training_curves(
            history,
            PLOT_DIR / f"{args.run_name}_training_curves.png"
        )

        save_history(
            history,
            REPORT_DIR / f"{args.run_name}_history.csv"
        )

        print("\nSaved outputs:")
        print("Best checkpoint:", checkpoint_dir / "best_model.pt")
        print("Latest checkpoint:", checkpoint_dir / "last_checkpoint.pt")
        print("Training history:", REPORT_DIR / f"{args.run_name}_history.csv")
        print("Training curves:", PLOT_DIR / f"{args.run_name}_training_curves.png")
        print("TensorBoard logs:", run_log_dir)

    finally:

        writer.close()


if __name__ == "__main__":
    main()