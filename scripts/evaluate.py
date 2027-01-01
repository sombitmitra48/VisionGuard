
"""
VisionGuard - Day 6
Complete Test Dataset Evaluation
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

from src.dataset import create_dataloaders
from src.model import build_model, get_device


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "visionguard_resnet18"
    / "best_model.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

for directory in [PLOT_DIR, REPORT_DIR, PREDICTION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Normal", "Defective"]


# --------------------------------------------------
# 2. LOAD BEST CHECKPOINT
# --------------------------------------------------

def load_best_model(device):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # This checkpoint was created by our own training script.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    if checkpoint.get("class_mapping") != {
        "normal": 0,
        "defective": 1
    }:
        raise ValueError("Checkpoint class mapping is incorrect.")

    model = build_model(pretrained=False)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    return model


# --------------------------------------------------
# 3. RUN TEST DATASET INFERENCE
# --------------------------------------------------

def predict_dataset(model, test_loader, device):

    all_labels = []
    all_predictions = []
    all_probabilities = []

    total_samples = 0

    model.eval()

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(labels.numpy().tolist())

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            total_samples += labels.size(0)

            print(
                f"\rEvaluated {total_samples}/"
                f"{len(test_loader.dataset)} images",
                end=""
            )

    print()

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


# --------------------------------------------------
# 4. CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred, probabilities):

    # Probability of class 1 = defective
    defective_probabilities = probabilities[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "normal_precision": precision_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "normal_recall": recall_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "normal_f1": f1_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "defective_precision": precision_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "defective_recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "defective_f1": f1_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true,
            defective_probabilities
        )
    }

    return metrics


# --------------------------------------------------
# 5. SAVE CLASSIFICATION REPORT
# --------------------------------------------------

def save_classification_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    with open(
        REPORT_DIR / "classification_report.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)


# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(cm, cmap="Blues")

    ax.set_title("VisionGuard - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14
            )

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    print("\nConfusion Matrix:")
    print(cm)

    return cm


# --------------------------------------------------
# 7. ROC CURVE
# --------------------------------------------------

def save_roc_curve(y_true, probabilities):

    defective_probabilities = probabilities[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_true,
        defective_probabilities,
        pos_label=1
    )

    auc_score = roc_auc_score(
        y_true,
        defective_probabilities
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"VisionGuard (AUC = {auc_score:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("VisionGuard - ROC Curve")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "roc_curve.png",
        dpi=200
    )

    plt.close()

    return auc_score


# --------------------------------------------------
# 8. SAVE METRICS
# --------------------------------------------------

def save_metrics(metrics):

    json_path = REPORT_DIR / "evaluation_metrics.json"
    csv_path = REPORT_DIR / "evaluation_metrics.csv"

    with open(json_path, "w") as file:
        json.dump(metrics, file, indent=4)

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Metric", "Value"])

        for name, value in metrics.items():
            writer.writerow([name, value])

    print("\nMetrics saved.")


# --------------------------------------------------
# 9. SAVE PREDICTIONS
# --------------------------------------------------

def save_predictions(y_true, y_pred, probabilities):

    output_path = (
        PREDICTION_DIR / "test_predictions.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_index",
            "actual_label",
            "predicted_label",
            "normal_probability",
            "defective_probability",
            "correct"
        ])

        for index in range(len(y_true)):

            writer.writerow([
                index,
                CLASS_NAMES[y_true[index]],
                CLASS_NAMES[y_pred[index]],
                probabilities[index, 0],
                probabilities[index, 1],
                bool(y_true[index] == y_pred[index])
            ])

    print("Predictions saved:", output_path)


# --------------------------------------------------
# 10. MAIN
# --------------------------------------------------

def main():

    print("\n========== VISIONGUARD DAY 6 EVALUATION ==========\n")

    device = get_device()

    print("Device:", device)

    print("\n1. LOADING DATA")

    _, _, test_loader = create_dataloaders()

    print("Test samples:", len(test_loader.dataset))

    actual_counts = np.bincount(
        test_loader.dataset.targets,
        minlength=2
    )

    print("Normal samples:", actual_counts[0])
    print("Defective samples:", actual_counts[1])

    if actual_counts.tolist() != [618, 186]:
        raise ValueError(
            "Test dataset distribution differs from the "
            "verified Day 1 split."
        )

    print("\n2. LOADING BEST MODEL")

    model = load_best_model(device)

    print("\n3. RUNNING TEST INFERENCE")

    y_true, y_pred, probabilities = predict_dataset(
        model,
        test_loader,
        device
    )

    if len(y_true) != 804:
        raise RuntimeError(
            f"Expected 804 test predictions, got {len(y_true)}."
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError("Invalid prediction probabilities.")

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Probability sums are invalid.")

    print("\n4. CALCULATING METRICS")

    metrics = calculate_metrics(
        y_true,
        y_pred,
        probabilities
    )

    for name, value in metrics.items():
        print(f"{name}: {value:.4f} ({value * 100:.2f}%)")

    print("\n5. CLASSIFICATION REPORT")

    save_classification_report(
        y_true,
        y_pred
    )

    print("\n6. CONFUSION MATRIX")

    save_confusion_matrix(
        y_true,
        y_pred
    )

    print("\n7. ROC CURVE")

    auc_score = save_roc_curve(
        y_true,
        probabilities
    )

    print("ROC-AUC:", round(auc_score, 4))

    print("\n8. SAVING METRICS")

    save_metrics(metrics)

    print("\n9. SAVING PREDICTIONS")

    save_predictions(
        y_true,
        y_pred,
        probabilities
    )

    print("\n========== EVALUATION COMPLETE ==========")

    print("Test accuracy:", f"{metrics['accuracy'] * 100:.2f}%")
    print(
        "Defective recall:",
        f"{metrics['defective_recall'] * 100:.2f}%"
    )
    print("ROC-AUC:", f"{metrics['roc_auc']:.4f}")

    print("\nGenerated files:")
    print("- outputs/plots/confusion_matrix.png")
    print("- outputs/plots/roc_curve.png")
    print("- outputs/reports/classification_report.json")
    print("- outputs/reports/evaluation_metrics.json")
    print("- outputs/reports/evaluation_metrics.csv")
    print("- outputs/predictions/test_predictions.csv")


if __name__ == "__main__":
    main()